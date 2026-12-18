// ufca_ik in C++: all inverse kinematics solutions of a general 6R manipulator (merged-route formulation).
// Mirrors ufca_ik.py step by step; real arithmetic only; no dependencies beyond the C++ standard library.
//
//   FK:  T = B Rz(q1) F1 Rz(q2) F2 ... Rz(q6) F6        4x4 matrices, row-major double[16]
//
//   ufcaik_init(B, Fs, robot)                 once per robot (left sides of the two write-ups)
//   ufcaik_solve(robot, T, Q, info)           all solutions for one target; returns their number, Q[i*6 + j]
//   ufcaik_bench(robot, Ts, n, reps, nsol)    seconds for reps * n solves (timed inside)
//   ufcaik_solve_batch(robot, Ts, n, Q, cnt, nthreads)   many targets on several threads
//   ufcaik_settle(robot)                      fixes which set of retained joints is tried first (see below); optional
//   ufcaik_relink(B, Fs, robot)               new links for a robot that was initialized, what was learned is kept
//
// Retained joints (since version 0.2.0).  There are six sets of retained joints (kept triples).  For a target, the 16 x 16
// problem of ONE set is tried.  If its rank test passes, the solutions follow from it.  If not, the 24 x 24 fallback is used,
// which chooses among the six sets by itself.  Nothing is tested at construction.  Which set is tried is decided from what the
// solves have seen: the passes and the failures of each set are counted, and old counts fade.  The set tried is the first one,
// in a fixed order, that seldom fails; a set that keeps failing gives way to the next one, and when the targets change, the
// choice follows.  A failure is counted only when the solve ends with the target reported as regular (since version 0.2.2).
// A degenerate target, one with a continuum of solutions for example, can make the 16 x 16 problem of a set fail that passes
// for the regular targets of the arm, so its failure says nothing about the set.  The counts only decide which set is tried
// first: whatever they hold, every target is solved by a set that passes the test or by the fallback.  The solutions are returned in a fixed order, so that the same target gives the same
// list whichever set has solved it.
//
// Order of the solutions and joint limits.  Without joint limits (ufcaik_set_limits not called) the solutions are ordered by the
// first joint angle, then the second, and so on.  With joint limits, every angle of a joint that has a limit is given in the
// turn that lies nearest to the middle of its range; the margin of a solution is the distance of its angle from the nearer
// limit, as a share of the range, for the joint where this is smallest; the solutions are ordered by this margin, the largest
// first.  Solutions outside the limits have a negative margin: they are returned as well, after the others.  info[6] is the
// number of solutions inside the limits, and ufcaik_margins gives the margin of each returned solution.
// ufcaik_settle makes the first counts with random targets of the arm itself (optional).  ufcaik_solve_batch learns from its
// first targets one after the other and then tries the same set for all the others, so that its result does not depend on
// the number of threads or on their timing.  A robot may be shared between threads at any time: the counts are atomic.
//
// Lengths are in meters and angles in radians.  An arm whose six link offsets add up to more than 50 is taken to be
// given in millimeters: the arm and every target are then converted to meters inside.  Two joint vectors closer than
// 1e-5 rad (norm of the six joint differences) are one solution and are returned once.
//
// Build (MinGW):  g++ -O3 -march=native -shared -static -o ufca_ik.dll ufca_ik.cpp
#include <cmath>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <new>
#include <thread>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
const double PI = 3.14159265358979323846;
const int MAXR = 28;                       // rows of the merged system (12 in general, more when a right side loses rank)
const int MAXSOL = 64;                     // pairs (q3, q5) read at one root q4
const int MAXC = 640;                      // candidates of one target: 24 roots q4 x 13 pairs x 2 values of q2 at most
const double DELTAS[4] = {0.6435, 2.2143, -1.3101, -2.8274};
const double ROOT_TOL = 2e-3, SING_TOL = 1e-3;   // loose: every candidate is refined and its pose is checked
int g_stage = 99;                         // for profiling: stop after this step
int g_fast = 1;                            // (q3, q5) from the linear system where it applies
int g_path = 16;                           // 16: projected 16 x 16 problem first, 24 x 24 as the fallback;  24: always 24 x 24
int g_kept = -1;                           // -1: kept triples as chosen at init;  0..5: this triple only (for experiments)
const int KORDER[6] = {0, 5, 4, 1, 3, 2};  // kept triples in order of cost: no / one / two left sides depend on the target
inline bool constA(int k) { return k == 0 || k == 4 || k == 5; }
inline bool constB(int k) { return k == 0 || k == 1 || k == 5; }

struct Robot {
    double B[16], Bi[16], F[6][16], Fi[6][16];
    double Lk[6][2][27 * 14];              // left sides of write-ups A, B for each kept triple k where they do not depend on
                                           // the target: [a3*9 + a4*3 + a5][quantity], coefficients of (1, cos, sin)^3
    mutable std::atomic<int> np[6], nf[6];     // passes and failures of the 16 x 16 problem of each kept triple, as counted so far
    mutable std::atomic<int> stale;            // solves for which no triple qualified, since the counts were last cleared
    double G[12 * 2 * MAXR], G3[3 * MAXR]; // fixed generic matrices for the compression to square
    double G8[8 * MAXR];
    double CG[3], SG[3], D3[9];
    double tol;                            // largest pose residual of a returned solution
    double lo[6], hi[6]; int nlim;         // joint limits [rad]; joint c has one if lo[c] < hi[c]; nlim: how many joints have one
    double unit;                           // 1, or 1e-3 when the lengths were given in millimeters (B, F are in meters)
};

// ---------------------------------------------------------------- 4x4 helpers
inline void mul44(const double* a, const double* b, double* c) {
    double t[16];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++)
        t[i * 4 + j] = a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j] + a[i * 4 + 2] * b[8 + j] + a[i * 4 + 3] * b[12 + j];
    std::memcpy(c, t, sizeof t);
}
inline void inv_rigid(const double* a, double* o) {
    double t[16] = {a[0], a[4], a[8], 0, a[1], a[5], a[9], 0, a[2], a[6], a[10], 0, 0, 0, 0, 1};
    for (int i = 0; i < 3; i++) t[i * 4 + 3] = -(t[i * 4] * a[3] + t[i * 4 + 1] * a[7] + t[i * 4 + 2] * a[11]);
    std::memcpy(o, t, sizeof t);
}
inline void rz_left(double c, double s, const double* m, double* o) {      // o = Rz * m
    for (int j = 0; j < 4; j++) { double x = m[j], y = m[4 + j]; o[j] = c * x - s * y; o[4 + j] = s * x + c * y; o[8 + j] = m[8 + j]; o[12 + j] = m[12 + j]; }
}
inline void q14(const double* m, double* o) {                                // the 14 quantities of columns 3 and 4
    double u0 = m[2], u1 = m[6], u2 = m[10], p0 = m[3], p1 = m[7], p2 = m[11];
    double pp = p0 * p0 + p1 * p1 + p2 * p2, pu = p0 * u0 + p1 * u1 + p2 * u2;
    o[0] = u0; o[1] = u1; o[2] = u2; o[3] = p0; o[4] = p1; o[5] = p2; o[6] = pp; o[7] = pu;
    o[8] = p1 * u2 - p2 * u1; o[9] = p2 * u0 - p0 * u2; o[10] = p0 * u1 - p1 * u0;
    o[11] = pp * u0 - 2 * pu * p0; o[12] = pp * u1 - 2 * pu * p1; o[13] = pp * u2 - 2 * pu * p2;
}
inline double wrap(double a) { a = std::fmod(a + PI, 2 * PI); if (a < 0) a += 2 * PI; return a - PI; }

// ---------------------------------------------------------------- eigenvalues of a real matrix (EISPACK balanc, elmhes, hqr)
#define A_(i, j) a[((i) - 1) * n + ((j) - 1)]
void balanc(double* a, int n) {
    const double RADIX = 2.0, sqrdx = 4.0; bool last = false;
    while (!last) {
        last = true;
        for (int i = 1; i <= n; i++) {
            double r = 0, c = 0;
            for (int j = 1; j <= n; j++) if (j != i) { c += std::fabs(A_(j, i)); r += std::fabs(A_(i, j)); }
            if (c != 0 && r != 0) {
                double g = r / RADIX, f = 1, s = c + r;
                while (c < g) { f *= RADIX; c *= sqrdx; }
                g = r * RADIX;
                while (c > g) { f /= RADIX; c /= sqrdx; }
                if ((c + r) / f < 0.95 * s) {
                    last = false; g = 1 / f;
                    for (int j = 1; j <= n; j++) A_(i, j) *= g;
                    for (int j = 1; j <= n; j++) A_(j, i) *= f;
                }
            }
        }
    }
}
void elmhes(double* a, int n) {
    for (int m = 2; m < n; m++) {
        double x = 0; int i = m;
        for (int j = m; j <= n; j++) if (std::fabs(A_(j, m - 1)) > std::fabs(x)) { x = A_(j, m - 1); i = j; }
        if (i != m) {
            for (int j = m - 1; j <= n; j++) std::swap(A_(i, j), A_(m, j));
            for (int j = 1; j <= n; j++) std::swap(A_(j, i), A_(j, m));
        }
        if (x != 0) {
            for (i = m + 1; i <= n; i++) {
                double y = A_(i, m - 1);
                if (y != 0) {
                    y /= x; A_(i, m - 1) = y;
                    for (int j = m; j <= n; j++) A_(i, j) -= y * A_(m, j);
                    for (int j = 1; j <= n; j++) A_(j, m) += y * A_(j, i);
                }
            }
        }
    }
    for (int i = 3; i <= n; i++) for (int j = 1; j <= i - 2; j++) A_(i, j) = 0;
}
inline double sign_(double a, double b) { return b >= 0 ? std::fabs(a) : -std::fabs(a); }
bool hqr(double* a, int n, double* wr, double* wi) {                           // wr, wi 0-based; false if no convergence
    int nn = n, l, m, its; double z = 0, y, x, w, v, u, t = 0, s, r = 0, q = 0, p = 0, anorm = 0;
    for (int i = 1; i <= n; i++) for (int j = std::max(i - 1, 1); j <= n; j++) anorm += std::fabs(A_(i, j));
    while (nn >= 1) {
        its = 0;
        do {
            for (l = nn; l >= 2; l--) {
                s = std::fabs(A_(l - 1, l - 1)) + std::fabs(A_(l, l));
                if (s == 0) s = anorm;
                if (std::fabs(A_(l, l - 1)) + s == s) { A_(l, l - 1) = 0; break; }
            }
            x = A_(nn, nn);
            if (l == nn) { wr[nn - 1] = x + t; wi[nn - 1] = 0; nn--; }
            else {
                y = A_(nn - 1, nn - 1); w = A_(nn, nn - 1) * A_(nn - 1, nn);
                if (l == nn - 1) {
                    p = 0.5 * (y - x); q = p * p + w; z = std::sqrt(std::fabs(q)); x += t;
                    if (q >= 0) {
                        z = p + sign_(z, p); wr[nn - 2] = wr[nn - 1] = x + z;
                        if (z != 0) wr[nn - 1] = x - w / z;
                        wi[nn - 2] = wi[nn - 1] = 0;
                    } else { wr[nn - 2] = wr[nn - 1] = x + p; wi[nn - 1] = z; wi[nn - 2] = -z; }
                    nn -= 2;
                } else {
                    if (its == 30 * n) return false;                    // LAPACK allows 30 n iterations in total
                    if (its > 0 && its % 10 == 0) {                         // exceptional shift
                        t += x;
                        for (int i = 1; i <= nn; i++) A_(i, i) -= x;
                        s = std::fabs(A_(nn, nn - 1)) + std::fabs(A_(nn - 1, nn - 2));
                        y = x = 0.75 * s; w = -0.4375 * s * s;
                    }
                    ++its;
                    for (m = nn - 2; m >= l; m--) {
                        z = A_(m, m); r = x - z; s = y - z;
                        p = (r * s - w) / A_(m + 1, m) + A_(m, m + 1);
                        q = A_(m + 1, m + 1) - z - r - s;
                        r = A_(m + 2, m + 1);
                        s = std::fabs(p) + std::fabs(q) + std::fabs(r);
                        p /= s; q /= s; r /= s;
                        if (m == l) break;
                        u = std::fabs(A_(m, m - 1)) * (std::fabs(q) + std::fabs(r));
                        v = std::fabs(p) * (std::fabs(A_(m - 1, m - 1)) + std::fabs(z) + std::fabs(A_(m + 1, m + 1)));
                        if (u + v == v) break;
                    }
                    for (int i = m + 2; i <= nn; i++) { A_(i, i - 2) = 0; if (i != m + 2) A_(i, i - 3) = 0; }
                    for (int k = m; k <= nn - 1; k++) {
                        if (k != m) {
                            p = A_(k, k - 1); q = A_(k + 1, k - 1); r = 0;
                            if (k != nn - 1) r = A_(k + 2, k - 1);
                            if ((x = std::fabs(p) + std::fabs(q) + std::fabs(r)) != 0) { p /= x; q /= x; r /= x; }
                        }
                        if ((s = sign_(std::sqrt(p * p + q * q + r * r), p)) != 0) {
                            if (k == m) { if (l != m) A_(k, k - 1) = -A_(k, k - 1); }
                            else A_(k, k - 1) = -s * x;
                            p += s; x = p / s; y = q / s; z = r / s; q /= p; r /= p;
                            for (int j = k; j <= nn; j++) {
                                p = A_(k, j) + q * A_(k + 1, j);
                                if (k != nn - 1) { p += r * A_(k + 2, j); A_(k + 2, j) -= p * z; }
                                A_(k + 1, j) -= p * y; A_(k, j) -= p * x;
                            }
                            int mmin = nn < k + 3 ? nn : k + 3;
                            for (int i = l; i <= mmin; i++) {
                                p = x * A_(i, k) + y * A_(i, k + 1);
                                if (k != nn - 1) { p += z * A_(i, k + 2); A_(i, k + 2) -= p * r; }
                                A_(i, k + 1) -= p * q; A_(i, k) -= p;
                            }
                        }
                    }
                }
            }
        } while (l < nn - 1);
    }
    return true;
}
#undef A_

// LU with partial pivoting of a (n x n, destroyed), nb right-hand sides b (n x nb, overwritten by the solution).
// Returns min |pivot| / max |pivot| (0 if singular).
double lu_solve(double* a, int n, double* b, int nb) {
    double pmin = 1e300, pmax = 0;
    for (int k = 0; k < n; k++) {
        int piv = k; double big = std::fabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) if (std::fabs(a[i * n + k]) > big) { big = std::fabs(a[i * n + k]); piv = i; }
        if (big == 0) return 0;
        if (piv != k) {
            for (int j = 0; j < n; j++) std::swap(a[k * n + j], a[piv * n + j]);
            for (int j = 0; j < nb; j++) std::swap(b[k * nb + j], b[piv * nb + j]);
        }
        pmin = std::min(pmin, big); pmax = std::max(pmax, big);
        double d = 1 / a[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double f = a[i * n + k] * d;
            if (f != 0) {
                for (int j = k + 1; j < n; j++) a[i * n + j] -= f * a[k * n + j];
                for (int j = 0; j < nb; j++) b[i * nb + j] -= f * b[k * nb + j];
            }
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        double d = 1 / a[k * n + k];
        for (int j = 0; j < nb; j++) {
            double s = b[k * nb + j];
            for (int i = k + 1; i < n; i++) s -= a[k * n + i] * b[i * nb + j];
            b[k * nb + j] = s * d;
        }
    }
    return pmin / pmax;
}

// a^-1 b for nb right-hand sides and the 1-norm condition number of a.  b must have nb + n columns, the last n holding the
// identity on entry (they return a^-1).  The condition number decides which reference angle is used, as cond() does in
// ufca_ik.py (there in the 2-norm; the two differ by at most a factor n).
double solve_cond(double* a, int n, double* b, int nb) {
    double anorm = 0, inorm = 0; const int w = nb + n;
    for (int j = 0; j < n; j++) { double c = 0; for (int i = 0; i < n; i++) c += std::fabs(a[i * n + j]); anorm = std::max(anorm, c); }
    if (lu_solve(a, n, b, w) == 0) return 1e300;
    for (int j = 0; j < n; j++) { double c = 0; for (int i = 0; i < n; i++) c += std::fabs(b[i * w + nb + j]); inorm = std::max(inorm, c); }
    double c = anorm * inorm; return std::isfinite(c) ? c : 1e300;
}

// Jacobi eigen-decomposition of a symmetric 3x3: eigenvalues ascending in w, eigenvectors in the columns of V
void eig3(const double* S, double* w, double* V) {
    double a[9]; std::memcpy(a, S, sizeof a);
    double v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = std::fabs(a[1]) + std::fabs(a[2]) + std::fabs(a[5]);
        if (off < 1e-300 || off < 1e-17 * (std::fabs(a[0]) + std::fabs(a[4]) + std::fabs(a[8]))) break;
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            double apq = a[p * 3 + q];
            if (apq == 0) continue;
            double th = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
            double t = sign_(1.0, th) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
            for (int k = 0; k < 3; k++) { double x = a[k * 3 + p], y = a[k * 3 + q]; a[k * 3 + p] = c * x - s * y; a[k * 3 + q] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { double x = a[p * 3 + k], y = a[q * 3 + k]; a[p * 3 + k] = c * x - s * y; a[q * 3 + k] = s * x + c * y; }
            for (int k = 0; k < 3; k++) { double x = v[k * 3 + p], y = v[k * 3 + q]; v[k * 3 + p] = c * x - s * y; v[k * 3 + q] = s * x + c * y; }
        }
    }
    int idx[3] = {0, 1, 2}; double d[3] = {a[0], a[4], a[8]};
    std::sort(idx, idx + 3, [&](int i, int j) { return d[i] < d[j]; });
    for (int k = 0; k < 3; k++) { w[k] = d[idx[k]]; for (int i = 0; i < 3; i++) V[i * 3 + k] = v[i * 3 + idx[k]]; }
}

// real angles t with det(K0 + Kc cos t + Ks sin t) = 0, n x n (n <= 12).  t = delta + phi, mu = cot(phi / 2):
// (K0 + Kc') mu^2 + 2 Ks' mu + (K0 - Kc') = 0  ->  real eigenvalues of the 2n x 2n companion matrix.
int mobius_roots(const double* K0, const double* Kc, const double* Ks, int n, double* th, bool* regular, double* cond = nullptr) {
    double Q0[144], X[12 * 36], bX[12 * 24]; double best = 1e300, bd = 0; const int w = 3 * n;
    for (int t = 0; t < 4; t++) {
        double cd = std::cos(DELTAS[t]), sd = std::sin(DELTAS[t]);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            double kc = Kc[i * n + j] * cd + Ks[i * n + j] * sd, ks = Ks[i * n + j] * cd - Kc[i * n + j] * sd, k0 = K0[i * n + j];
            Q0[i * n + j] = k0 + kc; X[i * w + j] = k0 - kc; X[i * w + n + j] = 2 * ks; X[i * w + 2 * n + j] = i == j ? 1.0 : 0.0;
        }
        double cnd = solve_cond(Q0, n, X, 2 * n);
        if (cnd < best) { best = cnd; bd = DELTAS[t]; for (int i = 0; i < n; i++) std::memcpy(bX + i * 2 * n, X + i * w, sizeof(double) * 2 * n); }
        if (cnd < 1e7) break;
    }
    *regular = best <= 1e13;
    if (cond) *cond = best;
    if (!*regular) return 0;
    int N = 2 * n; double C[576], wr[24], wi[24];
    std::memset(C, 0, sizeof(double) * N * N);
    for (int i = 0; i < n; i++) {
        C[i * N + n + i] = 1;
        for (int j = 0; j < N; j++) C[(n + i) * N + j] = -bX[i * N + j];
    }
    balanc(C, N); elmhes(C, N);
    if (!hqr(C, N, wr, wi)) { *regular = false; return 0; }
    int k = 0;
    for (int i = 0; i < N; i++)
        if (std::fabs(wi[i]) <= ROOT_TOL * (1 + wr[i] * wr[i]) / 2) th[k++] = wrap(bd + 2 * std::atan2(1.0, wr[i]));
    return k;
}

// Householder QR with column pivoting of Q (14 x 8, row-major, destroyed); the reflectors are applied to L (14 x nc).
// Returns the rank; rows rank .. 13 of L are then the combinations free of the eliminated products.
int null_apply(double* Q, double* L, int nc) {
    const int m = 14, n = 8; int rank = 0; double r00 = 0;
    for (int k = 0; k < n; k++) {
        int piv = k; double big = -1;
        for (int j = k; j < n; j++) { double s = 0; for (int i = k; i < m; i++) s += Q[i * n + j] * Q[i * n + j]; if (s > big) { big = s; piv = j; } }
        if (piv != k) for (int i = 0; i < m; i++) std::swap(Q[i * n + k], Q[i * n + piv]);
        double nrm = std::sqrt(big);
        if (k == 0) r00 = nrm;
        if (nrm <= 1e-9 * r00 || nrm == 0) break;
        rank++;
        double v[14], alpha = Q[k * n + k] >= 0 ? -nrm : nrm;
        for (int i = k; i < m; i++) v[i] = Q[i * n + k];
        v[k] -= alpha;
        double vv = 0; for (int i = k; i < m; i++) vv += v[i] * v[i];
        if (vv == 0) continue;
        double beta = 2 / vv;
        for (int j = k; j < n; j++) { double s = 0; for (int i = k; i < m; i++) s += v[i] * Q[i * n + j]; s *= beta; for (int i = k; i < m; i++) Q[i * n + j] -= s * v[i]; }
        for (int j = 0; j < nc; j++) { double s = 0; for (int i = k; i < m; i++) s += v[i] * L[i * nc + j]; s *= beta; for (int i = k; i < m; i++) L[i * nc + j] -= s * v[i]; }
    }
    return rank;
}

struct Work { double R[MAXR * 27]; int n; double W[16]; int path; };

// The loop Rz(q1) F1 ... Rz(q6) F6 (T^-1 B) = I started at joint k + 1: link transforms G[0..5] of a chain of the same form
// whose joints 3, 4, 5 are the kept joints (original joints k+3, k+4, k+5, cyclically).  The target sits in G[5 - k].
struct Chain { double G[6][16], Gi[6][16]; int k; };
void make_chain(const Robot& rb, int k, const double* T, Chain& ch) {
    ch.k = k;
    for (int i = 0; i < 6; i++) {
        int j = k + i;
        if (j == 5) { double Ti[16], t[16]; inv_rigid(T, Ti); mul44(rb.F[5], Ti, t); mul44(t, rb.B, ch.G[i]); inv_rigid(ch.G[i], ch.Gi[i]); }
        else { j = j < 5 ? j : j - 6; std::memcpy(ch.G[i], rb.F[j], sizeof ch.G[i]); std::memcpy(ch.Gi[i], rb.Fi[j], sizeof ch.Gi[i]); }
    }
}

// values on the 3 x 3 x 3 grid -> coefficients of (1, cos, sin)^3, one axis at a time
void dft3(const Robot& rb, const double (*V)[14], double* L) {
    double t1[27][14], t2[27][14];
    for (int x = 0; x < 3; x++) for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) for (int k = 0; k < 14; k++)
        t1[x * 9 + b * 3 + c][k] = rb.D3[x * 3] * V[b * 3 + c][k] + rb.D3[x * 3 + 1] * V[9 + b * 3 + c][k] + rb.D3[x * 3 + 2] * V[18 + b * 3 + c][k];
    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) for (int c = 0; c < 3; c++) for (int k = 0; k < 14; k++)
        t2[x * 9 + y * 3 + c][k] = rb.D3[y * 3] * t1[x * 9 + c][k] + rb.D3[y * 3 + 1] * t1[x * 9 + 3 + c][k] + rb.D3[y * 3 + 2] * t1[x * 9 + 6 + c][k];
    for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) for (int z = 0; z < 3; z++) for (int k = 0; k < 14; k++)
        L[(x * 9 + y * 3 + z) * 14 + k] = rb.D3[z * 3] * t2[x * 9 + y * 3][k] + rb.D3[z * 3 + 1] * t2[x * 9 + y * 3 + 1][k] + rb.D3[z * 3 + 2] * t2[x * 9 + y * 3 + 2][k];
}
void left_A(const Robot& rb, const double (*G)[16], double* L) {             // Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
    double V[27][14], X[16], t[16], Y[3][16];
    for (int c = 0; c < 3; c++) rz_left(rb.CG[c], rb.SG[c], G[4], Y[c]);
    for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) {
        mul44(G[3], Y[c], t); rz_left(rb.CG[b], rb.SG[b], t, X); mul44(G[2], X, t);
        for (int a = 0; a < 3; a++) { rz_left(rb.CG[a], rb.SG[a], t, X); q14(X, V[a * 9 + b * 3 + c]); }
    }
    dft3(rb, V, L);
}
void left_B(const Robot& rb, const double (*Gi)[16], double* L) {            // Rz(-q5) G4^-1 Rz(-q4) G3^-1 Rz(-q3) G2^-1
    double V[27][14], X[16], t[16], Y[3][16];
    for (int a = 0; a < 3; a++) rz_left(rb.CG[a], -rb.SG[a], Gi[1], Y[a]);
    for (int b = 0; b < 3; b++) for (int a = 0; a < 3; a++) {
        mul44(Gi[2], Y[a], t); rz_left(rb.CG[b], -rb.SG[b], t, X); mul44(Gi[3], X, t);
        for (int c = 0; c < 3; c++) { rz_left(rb.CG[c], -rb.SG[c], t, X); q14(X, V[a * 9 + b * 3 + c]); }
    }
    dft3(rb, V, L);
}

// step 1: the merged equations R[row][a3*9 + a4*3 + a5] of the chain
void equations(const Robot& rb, const Chain& ch, Work& wk) {
    const double* W = ch.Gi[5]; const double* Wi = ch.G[5]; double tmp[16], P[3][16], X[16], Y[9][14], Lt[27 * 14];
    std::memcpy(wk.W, W, sizeof wk.W);
    wk.n = 0;
    for (int route = 0; route < 2; route++) {
        for (int a = 0; a < 3; a++) {
            if (route == 0) { rz_left(rb.CG[a], -rb.SG[a], W, tmp); mul44(ch.Gi[0], tmp, P[a]); }          // G1^-1 Rz(-q1) W
            else { rz_left(rb.CG[a], rb.SG[a], ch.G[0], tmp); mul44(Wi, tmp, P[a]); }                       // W^-1 Rz(q1) G1
        }
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            if (route == 0) { rz_left(rb.CG[b], -rb.SG[b], P[a], tmp); mul44(ch.Gi[1], tmp, X); }           // G2^-1 Rz(-q2) ...
            else { rz_left(rb.CG[b], rb.SG[b], P[a], tmp); mul44(ch.G[4], tmp, X); }                        // G5 Rz(q6) ...
            q14(X, Y[a * 3 + b]);
        }
        double c[9][14];                                                       // c[x*3 + y][k]
        for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) for (int k = 0; k < 14; k++) {
            double s = 0;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) s += rb.D3[x * 3 + a] * rb.D3[y * 3 + b] * Y[a * 3 + b][k];
            c[x * 3 + y][k] = s;
        }
        const double* Ls = rb.Lk[ch.k][route];                                 // the left side: stored, or computed for this target
        if (route == 0 && !constA(ch.k)) { left_A(rb, ch.G, Lt); Ls = Lt; }
        if (route == 1 && !constB(ch.k)) { left_B(rb, ch.Gi, Lt); Ls = Lt; }
        double Q8[14 * 8], L[14 * 27];
        for (int k = 0; k < 14; k++) {
            for (int j = 0; j < 8; j++) Q8[k * 8 + j] = c[j + 1][k];
            for (int j = 0; j < 27; j++) L[k * 27 + j] = Ls[j * 14 + k];
            L[k * 27] -= c[0][k];
        }
        int r = null_apply(Q8, L, 27); double mx = 0;
        for (int i = r; i < 14; i++) for (int j = 0; j < 27; j++) mx = std::max(mx, std::fabs(L[i * 27 + j]));
        if (mx == 0) mx = 1;
        for (int i = r; i < 14 && wk.n < MAXR; i++, wk.n++) for (int j = 0; j < 27; j++) wk.R[wk.n * 27 + j] = L[i * 27 + j] / mx;
    }
}

// step 2: the hidden angle q4
int roots_q4(const Robot& rb, const Work& wk, double* th, bool* regular, double* cond = nullptr) {
    int n = wk.n, m2 = 2 * n; double S[3][144];
    for (int b = 0; b < 3; b++) {
        double M[2 * MAXR * 12];
        for (int r = 0; r < n; r++) for (int g = 0; g < 3; g++) {
            double a0 = wk.R[r * 27 + b * 3 + g], a1 = wk.R[r * 27 + 9 + b * 3 + g], a2 = wk.R[r * 27 + 18 + b * 3 + g];
            double* c = M + r * 12; double* s = M + (n + r) * 12;
            c[g] = a0 + 0.5 * a1; c[3 + g] = 0.5 * a2; c[6 + g] = 0.5 * a1; c[9 + g] = 0.5 * a2;          // times cos(q3/2)
            s[g] = 0.5 * a2; s[3 + g] = a0 - 0.5 * a1; s[6 + g] = -0.5 * a2; s[9 + g] = 0.5 * a1;         // times sin(q3/2)
        }
        for (int i = 0; i < 12; i++) for (int j = 0; j < 12; j++) {
            double acc = 0; const double* g = rb.G + i * 2 * MAXR;
            for (int k = 0; k < m2; k++) acc += g[k] * M[k * 12 + j];
            S[b][i * 12 + j] = acc;
        }
    }
    int k = mobius_roots(S[0], S[1], S[2], 12, th, regular, cond);
    std::sort(th, th + k);
    int u = 0;
    for (int i = 0; i < k; i++) if (u == 0 || th[i] - th[u - 1] > 1e-9) th[u++] = th[i];
    return u;
}

// step 2, main path: 8 combinations of the equations times the FOUR multipliers {cos, sin}(q3/2) x {cos, sin}(q5/2) are
// linear in 16 unknowns {C1, S1, C3, S3}(q3) x {C1, S1, C3, S3}(q5):  M(q4) = M0 + Mc cos q4 + Ms sin q4, 32 x 16.
// Projected on the left null space of M(q*), S(q4) = N*^T M(q4) is 16 x 16 and vanishes at q*:
//   S = 2 sin(psi) (cos(psi) R' - sin(psi) P),  psi = (q4 - q*) / 2,
// so the roots are the real eigenvalues tan(psi) of P^-1 R', a 16 x 16 matrix: no root is added by the construction.
const double PCd[3][4] = {{1, 0, 0, 0}, {0.5, 0, 0.5, 0}, {0, 0.5, 0, 0.5}}, PSd[3][4] = {{0, 1, 0, 0}, {0, -0.5, 0, 0.5}, {0.5, 0, -0.5, 0}};
int roots_q4_16(const Robot& rb, const Work& wk, double* th, bool* regular) {
    const int n = wk.n; double R8[8 * 27], M[3][32 * 16];
    for (int e = 0; e < 8; e++) for (int j = 0; j < 27; j++) { double acc = 0; for (int r = 0; r < n; r++) acc += rb.G8[e * MAXR + r] * wk.R[r * 27 + j]; R8[e * 27 + j] = acc; }
    for (int b = 0; b < 3; b++) for (int e = 0; e < 8; e++) {
        double X[2][3][4];                                                     // contraction with the q5 pattern
        for (int a = 0; a < 3; a++) for (int l = 0; l < 4; l++) {
            const double* r = R8 + e * 27 + a * 9 + b * 3;
            X[0][a][l] = r[0] * PCd[0][l] + r[1] * PCd[1][l] + r[2] * PCd[2][l];
            X[1][a][l] = r[0] * PSd[0][l] + r[1] * PSd[1][l] + r[2] * PSd[2][l];
        }
        for (int m3 = 0; m3 < 2; m3++) for (int m5 = 0; m5 < 2; m5++) {
            const double (*P3)[4] = m3 == 0 ? PCd : PSd; double* row = M[b] + ((m3 * 2 + m5) * 8 + e) * 16;
            for (int k = 0; k < 4; k++) for (int l = 0; l < 4; l++) row[k * 4 + l] = P3[0][k] * X[m5][0][l] + P3[1][k] * X[m5][1][l] + P3[2][k] * X[m5][2][l];
        }
    }
    double best = 1e300, bX[256], bts = 0;
    for (int t = 0; t < 4; t++) {
        double ts = DELTAS[t] + PI, cs = std::cos(ts), sn = std::sin(ts);
        double A[32 * 16], C[32 * 32];                                         // A = M(q*),  C = [Mc | Ms]
        for (int i = 0; i < 32; i++) for (int j = 0; j < 16; j++) { A[i * 16 + j] = M[0][i * 16 + j] + M[1][i * 16 + j] * cs + M[2][i * 16 + j] * sn; C[i * 32 + j] = M[1][i * 16 + j]; C[i * 32 + 16 + j] = M[2][i * 16 + j]; }
        double dmin = 1e300, dmax = 0;
        for (int k = 0; k < 16; k++) {                                         // Householder QR of A, applied to C
            double nrm = 0; for (int i = k; i < 32; i++) nrm += A[i * 16 + k] * A[i * 16 + k];
            nrm = std::sqrt(nrm); dmin = std::min(dmin, nrm); dmax = std::max(dmax, nrm);
            if (nrm == 0) { dmin = 0; break; }
            double v[32], alpha = A[k * 16 + k] >= 0 ? -nrm : nrm;
            for (int i = k; i < 32; i++) v[i] = A[i * 16 + k];
            v[k] -= alpha; double vv = 0; for (int i = k; i < 32; i++) vv += v[i] * v[i];
            double beta = 2 / vv;
            for (int j = k + 1; j < 16; j++) { double sum = 0; for (int i = k; i < 32; i++) sum += v[i] * A[i * 16 + j]; sum *= beta; for (int i = k; i < 32; i++) A[i * 16 + j] -= sum * v[i]; }
            double w[32];
            for (int j = 0; j < 32; j++) w[j] = 0;
            for (int i = k; i < 32; i++) { const double vi = v[i]; const double* c = C + i * 32; for (int j = 0; j < 32; j++) w[j] += vi * c[j]; }
            for (int i = k; i < 32; i++) { const double vi = v[i] * beta; double* c = C + i * 32; for (int j = 0; j < 32; j++) c[j] -= vi * w[j]; }
        }
        if (dmin <= 1e-10 * dmax) continue;                                    // q* is (close to) a root, or the 32 rows are dependent
        double P[256], X[16 * 32];                                             // right-hand sides: R' and the identity
        for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) {
            double sc = C[(16 + i) * 32 + j], ss = C[(16 + i) * 32 + 16 + j];
            P[i * 16 + j] = sc * cs + ss * sn; X[i * 32 + j] = -sc * sn + ss * cs; X[i * 32 + 16 + j] = i == j ? 1.0 : 0.0;
        }
        double cnd = solve_cond(P, 16, X, 16);
        if (cnd < best) { best = cnd; bts = ts; for (int i = 0; i < 16; i++) std::memcpy(bX + i * 16, X + i * 32, sizeof(double) * 16); }
        if (cnd < 1e6) break;
    }
    *regular = best <= 1e7;
    if (!*regular) return 0;
    double wr[16], wi[16];
    balanc(bX, 16); elmhes(bX, 16);
    if (!hqr(bX, 16, wr, wi)) { *regular = false; return 0; }
    int k = 0;
    for (int i = 0; i < 16; i++) if (std::fabs(wi[i]) <= ROOT_TOL * (1 + wr[i] * wr[i]) / 2) th[k++] = wrap(bts + 2 * std::atan(wr[i]));
    std::sort(th, th + k);
    int u = 0;
    for (int i = 0; i < k; i++) if (u == 0 || th[i] - th[u - 1] > 1e-9) th[u++] = th[i];
    return u;
}

// step 3, fast path: with q4 known the equations are LINEAR in the 8 products of (1, cos q3, sin q3) x (1, cos q5, sin q5).
// The n x 9 matrix H(q4) has rank 8 at a simple solution; its null vector is (1, c3, s3) x (1, c5, s5).
// Returns the number of pairs (0 or 1); *sure is false when the general path must be consulted too: rank < 8, or the null
// vector is not accurately such a product (an inaccurate root q4).  Every candidate is refined and its pose is checked.
int fast_linear(const Work& wk, double t4, double* t3, double* t5, bool* sure) {
    const int n = wk.n; double H[MAXR * 9], c4 = std::cos(t4), s4 = std::sin(t4); int cp[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int r = 0; r < n; r++) for (int a = 0; a < 3; a++) for (int g = 0; g < 3; g++) {
        const double* x = wk.R + r * 27 + a * 9 + g; H[r * 9 + a * 3 + g] = x[0] + x[3] * c4 + x[6] * s4;
    }
    double p0 = 0; *sure = false;
    for (int k = 0; k < 9; k++) {                                              // elimination with complete pivoting
        int pi = k, pj = k; double big = -1;
        for (int i = k; i < n; i++) for (int j = k; j < 9; j++) if (std::fabs(H[i * 9 + j]) > big) { big = std::fabs(H[i * 9 + j]); pi = i; pj = j; }
        if (k == 0) p0 = big;
        if (k == 8) { if (big > 1e-2 * p0) { *sure = true; return 0; } break; }   // rank 9: no solution at this q4
        if (big <= 1e-7 * p0) return 0;                                        // rank < 8: several solutions share this q4
        if (pi != k) for (int j = 0; j < 9; j++) std::swap(H[k * 9 + j], H[pi * 9 + j]);
        if (pj != k) { for (int i = 0; i < n; i++) std::swap(H[i * 9 + k], H[i * 9 + pj]); std::swap(cp[k], cp[pj]); }
        double d = 1 / H[k * 9 + k];
        for (int i = k + 1; i < n; i++) { double f = H[i * 9 + k] * d; if (f != 0) for (int j = k + 1; j < 9; j++) H[i * 9 + j] -= f * H[k * 9 + j]; }
    }
    double x[9], m[9]; x[8] = 1;
    for (int i = 7; i >= 0; i--) { double sum = 0; for (int j = i + 1; j < 9; j++) sum += H[i * 9 + j] * x[j]; x[i] = -sum / H[i * 9 + i]; }
    for (int j = 0; j < 9; j++) m[cp[j]] = x[j];
    if (std::fabs(m[0]) < 1e-9 * (std::fabs(m[1]) + std::fabs(m[2]) + std::fabs(m[3]) + std::fabs(m[6]) + 1e-300)) return 0;
    double c5 = m[1] / m[0], s5 = m[2] / m[0], c3 = m[3] / m[0], s3 = m[6] / m[0];
    double dev = std::max(std::max(std::fabs(c3 * c3 + s3 * s3 - 1), std::fabs(c5 * c5 + s5 * s5 - 1)),
                          std::max(std::max(std::fabs(m[4] / m[0] - c3 * c5), std::fabs(m[5] / m[0] - c3 * s5)), std::max(std::fabs(m[7] / m[0] - s3 * c5), std::fabs(m[8] / m[0] - s3 * s5))));
    if (!(dev < 0.3)) return 0;
    *sure = dev < 1e-6;
    *t3 = std::atan2(s3, c3); *t5 = std::atan2(s5, c5); return 1;
}

// step 3, general path: (q3, q5) for one q4.  q3 from a 6 x 6 eigenvalue problem and q5 from a null vector, or with the
// roles of the two angles exchanged if that 6 x 6 problem is the better conditioned one.
int roots_q3q5(const Robot& rb, const Work& wk, double t4, double* t3o, double* t5o, bool* cont) {
    int n = wk.n; double c4 = std::cos(t4), s4 = std::sin(t4); double K[3][MAXR * 3], Kz[3][9];
    double th3[6]; bool reg = false; int k3 = 0, cnt = 0;
    auto build = [&](bool swap) {                                              // K[a][r, g]: a belongs to the hidden angle
        for (int r = 0; r < n; r++) for (int a = 0; a < 3; a++) for (int g = 0; g < 3; g++) {
            const double* x = wk.R + r * 27 + (swap ? g * 9 + a : a * 9 + g); K[a][r * 3 + g] = x[0] + x[3] * c4 + x[6] * s4;
        }
        for (int a = 0; a < 3; a++) for (int i = 0; i < 3; i++) for (int g = 0; g < 3; g++) {
            double acc = 0; for (int r = 0; r < n; r++) acc += rb.G3[i * MAXR + r] * K[a][r * 3 + g];
            Kz[a][i * 3 + g] = acc;
        }
        double cnd = 1e300; k3 = mobius_roots(Kz[0], Kz[1], Kz[2], 3, th3, &reg, &cnd); return cnd;
    };
    bool swap = false; double c0 = build(false);
    if (c0 >= 1e6) { if (build(true) < c0) swap = true; else build(false); }
    if (!reg) *cont = true;                                                    // the angle is not determined at this q4
    double scale2 = 0;
    for (int a = 0; a < 3; a++) for (int j = 0; j < n * 3; j++) scale2 += K[a][j] * K[a][j];
    for (int i = 0; i < k3; i++) {
        double c3 = std::cos(th3[i]), s3 = std::sin(th3[i]), S[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int r = 0; r < n; r++) {
            double v[3];
            for (int g = 0; g < 3; g++) v[g] = K[0][r * 3 + g] + K[1][r * 3 + g] * c3 + K[2][r * 3 + g] * s3;
            for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) S[x * 3 + y] += v[x] * v[y];
        }
        double w[3], V[9]; eig3(S, w, V);
        if (w[2] <= 1e-14 * scale2) { *cont = true; continue; }                // K vanishes: any value of the other angle solves the equations (a continuum)
        double tol2 = SING_TOL * SING_TOL * w[2];
        if (w[0] > tol2) continue;                                             // a root of the projection only
        if (w[1] > tol2) {
            double v0 = V[0], v1 = V[3], v2 = V[6];
            if (std::fabs(v0) > 1e-9 && std::fabs(std::hypot(v1, v2) / std::fabs(v0) - 1) < 0.1 && cnt < MAXSOL) { t3o[cnt] = th3[i]; t5o[cnt++] = std::atan2(v2 / v0, v1 / v0); }
        } else {                                                               // two-dimensional null space: a conic
            double N0[3] = {V[1], V[4], V[7]}, N1[3] = {V[0], V[3], V[6]};
            double a = N0[0] * N0[0] - N0[1] * N0[1] - N0[2] * N0[2], b = N0[0] * N1[0] - N0[1] * N1[1] - N0[2] * N1[2], c = N1[0] * N1[0] - N1[1] * N1[1] - N1[2] * N1[2];
            double xs[2][2]; int nx = 0;
            if (std::fabs(c) > 1e-12 * std::max(std::max(std::fabs(a), std::fabs(b)), 1e-300)) {
                double disc = b * b - a * c;
                if (disc >= -1e-12 * (b * b + std::fabs(a * c))) { double rt = std::sqrt(std::max(disc, 0.0)); xs[0][0] = 1; xs[0][1] = (-b + rt) / c; xs[1][0] = 1; xs[1][1] = (-b - rt) / c; nx = 2; }
            } else { xs[0][0] = 0; xs[0][1] = 1; nx = 1; if (std::fabs(b) > 1e-300) { xs[1][0] = 1; xs[1][1] = -a / (2 * b); nx = 2; } }
            for (int j = 0; j < nx; j++) {
                double v0 = N0[0] * xs[j][0] + N1[0] * xs[j][1], v1 = N0[1] * xs[j][0] + N1[1] * xs[j][1], v2 = N0[2] * xs[j][0] + N1[2] * xs[j][1];
                if (std::fabs(v0) > 1e-9 && cnt < MAXSOL) { t3o[cnt] = th3[i]; t5o[cnt++] = std::atan2(v2 / v0, v1 / v0); }
            }
        }
    }
    if (swap) for (int i = 0; i < cnt; i++) std::swap(t3o[i], t5o[i]);
    return cnt;
}

// step 4: q1, q2, q6 in closed form; appends to Q (n x 6), returns the new count
int complete(const Chain& ch, const double* W, double t3, double t4, double t5, double* Q, int cnt, bool* cont) {
    double X[16], V[16], tmp[16];
    rz_left(std::cos(t5), std::sin(t5), ch.G[4], X); mul44(ch.G[3], X, tmp);
    rz_left(std::cos(t4), std::sin(t4), tmp, X); mul44(ch.G[2], X, tmp);
    rz_left(std::cos(t3), std::sin(t3), tmp, X); mul44(ch.G[1], X, V);       // G2 Rz(q3) G3 Rz(q4) G4 Rz(q5) G5
    const double* F1 = ch.G[0];
    double vu[3] = {V[2], V[6], V[10]}, vp[3] = {V[3], V[7], V[11]}, wu[3] = {W[2], W[6], W[10]}, wp[3] = {W[3], W[7], W[11]};
    double t1[3] = {F1[3], F1[7], F1[11]}, f3[3] = {F1[8], F1[9], F1[10]}, g[3];
    for (int j = 0; j < 3; j++) g[j] = t1[0] * F1[j] + t1[1] * F1[4 + j] + t1[2] * F1[8 + j];
    double A[4][2], b[4];
    auto row = [](const double* h, const double* v, double* o) { o[0] = h[0] * v[0] + h[1] * v[1]; o[1] = h[1] * v[0] - h[0] * v[1]; };
    double g2[3] = {2 * g[0], 2 * g[1], 2 * g[2]};
    row(f3, vu, A[0]); row(f3, vp, A[1]); row(g2, vp, A[2]); row(g, vu, A[3]);
    double dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }(wp, wp);
    b[0] = wu[2] - f3[2] * vu[2];
    b[1] = wp[2] - t1[2] - f3[2] * vp[2];
    b[2] = dot - (vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]) - (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]) - 2 * g[2] * vp[2];
    b[3] = (wp[0] * wu[0] + wp[1] * wu[1] + wp[2] * wu[2]) - (vp[0] * vu[0] + vp[1] * vu[1] + vp[2] * vu[2]) - g[2] * vu[2];
    // singular value decomposition of the 4 x 2 matrix through its 2 x 2 Gram matrix (closed form)
    double s00 = 0, s01 = 0, s11 = 0, r0 = 0, r1 = 0;
    for (int i = 0; i < 4; i++) { s00 += A[i][0] * A[i][0]; s01 += A[i][0] * A[i][1]; s11 += A[i][1] * A[i][1]; r0 += A[i][0] * b[i]; r1 += A[i][1] * b[i]; }
    double tr = s00 + s11, df = std::hypot(s00 - s11, 2 * s01), l0 = 0.5 * (tr + df);
    if (l0 < 1e-24) { *cont = true; return cnt; }                              // q2 is not determined: a continuum
    // second singular value from a QR step (accurate when the Gram matrix is nearly singular)
    double e0[2]; { double ang = 0.5 * std::atan2(2 * s01, s00 - s11); e0[0] = std::cos(ang); e0[1] = std::sin(ang); }
    double e1[2] = {-e0[1], e0[0]}, n0 = 0, n1 = 0, c01 = 0;
    for (int i = 0; i < 4; i++) { double p = A[i][0] * e0[0] + A[i][1] * e0[1], q = A[i][0] * e1[0] + A[i][1] * e1[1]; n0 += p * p; n1 += q * q; c01 += p * q; }
    double sv0 = std::sqrt(n0), sv1 = std::sqrt(std::max(n1 - c01 * c01 / n0, 0.0));
    double q2s[2]; int nq = 0;
    if (sv1 > 1e-7 * sv0) {
        double det = s00 * s11 - s01 * s01, x = (s11 * r0 - s01 * r1) / det, y = (s00 * r1 - s01 * r0) / det;
        q2s[nq++] = std::atan2(y, x);
    } else {                                                                   // one independent equation: two values of q2
        double pb = 0; for (int i = 0; i < 4; i++) pb += (A[i][0] * e0[0] + A[i][1] * e0[1]) * b[i];
        double al = pb / n0, h = 1 - al * al;
        if (h >= -1e-9) { double rt = std::sqrt(std::max(h, 0.0)); for (int sg = -1; sg <= 1; sg += 2) q2s[nq++] = std::atan2(al * e0[1] + sg * rt * e1[1], al * e0[0] + sg * rt * e1[0]); }
    }
    for (int i = 0; i < nq && cnt < MAXC; i++) {
        double Y[16]; rz_left(std::cos(q2s[i]), std::sin(q2s[i]), V, tmp); mul44(F1, tmp, Y);
        double yu[2] = {Y[2], Y[6]}, yp[2] = {Y[3], Y[7]};
        double q1 = std::atan2(yu[0] * wu[1] - yu[1] * wu[0] + yp[0] * wp[1] - yp[1] * wp[0], yu[0] * wu[0] + yu[1] * wu[1] + yp[0] * wp[0] + yp[1] * wp[1]);
        double Z[16]; rz_left(std::cos(q1), std::sin(q1), Y, Z);
        double r10 = Z[1] * W[0] + Z[5] * W[4] + Z[9] * W[8], r00 = Z[0] * W[0] + Z[4] * W[4] + Z[8] * W[8];   // (Z^T W)[1][0], [0][0]
        double* q = Q + cnt * 6; q[0] = q1; q[1] = q2s[i]; q[2] = t3; q[3] = t4; q[4] = t5; q[5] = std::atan2(r10, r00); cnt++;
    }
    return cnt;
}

// Newton steps on the 12 pose residuals (Gauss-Newton through the 6 x 6 normal equations); returns the final max residual
double polish(const Robot& rb, const double* T, double* q, double* jcond) {   // *jcond: condition number of J^T J at the last step
    double res = 1e300;
    for (int it = 0; it < 31; it++) {                                          // 7 steps; more only while the pose is not yet met
        double M[16], tmp[16], wax[6][3], org[6][3];
        std::memcpy(M, rb.B, sizeof M);
        for (int j = 0; j < 6; j++) {
            wax[j][0] = M[2]; wax[j][1] = M[6]; wax[j][2] = M[10]; org[j][0] = M[3]; org[j][1] = M[7]; org[j][2] = M[11];
            double c = std::cos(q[j]), s = std::sin(q[j]);
            for (int i = 0; i < 3; i++) { double x = M[i * 4], y = M[i * 4 + 1]; tmp[i * 4] = c * x + s * y; tmp[i * 4 + 1] = -s * x + c * y; tmp[i * 4 + 2] = M[i * 4 + 2]; tmp[i * 4 + 3] = M[i * 4 + 3]; }
            tmp[12] = tmp[13] = tmp[14] = 0; tmp[15] = 1;
            mul44(tmp, rb.F[j], M);
        }
        double r[12]; res = 0;
        for (int i = 0; i < 3; i++) { r[i] = M[i * 4 + 3] - T[i * 4 + 3]; for (int j = 0; j < 3; j++) r[3 + i * 3 + j] = M[i * 4 + j] - T[i * 4 + j]; }
        for (int i = 0; i < 12; i++) res = std::max(res, std::fabs(r[i]));
        if ((res < 2e-15 && it > 0) || (it >= 6 && res < 1e-12) || it == 30) break;
        double J[12][6];
        for (int k = 0; k < 6; k++) {
            const double* w = wax[k]; double d[3] = {M[3] - org[k][0], M[7] - org[k][1], M[11] - org[k][2]};
            J[0][k] = w[1] * d[2] - w[2] * d[1]; J[1][k] = w[2] * d[0] - w[0] * d[2]; J[2][k] = w[0] * d[1] - w[1] * d[0];
            for (int j = 0; j < 3; j++) {                                      // column j of [w]x R
                double c0 = M[j], c1 = M[4 + j], c2 = M[8 + j];
                J[3 + j][k] = w[1] * c2 - w[2] * c1; J[6 + j][k] = w[2] * c0 - w[0] * c2; J[9 + j][k] = w[0] * c1 - w[1] * c0;
            }
        }
        double N[36], g[6];
        for (int a = 0; a < 6; a++) { double s = 0; for (int i = 0; i < 12; i++) s += J[i][a] * r[i]; g[a] = s; for (int b2 = 0; b2 < 6; b2++) { double t = 0; for (int i = 0; i < 12; i++) t += J[i][a] * J[i][b2]; N[a * 6 + b2] = t; } }
        double X[6 * 7];                                                       // right-hand sides: the gradient and the identity
        for (int a = 0; a < 6; a++) { X[a * 7] = g[a]; for (int b2 = 0; b2 < 6; b2++) X[a * 7 + 1 + b2] = a == b2 ? 1.0 : 0.0; }
        *jcond = solve_cond(N, 6, X, 1);
        if (*jcond >= 1e300) break;
        double mx = 0; for (int a = 0; a < 6; a++) { q[a] -= X[a * 7]; mx = std::max(mx, std::fabs(X[a * 7])); }
        if (mx < 1e-15) { it = 29; }
    }
    return res;
}

// A kept triple qualifies unless it has failed twice or more and in more than one eighth of its counted tries.  A triple that
// was never tried qualifies.
inline bool qualifies(const Robot& rb, int k) {
    const int f = rb.nf[k].load(std::memory_order_relaxed), n = f + rb.np[k].load(std::memory_order_relaxed);
    return !(f >= 2 && f * 8 > n);
}
// The kept triple whose 16 x 16 problem is tried: the first one in the order KORDER that qualifies.  If none does: the one
// with the smallest share of failures, provided that share is below one half (a try that fails costs as much as it saves when
// it passes); otherwise none (-1), and the fallback is used at once.  solving: the call belongs to a solve; in the case that
// no triple qualifies the counts are cleared now and then, so that the triples are looked at again.
inline int first_set(const Robot& rb, bool solving = false) {
    int best = -1; double share = 0.5;
    for (int i = 0; i < 6; i++) {
        const int k = KORDER[i]; if (qualifies(rb, k)) return k;
        const int f = rb.nf[k].load(std::memory_order_relaxed), n = f + rb.np[k].load(std::memory_order_relaxed);
        if ((double)f / n < share) { share = (double)f / n; best = k; }
    }
    if (solving && rb.stale.fetch_add(1, std::memory_order_relaxed) >= 4096) {
        for (int k = 0; k < 6; k++) { rb.np[k].store(0, std::memory_order_relaxed); rb.nf[k].store(0, std::memory_order_relaxed); }
        rb.stale.store(0, std::memory_order_relaxed);
    }
    return best;
}
// what a solve has seen of the 16 x 16 problem of triple k: counted, and old counts fade (both are halved at 64 tries)
inline void learn(const Robot& rb, int k, bool passed) {
    (passed ? rb.np[k] : rb.nf[k]).fetch_add(1, std::memory_order_relaxed);
    const int a = rb.np[k].load(std::memory_order_relaxed), b = rb.nf[k].load(std::memory_order_relaxed);
    if (a + b >= 64) { rb.np[k].store(a / 2, std::memory_order_relaxed); rb.nf[k].store(b / 2, std::memory_order_relaxed); }
}
// whether triple k would qualify with one more failure counted (the counts are left as they are)
inline bool qualifies_after_failure(const Robot& rb, int k) {
    int a = rb.np[k].load(std::memory_order_relaxed), b = rb.nf[k].load(std::memory_order_relaxed) + 1;
    if (a + b >= 64) { a /= 2; b /= 2; }
    return !(b >= 2 && b * 8 > a + b);
}

// The 24 x 24 path of a target (in meters): the problem of the triple that is the best conditioned, which is the first good one
// in the order: the triples that qualify, then the others.  failed16: the triple whose 16 x 16 try has just failed for this
// target and is not counted yet (-1: none); it stands in the order where it would stand with that failure counted.  Returns the
// number of roots q4; ch, wk and *kk are those of the triple used.  *regular is false if the problems of all six triples fail.
// A target with a continuum of solutions usually leaves the problem of some triple regular (one whose joint q4 does not move
// along the continuum); the continuum is then found when the other joints are read.
int fallback24(const Robot& rb, const double* T, Chain& ch, Work& wk, double* th4, bool* regular, int* kk, int failed16) {
    int fb[6], nf = 0, n4 = 0;
    if (g_kept >= 0) fb[nf++] = g_kept;
    else for (int pass = 0; pass < 2; pass++) for (int i = 0; i < 6; i++) {
        const int k = KORDER[i]; if ((k == failed16 ? qualifies_after_failure(rb, k) : qualifies(rb, k)) == (pass == 0)) fb[nf++] = k;
    }
    double bestc = 1e301; int bi = 0, lasti = 0;
    for (int i = 0; i < nf; i++) {
        double cnd = 1e300; *kk = fb[i]; make_chain(rb, *kk, T, ch); equations(rb, ch, wk); wk.path = 24;
        n4 = roots_q4(rb, wk, th4, regular, &cnd); lasti = i;
        if (cnd < bestc) { bestc = cnd; bi = i; }
        if (cnd < 1e7) break;
    }
    if (bi != lasti) {                                                     // the best one was not the last one computed
        *kk = fb[bi]; make_chain(rb, *kk, T, ch); equations(rb, ch, wk); wk.path = 24; n4 = roots_q4(rb, wk, th4, regular);
    }
    return n4;
}

// force16: -2 = the triple is chosen from the counts; otherwise this triple is tried (-1: none).  tally (12 ints, may be null):
// the outcome of the 16 x 16 try is counted there, passes in [k] and failures in [6 + k], and the counts of the robot are left as they are.
// A failure is counted only if the solve ends with the target reported as regular.
int solve_meters(const Robot& rb, const double* T, double* Qout, int* info, int force16 = -2, int* tally = nullptr) {   // all solutions; the target in meters
    Work wk; Chain ch; double th4[24]; bool regular = false; int n4 = 0, kk = 0; wk.path = 16; wk.n = 0;
    const int k16 = g_kept >= 0 ? g_kept : force16 >= -1 ? force16 : first_set(rb, true);
    if (g_stage < 1) {                                                     // profiling: the equations of the first triple only
        kk = k16 >= 0 ? k16 : 0; make_chain(rb, kk, T, ch); equations(rb, ch, wk); return wk.n;
    }
    int failed16 = -1;                                                     // the triple whose 16 x 16 try failed for this target
    if (g_path != 24 && k16 >= 0) {                                        // the 16 x 16 problem of one kept triple
        kk = k16; make_chain(rb, kk, T, ch); equations(rb, ch, wk); n4 = roots_q4_16(rb, wk, th4, &regular);
        if (g_kept < 0) { if (!regular) failed16 = kk; else if (tally) tally[kk]++; else learn(rb, kk, true); }
    }
    if (!regular) {                                                        // its rank test fails: the 24 x 24 path
        n4 = fallback24(rb, T, ch, wk, th4, &regular, &kk, tally ? -1 : failed16);
    }
    if (g_stage < 2) return wk.n;
    if (g_stage < 3) return n4;
    double cand[MAXC * 6]; int nc = 0; bool cont = false;
    for (int i = 0; i < n4; i++) {
        double t3[MAXSOL + 1], t5[MAXSOL + 1]; bool sure = false; int k = g_fast ? fast_linear(wk, th4[i], t3, t5, &sure) : 0;
        if (!sure) k += roots_q3q5(rb, wk, th4[i], t3 + k, t5 + k, &cont);
        if (g_stage < 4) { nc += k; continue; }
        for (int j = 0; j < k; j++) nc = complete(ch, wk.W, t3[j], th4[i], t5[j], cand, nc, &cont);
    }
    if (g_stage < 5) return nc;
    int ns = 0; double rs[32];                                             // pose residual of each solution kept so far
    for (int i = 0; i < nc; i++) {
        double q[6];
        for (int j = 0; j < 6; j++) q[(kk + j) % 6] = cand[i * 6 + j];     // back to the original numbering of the joints
        double jc = 0, res = polish(rb, T, q, &jc);
        if (res >= rb.tol) continue;                                           // not converged on the target: no solution
        if (jc > 1e14) cont = true;                                            // a solution with a singular Jacobian: the target is not regular
        for (int j = 0; j < 6; j++) q[j] = wrap(q[j]);
        int same = -1;                                                         // a solution already kept that is closer than 1e-5 rad
        for (int s = 0; s < ns && same < 0; s++) {
            double d2 = 0; for (int j = 0; j < 6; j++) { double d = wrap(q[j] - Qout[s * 6 + j]); d2 += d * d; }
            if (d2 < 1e-10) same = s;
        }
        if (same >= 0) { if (res < rs[same]) { std::memcpy(Qout + same * 6, q, 6 * sizeof(double)); rs[same] = res; } }   // the more accurate of the two
        else if (ns < 32) { std::memcpy(Qout + ns * 6, q, 6 * sizeof(double)); rs[ns] = res; ns++; }
    }
    // The failure of the 16 x 16 try is counted only now, and only if the target is reported as regular.  A degenerate target
    // (a continuum of solutions, a solution with a singular Jacobian) says nothing about the triple that was tried.
    if (failed16 >= 0 && regular && !cont) { if (tally) tally[6 + failed16]++; else learn(rb, failed16, false); }
    double mg[32]; int inside = ns;                                        // margin of each solution to the joint limits
    for (int i = 0; i < ns; i++) mg[i] = 0;
    if (rb.nlim) {
        inside = 0;
        for (int i = 0; i < ns; i++) {
            double m = 1e300;
            for (int c = 0; c < 6; c++) if (rb.lo[c] < rb.hi[c]) {
                double& a = Qout[i * 6 + c]; a += 2 * PI * std::nearbyint((0.5 * (rb.lo[c] + rb.hi[c]) - a) / (2 * PI));   // the turn nearest to the middle of the range
                m = std::min(m, std::min(a - rb.lo[c], rb.hi[c] - a) / (rb.hi[c] - rb.lo[c]));
            }
            mg[i] = m; inside += m >= 0;
        }
    }
    for (int i = 1; i < ns; i++) {                                         // a fixed order: by the margin, the largest first, then by the
        double q[6], m = mg[i]; std::memcpy(q, Qout + i * 6, sizeof q); int j = i;   // first joint angle, the second, ... (margins closer than
        auto before = [&](int k) {                                         // 1e-12 and angles closer than 1e-9 count as equal), so that the
            if (std::fabs(m - mg[k]) > 1e-12) return m > mg[k];            // list does not depend on the triple
            for (int c = 0; c < 6; c++) if (std::fabs(q[c] - Qout[k * 6 + c]) > 1e-9) return q[c] < Qout[k * 6 + c];
            return false;
        };
        while (j > 0 && before(j - 1)) { std::memcpy(Qout + j * 6, Qout + (j - 1) * 6, sizeof q); mg[j] = mg[j - 1]; j--; }
        std::memcpy(Qout + j * 6, q, sizeof q); mg[j] = m;
    }
    if (info) { info[0] = (regular && !cont) ? 1 : 0; info[1] = wk.n; info[2] = n4; info[3] = nc; info[4] = wk.path; info[5] = kk; info[6] = inside; }
    return ns;
}

int solve(const Robot& rb, const double* T, double* Qout, int* info, int force16 = -2, int* tally = nullptr) {
    if (rb.unit == 1.0) return solve_meters(rb, T, Qout, info, force16, tally);
    double Tm[16]; std::memcpy(Tm, T, sizeof Tm);                          // an arm given in millimeters: the target too
    for (int r = 0; r < 3; r++) Tm[r * 4 + 3] *= rb.unit;
    return solve_meters(rb, Tm, Qout, info, force16, tally);
}
}  // namespace

API int ufcaik_robot_size() { return (int)sizeof(Robot); }

namespace {
// the links of the robot and everything that follows from them alone
void set_links(Robot& rb, const double* B, const double* Fs) {
    std::memcpy(rb.B, B, sizeof rb.B);
    rb.tol = 1e-12;                                                            // a candidate is a solution only when the polish has converged
    double size = 0;                                                           // sum of the lengths of the six link offsets
    for (int i = 0; i < 6; i++) { const double* t = Fs + 16 * i; size += std::sqrt(t[3] * t[3] + t[7] * t[7] + t[11] * t[11]); }
    rb.unit = size > 50 ? 1e-3 : 1.0;                                          // no arm is 50 m long: the lengths are in millimeters
    for (int r = 0; r < 3; r++) rb.B[r * 4 + 3] *= rb.unit;
    inv_rigid(rb.B, rb.Bi);
    for (int i = 0; i < 6; i++) {
        std::memcpy(rb.F[i], Fs + 16 * i, sizeof rb.F[i]);
        for (int r = 0; r < 3; r++) rb.F[i][r * 4 + 3] *= rb.unit;
        inv_rigid(rb.F[i], rb.Fi[i]);
    }
    Chain ch; double I4[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    for (int k = 0; k < 6; k++) {                                              // left sides that do not depend on the target
        make_chain(rb, k, I4, ch);
        if (constA(k)) left_A(rb, ch.G, rb.Lk[k][0]);
        if (constB(k)) left_B(rb, ch.Gi, rb.Lk[k][1]);
    }
}

// The first counts, from three random targets of the arm itself: the triple that a solve would try is tried on them until it has
// three counted tries (a triple that fails twice gives way to the next one on the way).  Afterwards the choice of a solve
// rests on at least three tries, and it does not depend on the targets of the caller.  Does nothing if that is the case already.
// The targets are solved completely, so a failure is counted as in any solve: only if the target is reported as regular.  On
// an arm whose targets are all degenerate nothing is counted, and the three targets are tried once.
void settle(const Robot& rb) {
    unsigned long long st = 0x9E3779B97F4A7C15ULL;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (double)(st >> 11) / 9007199254740992.0 * 2 - 1; };
    double Ts[3][16]; bool made = false; int skipped[6] = {0, 0, 0, 0, 0, 0};  // tries of a triple that were not counted
    for (int it = 0; it < 18; it++) {
        const int k = first_set(rb); if (k < 0) return;
        const int n = rb.np[k].load(std::memory_order_relaxed) + rb.nf[k].load(std::memory_order_relaxed); if (n >= 3) return;
        const int at = n + skipped[k]; if (at >= 3) return;                    // the three targets are used up for this triple
        if (!made) {
            for (int t = 0; t < 3; t++) {
                double M[16], tmp[16]; std::memcpy(M, rb.B, sizeof M);
                for (int j = 0; j < 6; j++) { double a = PI * rnd(); rz_left(std::cos(a), std::sin(a), rb.F[j], tmp); mul44(M, tmp, M); }
                std::memcpy(Ts[t], M, sizeof M);
            }
            made = true;
        }
        double Q[32 * 6]; solve_meters(rb, Ts[at], Q, nullptr, k);            // tries triple k and counts as any solve does
        if (rb.np[k].load(std::memory_order_relaxed) + rb.nf[k].load(std::memory_order_relaxed) == n) skipped[k]++;
    }
}
}  // namespace

API void ufcaik_init(const double* B, const double* Fs, void* robot) {
    Robot& rb = *new (robot) Robot;
    for (int a = 0; a < 3; a++) { rb.CG[a] = std::cos(2 * PI * a / 3); rb.SG[a] = std::sin(2 * PI * a / 3); rb.D3[a] = 1.0 / 3; rb.D3[3 + a] = 2 * rb.CG[a] / 3; rb.D3[6 + a] = 2 * rb.SG[a] / 3; }
    unsigned long long st = 88172645463325252ULL;                             // xorshift: generic fixed matrices
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (double)(st >> 11) / 9007199254740992.0 * 2 - 1; };
    for (double& x : rb.G) x = rnd();
    for (double& x : rb.G3) x = rnd();
    for (double& x : rb.G8) x = rnd();
    for (int k = 0; k < 6; k++) { rb.np[k].store(0, std::memory_order_relaxed); rb.nf[k].store(0, std::memory_order_relaxed); }   // nothing is known yet
    for (int c = 0; c < 6; c++) rb.lo[c] = rb.hi[c] = 0;                       // no joint limits
    rb.nlim = 0;
    rb.stale.store(0, std::memory_order_relaxed);
    set_links(rb, B, Fs);
}

// New links for a robot that was initialized: the counts of the six kept triples are kept.  For a family of arms that differ
// in the shape of a link only (one joint of a longer chain held at different angles), each of which is solved once.
API void ufcaik_relink(const double* B, const double* Fs, void* robot) { set_links(*(Robot*)robot, B, Fs); }

API void ufcaik_settle(const void* robot) { settle(*(const Robot*)robot); }

// Joint limits [rad], six lower and six upper ones; a joint with lo[c] >= hi[c] has none.  They change the form and the order of
// the returned solutions (see the head of this file), never their number.  ufcaik_relink keeps them.
API void ufcaik_set_limits(void* robot, const double* lo, const double* hi) {
    Robot& rb = *(Robot*)robot; rb.nlim = 0;
    for (int c = 0; c < 6; c++) { rb.lo[c] = lo[c]; rb.hi[c] = hi[c]; rb.nlim += lo[c] < hi[c]; }
}
// The margin of each of n joint vectors Q (n x 6, as ufcaik_solve returns them): the distance of an angle from its nearer limit,
// as a share of the range, for the joint where this is smallest.  Positive inside the limits, negative outside; infinite if the
// robot has no joint limits.
API void ufcaik_margins(const void* robot, const double* Q, int n, double* margin) {
    const Robot& rb = *(const Robot*)robot;
    for (int i = 0; i < n; i++) {
        double m = INFINITY;
        for (int c = 0; c < 6; c++) if (rb.lo[c] < rb.hi[c]) m = std::min(m, std::min(Q[i * 6 + c] - rb.lo[c], rb.hi[c] - Q[i * 6 + c]) / (rb.hi[c] - rb.lo[c]));
        margin[i] = m;
    }
}

API int ufcaik_solve(const void* robot, const double* T, double* Q, int* info) { return solve(*(const Robot*)robot, T, Q, info); }

API double ufcaik_bench(const void* robot, const double* Ts, int n, int reps, long long* nsol) {
    const Robot& rb = *(const Robot*)robot; double Q[32 * 6]; long long tot = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) for (int i = 0; i < n; i++) tot += solve(rb, Ts + 16 * i, Q, nullptr);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (nsol) *nsol = tot;
    return dt;
}

// n targets on nthreads threads: Q[i*32*6 ...] and cnt[i] per target; returns the seconds spent
API double ufcaik_solve_batch(const void* robot, const double* Ts, int n, double* Q, int* cnt, int nthreads) {
    const Robot& rb = *(const Robot*)robot; auto t0 = std::chrono::steady_clock::now();
    // The first targets are solved one after the other and are learned from.  The triple that the counts then name is tried for
    // all the others; the threads only count, and their counts are added to those of the robot when all have finished.  The
    // result therefore does not depend on the number of threads or on their timing.
    const int n0 = std::min(n, 64); for (int i = 0; i < n0; i++) cnt[i] = solve(rb, Ts + 16 * i, Q + (size_t)i * 32 * 6, nullptr);
    const int k = first_set(rb), m = n - n0, nt = std::max(1, nthreads); std::vector<int> tally((size_t)nt * 12, 0);
    auto work = [&](int t, int a, int b) { for (int i = a; i < b; i++) cnt[i] = solve(rb, Ts + 16 * i, Q + (size_t)i * 32 * 6, nullptr, k, &tally[(size_t)t * 12]); };
    if (nt == 1) work(0, n0, n);
    else {
        std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) th.emplace_back(work, t, n0 + (int)((long long)m * t / nt), n0 + (int)((long long)m * (t + 1) / nt));
        for (auto& x : th) x.join();
    }
    for (int j = 0; j < 6; j++) {
        int a = rb.np[j].load(), b = rb.nf[j].load(); for (int t = 0; t < nt; t++) { a += tally[(size_t)t * 12 + j]; b += tally[(size_t)t * 12 + 6 + j]; }
        while (a + b >= 64) { a /= 2; b /= 2; }
        rb.np[j].store(a); rb.nf[j].store(b);
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

API void ufcaik_set_stage(int s) { g_stage = s; }
API void ufcaik_set_fast(int f) { g_fast = f; }
API void ufcaik_set_path(int p) { g_path = p; }
API void ufcaik_set_kept(int k) { g_kept = k; }
// the kept triples that qualify at present, in the order in which they would be tried (the first one is tried by the next
// solve); if none qualifies, the one that is tried all the same, if any.  counts: passes [k] and failures [6 + k] of each triple.
API int ufcaik_triples(const void* robot, int* ks) {
    const Robot& rb = *(const Robot*)robot; int n = 0;
    for (int i = 0; i < 6; i++) if (qualifies(rb, KORDER[i])) ks[n++] = KORDER[i];
    if (n == 0) { const int k = first_set(rb); if (k >= 0) ks[n++] = k; }
    return n;
}
API void ufcaik_counts(const void* robot, int* c) { const Robot& rb = *(const Robot*)robot; for (int k = 0; k < 6; k++) { c[k] = rb.np[k].load(); c[6 + k] = rb.nf[k].load(); } }

API int ufcaik_eigvals(const double* A, int n, double* wr, double* wi) {         // for testing the eigenvalue routine
    double a[576]; std::memcpy(a, A, sizeof(double) * n * n); balanc(a, n); elmhes(a, n); return hqr(a, n, wr, wi) ? 1 : 0;
}
