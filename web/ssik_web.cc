// ssik's generated IK headers, exposed to JavaScript as a C ABI.
//
//   int ssik_dof(int arm)
//   void ssik_limits(int arm, double* lo, double* hi)
//   int ssik_solve(int arm, const double* T, int respect_limits, const double* seed,
//                  int max_solutions, double* out_q, int cap)
//
// arm: 0 = z1_ik, 1 = franka_panda_ik. T is the 4x4 target in the arm base
// frame, row-major. seed may be null (no seed ranking). max_solutions < 0 means
// no cap. Returns the number of solutions written to out_q (row-major, dof
// each), at most cap. Windings are not enumerated: one coordinate per branch.
#include <algorithm>
#include <optional>

#include "franka_panda_ik.hpp"
#include "ssik_cpp/chart.hpp"
#include "z1_ik.hpp"

namespace {

template <class Arm, int N>
int solve_with(const double* T, int respect_limits, const double* seed, int max_solutions,
               double* out_q, int cap) {
  ssik::Pose pose;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) pose(r, c) = T[4 * r + c];
  ssik::ArtifactParams<N> p;
  p.respect_limits = respect_limits != 0;
  p.enumerate_windings = false;
  p.max_solutions = max_solutions;
  if (seed != nullptr) {
    p.has_seed = true;
    std::copy(seed, seed + N, p.q_seed.begin());
  }
  const auto sols = Arm::solve(pose, p);
  const int n = std::min<int>(static_cast<int>(sols.size()), cap);
  for (int i = 0; i < n; ++i) std::copy(sols[i].q.begin(), sols[i].q.end(), out_q + N * i);
  return n;
}

struct Z1 {
  static auto solve(const ssik::Pose& T, const ssik::ArtifactParams<6>& p) {
    return ssik::z1_ik::solve(T, p);
  }
  static auto limits() { return ssik::z1_ik::limits(); }
};
struct Panda {
  static auto solve(const ssik::Pose& T, const ssik::ArtifactParams<7>& p) {
    return ssik::franka_panda_ik::solve(T, p);
  }
  static auto limits() { return ssik::franka_panda_ik::limits(); }
};

template <class Arm>
void copy_limits(double* lo, double* hi) {
  const auto l = Arm::limits();
  std::copy(l.lo.begin(), l.lo.end(), lo);
  std::copy(l.hi.begin(), l.hi.end(), hi);
}

}  // namespace

extern "C" {

int ssik_dof(int arm) { return arm == 0 ? 6 : 7; }

void ssik_limits(int arm, double* lo, double* hi) {
  if (arm == 0)
    copy_limits<Z1>(lo, hi);
  else
    copy_limits<Panda>(lo, hi);
}

int ssik_solve(int arm, const double* T, int respect_limits, const double* seed,
               int max_solutions, double* out_q, int cap) {
  if (arm == 0) return solve_with<Z1, 6>(T, respect_limits, seed, max_solutions, out_q, cap);
  return solve_with<Panda, 7>(T, respect_limits, seed, max_solutions, out_q, cap);
}

// --- Panda self-motion charts (ssik_cpp/chart.hpp, t = joint 7's angle) ---
// One chart set at a time: ssik_panda_charts(T) rebuilds it for a new pose.
static std::optional<ssik::chart::SphericalShoulderCharts> g_charts;

int ssik_panda_charts(const double* T) {
  ssik::Pose pose;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) pose(r, c) = T[4 * r + c];
  g_charts = ssik::chart::SphericalShoulderCharts::build(
      ssik::franka_panda_ik::consts(), ssik::franka_panda_ik::sh_consts().coef, pose);
  return g_charts->n_charts();
}

// The chart q lies on (-1 if none within 1e-6), and its parameter in *t.
int ssik_panda_locate(const double* q, double* t) {
  std::array<double, 7> qv;
  std::copy(q, q + 7, qv.begin());
  double dist = 0.0;
  return g_charts->locate(qv, 1e-6, *t, dist);
}

// The chart's domain, where its branch exists, as (lo, hi) pairs in out;
// returns how many. Its in-limit arcs (below) lie inside it.
int ssik_panda_domain(int chart, double* out, int cap) {
  const auto& d = g_charts->domain(chart);
  const int n = std::min<int>(static_cast<int>(d.size()), cap);
  for (int i = 0; i < n; ++i) {
    out[2 * i] = d[i].lo;
    out[2 * i + 1] = d[i].hi;
  }
  return n;
}

// The chart's in-limit arcs as (lo, hi) pairs in out; returns how many.
int ssik_panda_in_limits(int chart, double* out, int cap) {
  const auto l = ssik::franka_panda_ik::limits();
  std::array<std::array<double, 2>, 7> lim;
  for (int i = 0; i < 7; ++i) lim[i] = {l.lo[i], l.hi[i]};
  const auto arcs = g_charts->in_limits(chart, lim);
  const int n = std::min<int>(static_cast<int>(arcs.size()), cap);
  for (int i = 0; i < n; ++i) {
    out[2 * i] = arcs[i].lo;
    out[2 * i + 1] = arcs[i].hi;
  }
  return n;
}

// q(t) on a chart into out; 0 where the chart has no posture at t.
int ssik_panda_q(int chart, double t, double* out) {
  std::array<double, 7> qv;
  if (!g_charts->q(chart, t, qv)) return 0;
  std::copy(qv.begin(), qv.end(), out);
  return 1;
}

}  // extern "C"
