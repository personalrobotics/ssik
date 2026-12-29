// One arm's generated ssik solver, exposed to JavaScript as a C ABI.
// scripts/build_web.py compiles this once per page arm, into
// arms/<key>/ssik.{js,wasm}, choosing the arm with:
//
//   SSIK_ARM_HEADER  the generated header, e.g. "yam_ik.hpp"
//   SSIK_ARM_NS      its namespace under ssik, e.g. yam_ik
//   SSIK_ARM_DOF     its joint count
//   SSIK_ARM_CHARTS  its self-motion charts (ssik_cpp/chart.hpp): 0 none,
//                    1 SphericalShoulderCharts (Panda), 2 SrsCharts (iiwa)
//
//   int ssik_dof()
//   void ssik_limits(double* lo, double* hi)
//   int ssik_solve(const double* T, int respect_limits, const double* seed,
//                  int max_solutions, double* out_q, int cap)
//
// T is the 4x4 target in the arm base frame, row-major. seed may be null (no
// seed ranking). max_solutions < 0 means no cap. Returns the number of
// solutions written to out_q (row-major, dof each), at most cap. Windings are
// not enumerated: one coordinate per branch.
//
//   int ssik_charts(const double* T)   -> how many charts, or -1 if the arm has none
//   int ssik_charts_locate(const double* q, double* t)
//   int ssik_charts_domain(int chart, double* out, int cap)
//   int ssik_charts_in_limits(int chart, double* out, int cap)
//   int ssik_charts_q(int chart, double t, double* out)
//
// One chart set at a time: ssik_charts(T) rebuilds it for a new pose, and the
// other calls act on it.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <vector>

#include SSIK_ARM_HEADER
#include "ssik_cpp/chart.hpp"

namespace {

namespace arm = ssik::SSIK_ARM_NS;
constexpr int N = SSIK_ARM_DOF;

ssik::Pose pose_of(const double* T) {
  ssik::Pose pose;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) pose(r, c) = T[4 * r + c];
  return pose;
}

#if SSIK_ARM_CHARTS
static_assert(N == 7, "self-motion charts are for 7R arms");
#if SSIK_ARM_CHARTS == 1
std::optional<ssik::chart::SphericalShoulderCharts> g_charts;
#else
std::unique_ptr<ssik::chart::SrsCharts> g_charts;  // pinned: its branches point into it
#endif

std::array<std::array<double, 2>, 7> limit_pairs() {
  const auto l = arm::limits();
  std::array<std::array<double, 2>, 7> lim;
  for (int i = 0; i < 7; ++i) lim[i] = {l.lo[i], l.hi[i]};
  return lim;
}

int write_intervals(const std::vector<ssik::chart::Interval>& v, double* out, int cap) {
  const int n = std::min<int>(static_cast<int>(v.size()), cap);
  for (int i = 0; i < n; ++i) {
    out[2 * i] = v[i].lo;
    out[2 * i + 1] = v[i].hi;
  }
  return n;
}
#endif

}  // namespace

extern "C" {

int ssik_dof() { return N; }

void ssik_limits(double* lo, double* hi) {
  const auto l = arm::limits();
  std::copy(l.lo.begin(), l.lo.end(), lo);
  std::copy(l.hi.begin(), l.hi.end(), hi);
}

int ssik_solve(const double* T, int respect_limits, const double* seed, int max_solutions,
               double* out_q, int cap) {
  ssik::ArtifactParams<N> p;
  p.respect_limits = respect_limits != 0;
  p.enumerate_windings = false;
  p.max_solutions = max_solutions;
  if (seed != nullptr) {
    p.has_seed = true;
    std::copy(seed, seed + N, p.q_seed.begin());
  }
  const auto sols = arm::solve(pose_of(T), p);
  const int n = std::min<int>(static_cast<int>(sols.size()), cap);
  for (int i = 0; i < n; ++i) std::copy(sols[i].q.begin(), sols[i].q.end(), out_q + N * i);
  return n;
}

#if SSIK_ARM_CHARTS

int ssik_charts(const double* T) {
#if SSIK_ARM_CHARTS == 1
  g_charts = ssik::chart::SphericalShoulderCharts::build(arm::consts(), arm::sh_consts().coef,
                                                         pose_of(T));
  return g_charts->n_charts();
#else
  g_charts = std::make_unique<ssik::chart::SrsCharts>();
  g_charts->init(arm::consts(), arm::srs_consts(), pose_of(T));
  return g_charts->size();
#endif
}

// The chart q lies on (-1 if none within 1e-6), and its parameter in *t.
int ssik_charts_locate(const double* q, double* t) {
  std::array<double, 7> qv;
  std::copy(q, q + 7, qv.begin());
  double dist = 0.0;
  return g_charts->locate(qv, 1e-6, *t, dist);
}

// The chart's domain, where its branch exists, as (lo, hi) pairs in out;
// returns how many. Its in-limit arcs (below) lie inside it. An SRS branch
// exists on the whole swivel circle.
int ssik_charts_domain(int chart, double* out, int cap) {
#if SSIK_ARM_CHARTS == 1
  return write_intervals(g_charts->domain(chart), out, cap);
#else
  (void)chart;
  return write_intervals({{-M_PI, M_PI}}, out, cap);
#endif
}

// The chart's in-limit arcs as (lo, hi) pairs in out; returns how many.
int ssik_charts_in_limits(int chart, double* out, int cap) {
  return write_intervals(g_charts->in_limits(chart, limit_pairs()), out, cap);
}

// q(t) on a chart into out; 0 where the chart has no posture at t.
int ssik_charts_q(int chart, double t, double* out) {
  std::array<double, 7> qv;
#if SSIK_ARM_CHARTS == 1
  if (!g_charts->q(chart, t, qv)) return 0;
#else
  qv = g_charts->q(chart, t);
  for (double v : qv)
    if (!std::isfinite(v)) return 0;
#endif
  std::copy(qv.begin(), qv.end(), out);
  return 1;
}

#else

// No charts for this arm: ssik_charts says so, and the others are never called.
int ssik_charts(const double*) { return -1; }
int ssik_charts_locate(const double*, double*) { return -1; }
int ssik_charts_domain(int, double*, int) { return 0; }
int ssik_charts_in_limits(int, double*, int) { return 0; }
int ssik_charts_q(int, double, double*) { return 0; }

#endif

}  // extern "C"
