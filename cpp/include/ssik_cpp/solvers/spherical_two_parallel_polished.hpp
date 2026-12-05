// Approximately-spherical-wrist 6R fast path (#729), the native port of
// ssik.solvers.ikgeo.spherical_two_parallel_polished.fast_solve.
//
// A URDF that rounds pi/2 to 1.5708 leaves the wrist axes missing a common point
// by ~5e-7 m, so the exact spherical_two_parallel predicates reject the arm. The
// fast path runs spherical_two_parallel on the idealized chain (wrist origins
// moved to the axes' least-squares common point, baked by
// ssik._native as `ideal_*`), then Newton-polishes each candidate against the
// true chain. It declines the pose (nullopt) when the closed form returns less
// than the full set of 8, a candidate's wrist is within `guard` of singular, a
// polish stalls, or two polished candidates merge; the artifact then solves the pose with
// general_6r (general_6r.hpp).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ssik_cpp/fk.hpp"
#include "ssik_cpp/ik_types.hpp"
#include "ssik_cpp/newton.hpp"
#include "ssik_cpp/solvers/spherical_two_parallel.hpp"
#include "ssik_cpp/subproblems.hpp"

namespace ssik {

namespace polished_6r_detail {

// Inner closed-form FK gate on the idealized chain: loose on purpose, the
// candidates are seeds and acceptance is the polish on the true chain.
inline constexpr double kSeedFkAtol = 1e-2;
inline constexpr double kPolishFkAtol = 1e-12;
inline constexpr int kPolishMaxIters = 15;
inline constexpr double kMergeAtol = 1e-6;

// |sin| of the angle between joints 4 and 6's axes at q: zero exactly at the
// spherical wrist's singularity. Normalized POE axes are base-frame, so joint
// i's world axis is the upstream rotations applied to it.
inline double wrist_sine(const JointConsts<6>& c, const std::array<double, 6>& q) {
  Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
  std::array<Eigen::Vector3d, 6> world;
  for (int i = 0; i < 6; ++i) {
    world[i] = rot * c.axis[i];
    if (i < 5) rot = rot * Eigen::AngleAxisd(q[i], c.axis[i].normalized()).toRotationMatrix();
  }
  return world[3].cross(world[5]).norm();
}

inline bool same_root(const std::array<double, 6>& a, const std::array<double, 6>& b,
                      int n = 6) {
  double worst = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = std::remainder(a[i] - b[i], 2.0 * M_PI);
    worst = std::max(worst, std::abs(d));
  }
  return worst < kMergeAtol;
}

// Whether the seeds are the full generic set: 4 arm branches (q1, q2, q3), each
// with both wrist flips. A closed form near a singularity can drop branches
// outright (this core loses a q5 ~ pi wrist, or a whole shoulder where elbow and
// wrist are both singular, on the Doosan M1013), which neither the guard nor the
// polish can see; only the full set is certain to have lost nothing. Mirrors
// ssik.solvers.ikgeo.spherical_two_parallel_polished.complete_branches.
inline bool complete_branches(const std::vector<Solution<6>>& seeds) {
  if (seeds.size() != 8) return false;
  std::vector<std::pair<std::array<double, 6>, int>> branches;
  for (const auto& s : seeds) {
    bool found = false;
    for (auto& [arm, n] : branches)
      if (same_root(s.q, arm, 3)) {
        ++n;
        found = true;
        break;
      }
    if (!found) branches.emplace_back(s.q, 1);
  }
  if (branches.size() != 4) return false;
  for (const auto& b : branches)
    if (b.second != 2) return false;
  return true;
}

}  // namespace polished_6r_detail

// The polished closed-form set on the true chain `c`, or nullopt when the pose
// must fall back to general_6r.
inline std::optional<std::vector<Solution<6>>> spherical_two_parallel_polished_fast_solve(
    const JointConsts<6>& c, const JointConsts<6>& ideal, double guard, const Pose& T) {
  namespace d = polished_6r_detail;
  Tolerances tol;
  tol.numerical = d::kSeedFkAtol;
  const auto seeds = spherical_two_parallel_solve(ideal, T, tol, /*allow_refinement=*/false);
  for (const auto& s : seeds)
    if (d::wrist_sine(ideal, s.q) < guard) return std::nullopt;
  if (!d::complete_branches(seeds)) return std::nullopt;
  std::vector<Solution<6>> out;
  out.reserve(seeds.size());
  for (const auto& s : seeds) {
    const auto r = lm_refine<6>(c, s.q, T, d::kPolishFkAtol, d::kPolishMaxIters);
    if (!r) return std::nullopt;
    for (const auto& o : out)
      if (d::same_root(r->first, o.q)) return std::nullopt;
    Solution<6> sol;
    sol.q = r->first;
    sol.fk_residual = r->second;
    sol.refinement = Refinement::Lm;
    out.push_back(sol);
  }
  return out;
}

}  // namespace ssik
