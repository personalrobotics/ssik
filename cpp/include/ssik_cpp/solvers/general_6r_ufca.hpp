// UFCA fast path for ikgeo.general_6r arms (#738), the native twin of
// ssik.solvers.ikgeo.general_6r_ufca.
//
// UFCA (third_party/ufca_ik.hpp) returns every isolated IK solution of a 6R arm
// and reports a target with a continuum of solutions, or a singular Jacobian at
// a solution, as degenerate. general_6r_artifact_solve takes its solutions for a
// regular target (the FastFn hook) and runs the Raghavan-Roth core otherwise,
// so the continuum slide and the rescue see what they saw before.
//
// The arm is handed over in UFCA's form T = B Rz(q1) F1 ... Rz(q6) F6: a POE
// joint rotates about its axis through the origin of its frame, which the fixed
// rotation axis_frame(axis) (z to the axis) turns into a z rotation. The triple
// UFCA tries first is fixed when the arm is made, so a solve reads the robot and
// never writes it: one UfcaArm may serve any number of threads.
#pragma once

#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <vector>

#include <Eigen/Dense>

#include "ssik_cpp/fk.hpp"
#include "ssik_cpp/ik_types.hpp"
#include "ssik_cpp/newton.hpp"
#include "ssik_cpp/third_party/ufca_ik.hpp"

namespace ssik {

struct UfcaArm {
  std::shared_ptr<const ufca::Robot> robot;  // null: not a 6R revolute chain, never fast
  int triple = -1;                           // the kept triple every solve tries first
};

namespace ufca_detail {

// A rotation whose z axis is `axis`; mirrors general_6r_ufca.axis_frame.
inline Eigen::Matrix4d axis_frame(const Eigen::Vector3d& axis) {
  const Eigen::Vector3d u = axis.normalized();
  const Eigen::Vector3d h =
      std::abs(u.x()) < 0.9 ? Eigen::Vector3d(1.0, 0.0, 0.0) : Eigen::Vector3d(0.0, 1.0, 0.0);
  const Eigen::Vector3d x = h.cross(u).normalized();
  const Eigen::Vector3d y = u.cross(x);
  Eigen::Matrix4d a = Eigen::Matrix4d::Identity();
  a.block<3, 1>(0, 0) = x;
  a.block<3, 1>(0, 1) = y;
  a.block<3, 1>(0, 2) = u;
  return a;
}

inline void row_major(const Eigen::Matrix4d& m, double* out) {
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) out[r * 4 + c] = m(r, c);
}

}  // namespace ufca_detail

// The arm in UFCA's form, with its triple fixed.
inline UfcaArm make_ufca_arm(const JointConsts<6>& c) {
  namespace d = ufca_detail;
  UfcaArm arm;
  for (int i = 0; i < 6; ++i)
    if (c.type[i] != JointType::Revolute) return arm;
  std::array<Eigen::Matrix4d, 6> a;
  for (int i = 0; i < 6; ++i) a[i] = d::axis_frame(c.axis[i]);
  double b[16];
  double fs[6 * 16];
  d::row_major(c.t_left[0] * a[0], b);
  for (int i = 0; i < 6; ++i) {
    Eigen::Matrix4d f = a[i].transpose() * c.t_right[i];
    if (i < 5) f = f * c.t_left[i + 1] * a[i + 1];
    d::row_major(f, fs + 16 * i);
  }
  auto robot = std::make_shared<ufca::Robot>();
  ufca::init(*robot, b, fs);
  arm.triple = ufca::choose_triple(*robot);
  arm.robot = std::move(robot);
  return arm;
}

// UFCA's answer is taken only if every returned solution's spatial Jacobian has
// its smallest singular value at least this (#738); mirrors
// general_6r_ufca.SIGMA_MIN, whose comment gives the measurement behind it.
inline constexpr double kUfcaSigmaMin = 1e-3;

// Every isolated solution of a regular target, or nullopt to solve it with the
// Raghavan-Roth core: a degenerate target, no solution, a solution within
// kUfcaSigmaMin of singular (where UFCA can miss roots), or a solution
// missing fk_atol on `c`.
inline std::optional<std::vector<Solution<6>>> ufca_fast_solve(const UfcaArm& arm,
                                                               const JointConsts<6>& c,
                                                               const Pose& T, double fk_atol) {
  if (!arm.robot) return std::nullopt;
  double t[16];
  ufca_detail::row_major(T, t);
  double q[32 * 6];
  int info[7] = {0, 0, 0, 0, 0, 0, 0};
  const int n = ufca::solve_frozen(*arm.robot, arm.triple, t, q, info);
  if (info[0] == 0 || n == 0) return std::nullopt;
  std::vector<Solution<6>> out;
  out.reserve(n);
  for (int i = 0; i < n; ++i) {
    Solution<6> s;
    for (int j = 0; j < 6; ++j) s.q[j] = q[i * 6 + j];
    // sigma_min^2 as the smallest eigenvalue of J^T J: cheaper than an SVD, and
    // squaring loses nothing at a threshold this far above round-off.
    const Eigen::Matrix<double, 6, 6> jac = spatial_jacobian<6>(c, s.q);
    const Eigen::Matrix<double, 6, 6> jtj = jac.transpose() * jac;
    const double lam = Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>>(
                           jtj, Eigen::EigenvaluesOnly)
                           .eigenvalues()(0);
    if (!(lam >= kUfcaSigmaMin * kUfcaSigmaMin)) return std::nullopt;
    s.fk_residual = (fk<6>(c, s.q) - T).norm();
    if (!(s.fk_residual <= fk_atol)) return std::nullopt;
    out.push_back(s);
  }
  return out;
}

}  // namespace ssik
