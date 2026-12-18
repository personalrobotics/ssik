// Generalized eigenvalues of a real pencil (A, B) by a deterministic QZ (#740).
//
// Eigen's GeneralizedEigenSolver runs Eigen's RealQZ, which draws its
// "extremely exceptional shift" from the global std::rand(): at a degenerate
// pencil the same input gives different eigenvalues on each call, and
// concurrent solves race on rand()'s state. qz_eigenvalues runs ssik's copy of
// RealQZ (third_party/eigen_real_qz.hpp, which reseeds its own shift generator
// on each compute) and reads the eigenvalues from the generalized Schur form
// exactly as GeneralizedEigenSolver::compute does without eigenvectors: a 1x1
// block gives (S(i,i), T(i,i)); a 2x2 block a conjugate pair with
// beta = T(i,i) * T(i+1,i+1).
#pragma once

#include <cmath>
#include <complex>
#include <vector>

#include <Eigen/Dense>

#include "ssik_cpp/third_party/eigen_real_qz.hpp"

namespace ssik {

struct QzEigenvalues {
  bool ok = false;  // false: QZ did not converge, and there are no values
  std::vector<std::complex<double>> alphas;
  std::vector<double> betas;  // eigenvalue i is alphas[i] / betas[i]
};

template <class Mat>
QzEigenvalues qz_eigenvalues(const Mat& a, const Mat& b, int max_iterations) {
  QzEigenvalues out;
  eigen_qz::RealQZ<Mat> qz(a.rows());
  qz.setMaxIterations(max_iterations);
  qz.compute(a, b, /*computeQZ=*/false);
  if (qz.info() != Eigen::Success) return out;
  const Mat& s = qz.matrixS();
  const Mat& t = qz.matrixT();
  const auto n = static_cast<int>(a.rows());
  out.alphas.resize(n);
  out.betas.resize(n);
  for (int i = 0; i < n;) {
    if (i == n - 1 || s(i + 1, i) == 0.0) {
      out.alphas[i] = s(i, i);
      out.betas[i] = t(i, i);
      ++i;
      continue;
    }
    const double ta = t(i, i), tb = t(i + 1, i + 1);
    const double beta = ta * tb;
    const double s00 = s(i, i) * tb, s01 = s(i, i + 1) * ta;
    const double s10 = s(i + 1, i) * tb, s11 = s(i + 1, i + 1) * ta;
    const double p = 0.5 * (s00 - s11);
    const double z = std::sqrt(std::abs(p * p + s10 * s01));
    const std::complex<double> alpha(s11 + p, beta > 0 ? z : -z);
    out.alphas[i] = std::conj(alpha);
    out.alphas[i + 1] = alpha;
    out.betas[i] = out.betas[i + 1] = beta;
    i += 2;
  }
  out.ok = true;
  return out;
}

}  // namespace ssik
