#include "frictional_contact.h"

#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>

namespace
{
  double
  dot(const std::vector<double>       &area,
      const std::vector<Tensor<1, 3>> &a,
      const std::vector<Tensor<1, 3>> &b)
  {
    double sum = 0;
    for (unsigned int i = 0; i < a.size(); ++i)
      sum += area[i] * (a[i] * b[i]);
    return sum;
  }


  Tensor<1, 3>
  along(const Tensor<1, 3> &v, const Tensor<1, 3> &normal)
  {
    return v - (v * normal) * normal;
  }
} // namespace


FrictionalContact::FrictionalContact(const TwoBodyContact &contact,
                                     const double          friction)
  : contact(contact)
  , friction(friction)
{
  AssertThrow(friction >= 0, ExcMessage("A coefficient of friction."));
  AssertThrow(contact.reconstruction() == nullptr,
              ExcMessage("Friction needs pressures constant on the cells."));
  const unsigned int N = contact.candidates().size();
  tractions.resize(N);
  displacements.resize(N);
  touched.assign(N, false);
  matrix = contact.is_iterative() ? contact.half_space_matrix() :
                                    contact.relative_compliance();
  for (unsigned int i = 0; i < N; ++i)
    scale.push_back(contact.is_iterative() ? 1. / matrix(i, i) :
                                             1. / matrix(3 * i, 3 * i));
}


std::vector<Tensor<1, 3>>
FrictionalContact::product(const std::vector<Tensor<1, 3>> &t) const
{
  const unsigned int        N = t.size();
  std::vector<Tensor<1, 3>> w(N);
  if (contact.is_iterative())
    {
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int j = 0; j < N; ++j)
          w[i] += matrix(i, j) * t[j];
      for (unsigned int k = 0; k < directions.size(); ++k)
        {
          const double factor = dot(contact.areas(), directions[k], t);
          for (unsigned int i = 0; i < N; ++i)
            w[i] += factor * corrections[k][i];
        }
    }
  else
    for (unsigned int i = 0; i < N; ++i)
      for (unsigned int j = 0; j < N; ++j)
        for (unsigned int a = 0; a < 3; ++a)
          for (unsigned int b = 0; b < 3; ++b)
            w[i][a] += matrix(3 * i + a, 3 * j + b) * t[j][b];
  return w;
}


unsigned int
FrictionalContact::newton(const Tensor<1, 3>        &approach,
                          std::vector<Tensor<1, 3>> &t)
{
  const auto        &n    = contact.normals();
  const auto        &h    = contact.gaps();
  const auto        &area = contact.areas();
  const unsigned int N    = n.size();
  std::vector<int>   last(N, -1);
  std::vector<Tensor<1, 3>> last_direction(N);
  for (unsigned int iteration = 1; iteration <= 100; ++iteration)
    {
      const auto                w = product(t);
      std::vector<int>          state(N, 0);
      std::vector<Tensor<1, 3>> direction(N);
      std::vector<double>       steep(N, 0.);
      std::vector<unsigned int> active;
      bool                      same = true;
      double                    turn = 0;
      for (unsigned int i = 0; i < N; ++i)
        {
          const Tensor<1, 3> now = approach + w[i];
          const double       p =
            t[i] * n[i] - scale[i] * (h[i] + now * n[i]);
          if (p > 0)
            {
              // The slip from the last step, or from the touch.
              const Tensor<1, 3> star =
                along(t[i], n[i]) -
                (touched[i] ? scale[i] : 0.) *
                  along(now - displacements[i], n[i]);
              const double size = star.norm();
              // Start from sticking; a cell about to slip back sticks first,
              // or all of them would turn to and fro.
              const bool turns = star * last_direction[i] < 0;
              state[i] =
                last[i] < 1 || turns || size <= friction * p ? 1 : 2;
              if (state[i] == 2)
                {
                  direction[i] = star / size;
                  steep[i]     = friction * p / size;
                }
              active.push_back(i);
            }
          same = same && state[i] == last[i];
          if (state[i] == 2)
            turn = std::max(turn, (direction[i] - last_direction[i]).norm());
        }
      if (same && turn < 1e-8)
        return iteration;
      last           = state;
      last_direction = direction;

      // The rows of cell i of the active ones: the gap, and the two
      // components of the friction along e1 and e2.
      const unsigned int        M = active.size();
      std::vector<Tensor<1, 3>> next(N);
      if (M == 0)
        {
          t = next;
          continue;
        }
      std::vector<std::array<Tensor<1, 3>, 3>> axes(M);
      for (unsigned int k = 0; k < M; ++k)
        {
          const Tensor<1, 3> &normal = n[active[k]];
          Tensor<1, 3>        axis;
          axis[std::abs(normal[0]) < 0.6 ? 0 : 1] = 1;
          axes[k][0]                              = normal;
          axes[k][1] = cross_product_3d(normal, axis);
          axes[k][1] /= axes[k][1].norm();
          axes[k][2] = cross_product_3d(normal, axes[k][1]);
        }
      LAPACKFullMatrix<double> jacobian(3 * M);
      Vector<double>           rhs(3 * M);
      for (unsigned int k = 0; k < M; ++k)
        {
          const unsigned int i      = active[k];
          const double       weight = scale[i];
          // The rows of D of cell i, in the axes of both cells.
          std::vector<std::array<std::array<double, 3>, 3>> row(M);
          std::vector<Tensor<1, 3>>                         corrected;
          for (unsigned int j = 0; j < directions.size(); ++j)
            corrected.push_back(corrections[j][i]);
          for (unsigned int l = 0; l < M; ++l)
            for (unsigned int b = 0; b < 3; ++b)
              {
                Tensor<1, 3> u;
                if (contact.is_iterative())
                  {
                    u = matrix(i, active[l]) * axes[l][b];
                    for (unsigned int j = 0; j < directions.size(); ++j)
                      u += area[active[l]] *
                           (directions[j][active[l]] * axes[l][b]) *
                           corrected[j];
                  }
                else
                  for (unsigned int c = 0; c < 3; ++c)
                    for (unsigned int d = 0; d < 3; ++d)
                      u[c] += matrix(3 * i + c, 3 * active[l] + d) *
                              axes[l][b][d];
                for (unsigned int a = 0; a < 3; ++a)
                  row[l][a][b] = u * axes[k][a];
              }
          // g = 0.
          for (unsigned int l = 0; l < M; ++l)
            for (unsigned int b = 0; b < 3; ++b)
              jacobian(3 * k, 3 * l + b) = weight * row[l][0][b];
          rhs(3 * k) = -weight * (h[i] + approach * n[i]);
          const Tensor<1, 3> start =
            touched[i] ? approach - displacements[i] : Tensor<1, 3>();
          const double slides = touched[i] ? 1. : 0.;
          if (state[i] == 1 && touched[i])
            for (unsigned int a = 1; a < 3; ++a)
              {
                for (unsigned int l = 0; l < M; ++l)
                  for (unsigned int b = 0; b < 3; ++b)
                    jacobian(3 * k + a, 3 * l + b) = weight * row[l][a][b];
                rhs(3 * k + a) = -weight * (start * axes[k][a]);
              }
          else
            {
              // t = mu p d + steep (1 - d d) (t - r ds), or t = 0 at the
              // first touch.
              const double slope = touched[i] ? steep[i] : 0.;
              for (unsigned int a = 1; a < 3; ++a)
                {
                  const double da = direction[i] * axes[k][a];
                  jacobian(3 * k + a, 3 * k + a) += 1;
                  if (touched[i])
                    jacobian(3 * k + a, 3 * k) -= friction * da;
                  for (unsigned int c = 1; c < 3; ++c)
                    {
                      const double across =
                        slope * ((a == c ? 1. : 0.) -
                                 da * (direction[i] * axes[k][c]));
                      jacobian(3 * k + a, 3 * k + c) -= across;
                      for (unsigned int l = 0; l < M; ++l)
                        for (unsigned int b = 0; b < 3; ++b)
                          jacobian(3 * k + a, 3 * l + b) +=
                            across * weight * slides * row[l][c][b];
                      rhs(3 * k + a) -= across * weight * (start * axes[k][c]);
                    }
                }
            }
        }
      jacobian.compute_lu_factorization();
      jacobian.solve(rhs);
      for (unsigned int k = 0; k < M; ++k)
        for (unsigned int a = 0; a < 3; ++a)
          next[active[k]] += rhs(3 * k + a) * axes[k][a];
      t = next;
    }
  AssertThrow(false,
              ExcMessage("Newton's method of the friction did not settle: "
                         "smaller load steps."));
  return 0;
}


FrictionalContact::Solution
FrictionalContact::advance(const Tensor<1, 3> &approach)
{
  const auto        &area = contact.areas();
  const auto        &n    = contact.normals();
  const unsigned int N    = n.size();
  Solution           solution;
  auto               t = tractions;
  while (true)
    {
      solution.iterations += newton(approach, t);
      if (!contact.is_iterative())
        break;
      // The part of the tractions where D_k is not D.
      auto         q    = t;
      const double norm = std::sqrt(dot(area, q, q));
      for (unsigned int pass = 0; pass < 2; ++pass)
        for (const auto &direction : directions)
          {
            const double factor = dot(area, direction, q);
            for (unsigned int i = 0; i < N; ++i)
              q[i] -= factor * direction[i];
          }
      const double rest = std::sqrt(dot(area, q, q));
      if (rest <= contact.iteration_tolerance() * norm)
        break;
      AssertThrow(solution.solutions < 200,
                  ExcMessage("The iterations of the friction did not "
                             "converge."));
      for (auto &value : q)
        value /= rest;
      auto e = contact.relative_displacements(
        q,
        std::min(1e-4,
                 std::max(1e-8,
                          0.1 * contact.iteration_tolerance() * norm / rest)));
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int j = 0; j < N; ++j)
          e[i] -= matrix(i, j) * q[j];
      directions.push_back(std::move(q));
      corrections.push_back(std::move(e));
      ++solution.solutions;
    }

  auto w = product(t);
  solution.slip.resize(N);
  solution.sticks.assign(N, false);
  for (unsigned int i = 0; i < N; ++i)
    {
      const double       p       = t[i] * n[i];
      const Tensor<1, 3> tangent = along(t[i], n[i]);
      w[i] += approach;
      solution.pressure.push_back(p);
      solution.tangential.push_back(tangent);
      if (p > 0)
        {
          solution.contact_area += area[i];
          solution.resultant += area[i] * t[i];
          if (touched[i])
            solution.slip[i] = along(w[i] - displacements[i], n[i]);
          solution.sticks[i] =
            touched[i] && tangent.norm() < (1 - 1e-9) * friction * p;
          if (solution.sticks[i])
            solution.stick_area += area[i];
        }
      touched[i] = p > 0;
    }
  tractions     = t;
  displacements = w;
  return solution;
}
