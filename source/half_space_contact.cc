#include "../include/half_space_contact.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>

#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>

using namespace dealii;

namespace
{
  // A function whose mixed derivative d^2/dx dy is 1 / sqrt(x^2 + y^2),
  // continuous at the axes (the terms vanish there).
  double
  antiderivative(const double x, const double y)
  {
    double value = 0;
    if (x != 0)
      value += x * std::asinh(y / std::abs(x));
    if (y != 0)
      value += y * std::asinh(x / std::abs(y));
    return value;
  }
} // namespace


double
HalfSpaceContact::rectangle_integral(const double x1,
                                     const double x2,
                                     const double y1,
                                     const double y2)
{
  return antiderivative(x2, y2) - antiderivative(x1, y2) -
         antiderivative(x2, y1) + antiderivative(x1, y1);
}


HalfSpaceContact::HalfSpaceContact(const unsigned int n,
                                   const double       half_width,
                                   const double       effective_modulus)
  : n(n)
  , half_width(half_width)
  , h(2 * half_width / n)
  , modulus(effective_modulus)
  , by_offset((2 * n - 1) * (2 * n - 1))
{
  AssertThrow(n > 0 && half_width > 0 && effective_modulus > 0,
              ExcMessage("The contact grid needs cells, a width and a "
                         "modulus."));
  for (int dj = -int(n) + 1; dj < int(n); ++dj)
    for (int di = -int(n) + 1; di < int(n); ++di)
      {
        // Cell j about the origin, the centre of cell i, at the offset.
        const double x = di * h, y = dj * h;
        by_offset[(di + n - 1) + (2 * n - 1) * (dj + n - 1)] =
          rectangle_integral(x - h / 2, x + h / 2, y - h / 2, y + h / 2) /
          (numbers::PI * modulus);
      }
}


std::array<double, 2>
HalfSpaceContact::centre(const unsigned int index) const
{
  return {
    {-half_width + (index % n + 0.5) * h, -half_width + (index / n + 0.5) * h}};
}


double
HalfSpaceContact::coefficient(const unsigned int i, const unsigned int j) const
{
  const int di = int(j % n) - int(i % n);
  const int dj = int(j / n) - int(i / n);
  return by_offset[(di + n - 1) + (2 * n - 1) * (dj + n - 1)];
}


HalfSpaceContact::Solution
HalfSpaceContact::solve(const std::vector<double> &gap0) const
{
  AssertThrow(gap0.size() == n_cells(), ExcMessage("One gap per cell."));
  return solve_signorini(
    [this](const unsigned int i, const unsigned int j) {
      return coefficient(i, j);
    },
    gap0,
    std::vector<double>(n_cells(), cell_area()),
    true);
}


namespace
{
  // The force, the area, the peak and the number of the active cells.
  void
  add_totals(HalfSpaceContact::Solution &solution,
             const std::vector<double>  &area)
  {
    for (unsigned int i = 0; i < area.size(); ++i)
      if (solution.pressure[i] > 0)
        {
          solution.force += solution.pressure[i] * area[i];
          solution.contact_area += area[i];
          solution.peak_pressure =
            std::max(solution.peak_pressure, solution.pressure[i]);
          ++solution.active_cells;
        }
  }
} // namespace


HalfSpaceContact::Solution
solve_signorini(
  const std::function<double(unsigned int, unsigned int)> &coefficient,
  const std::vector<double>                               &gap0,
  const std::vector<double>                               &area,
  const bool                                               symmetric,
  const std::vector<bool>                                 &start)
{
  const unsigned int N = gap0.size();
  AssertThrow(area.size() == N, ExcMessage("One area per cell."));

  HalfSpaceContact::Solution solution;
  solution.pressure.assign(N, 0.);
  solution.gap = gap0;

  std::vector<bool> active(N, false);
  for (unsigned int i = 0; i < N; ++i)
    active[i] = start.empty() ? gap0[i] < 0 : start[i];

  // Gaps are compared with a tolerance relative to the largest overlap.
  double scale = 0;
  for (const double g : gap0)
    scale = std::max(scale, -g);
  const double tolerance = 1e-12 * std::max(scale, 1e-300);

  for (unsigned int iteration = 1; iteration <= 200; ++iteration)
    {
      solution.iterations = iteration;
      std::vector<unsigned int> set;
      for (unsigned int i = 0; i < N; ++i)
        if (active[i])
          set.push_back(i);

      std::fill(solution.pressure.begin(), solution.pressure.end(), 0.);
      if (!set.empty())
        {
          const unsigned int       m = set.size();
          LAPACKFullMatrix<double> matrix(m, m);
          Vector<double>           rhs(m);
          for (unsigned int a = 0; a < m; ++a)
            {
              rhs(a) = -gap0[set[a]];
              for (unsigned int b = 0; b < m; ++b)
                matrix(a, b) = coefficient(set[a], set[b]);
            }
          if (symmetric)
            matrix.compute_cholesky_factorization();
          else
            matrix.compute_lu_factorization();
          matrix.solve(rhs);
          for (unsigned int a = 0; a < m; ++a)
            solution.pressure[set[a]] = rhs(a);
        }

      // Negative pressures leave the set first; the gaps are checked once
      // all pressures are positive.
      bool changed = false;
      for (const unsigned int i : set)
        if (solution.pressure[i] < 0)
          {
            active[i] = false;
            changed   = true;
          }
      if (changed)
        continue;

      for (unsigned int i = 0; i < N; ++i)
        {
          double g = gap0[i];
          for (const unsigned int j : set)
            g += coefficient(i, j) * solution.pressure[j];
          solution.gap[i] = g;
          if (!active[i] && g < -tolerance)
            {
              active[i] = true;
              changed   = true;
            }
        }
      if (!changed)
        {
          solution.converged = true;
          break;
        }
    }

  add_totals(solution, area);
  return solution;
}


HalfSpaceContact::Solution
solve_signorini(
  const std::function<void(std::vector<double> &, const std::vector<double> &)>
                            &product,
  const std::vector<double> &diagonal,
  const std::vector<double> &gap0,
  const std::vector<double> &area,
  const std::vector<double> &initial_pressure,
  const double               tolerance)
{
  const unsigned int N = gap0.size();
  AssertThrow(area.size() == N && diagonal.size() == N &&
                initial_pressure.size() == N,
              ExcMessage("One value per cell."));
  HalfSpaceContact::Solution solution;
  solution.pressure = initial_pressure;
  solution.gap      = gap0;

  std::vector<bool> active(N);
  double            scale = 0;
  bool              any   = false;
  for (unsigned int i = 0; i < N; ++i)
    {
      active[i] = initial_pressure[i] > 0;
      any       = any || active[i];
      scale     = std::max(scale, -gap0[i]);
    }
  if (!any)
    for (unsigned int i = 0; i < N; ++i)
      active[i] = gap0[i] < 0;

  std::vector<double> x(N), y(N);
  for (unsigned int iteration = 1; iteration <= 200; ++iteration)
    {
      solution.iterations = iteration;
      std::vector<unsigned int> set;
      for (unsigned int i = 0; i < N; ++i)
        if (active[i])
          set.push_back(i);
      const unsigned int m = set.size();

      struct Operator
      {
        std::function<void(Vector<double> &, const Vector<double> &)> action;
        void
        vmult(Vector<double> &dst, const Vector<double> &src) const
        {
          action(dst, src);
        }
      } matrix, preconditioner;
      matrix.action = [&](Vector<double> &dst, const Vector<double> &src) {
        std::fill(x.begin(), x.end(), 0.);
        for (unsigned int a = 0; a < m; ++a)
          x[set[a]] = src(a);
        product(y, x);
        for (unsigned int a = 0; a < m; ++a)
          dst(a) = y[set[a]];
      };
      preconditioner.action = [&](Vector<double>       &dst,
                                  const Vector<double> &src) {
        for (unsigned int a = 0; a < m; ++a)
          dst(a) = src(a) / diagonal[set[a]];
      };
      Vector<double> rhs(m), pressure(m);
      for (unsigned int a = 0; a < m; ++a)
        {
          rhs(a)      = -gap0[set[a]];
          pressure(a) = solution.pressure[set[a]];
        }
      if (m > 0 && rhs.l2_norm() > 0)
        {
          SolverControl control(1000, tolerance * rhs.l2_norm());
          SolverGMRES<Vector<double>>::AdditionalData data;
          data.max_basis_size        = 100;
          data.right_preconditioning = true;
          SolverGMRES<Vector<double>>(control, data)
            .solve(matrix, pressure, rhs, preconditioner);
        }
      std::fill(solution.pressure.begin(), solution.pressure.end(), 0.);
      bool changed = false;
      for (unsigned int a = 0; a < m; ++a)
        if (pressure(a) < 0)
          {
            active[set[a]] = false;
            changed        = true;
          }
        else
          solution.pressure[set[a]] = pressure(a);
      if (changed)
        continue;

      // The gaps, compared with the accuracy of the pressures.
      product(y, solution.pressure);
      for (unsigned int i = 0; i < N; ++i)
        {
          solution.gap[i] = gap0[i] + y[i];
          if (!active[i] && solution.gap[i] < -10 * tolerance * scale)
            {
              active[i] = true;
              changed   = true;
            }
        }
      if (!changed)
        {
          solution.converged = true;
          break;
        }
    }
  add_totals(solution, area);
  return solution;
}
