#include "../include/kelvin_collocation.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

namespace
{
  // Duffy rule of the unit square about its centre: four triangles with
  // apex there, xi = P + s ((A - P) + t (B - A)), Jacobian s |det| = s / 2;
  // the factor s cancels the 1/r singularity of U at P.
  Quadrature<2>
  centre_duffy_rule(const unsigned int order)
  {
    const QGauss<1>               gauss(order);
    const Point<2>                P(0.5, 0.5);
    const std::array<Point<2>, 4> corners{
      {Point<2>(0, 0), Point<2>(1, 0), Point<2>(1, 1), Point<2>(0, 1)}};
    std::vector<Point<2>> points;
    std::vector<double>   weights;
    for (unsigned int side = 0; side < 4; ++side)
      {
        const Point<2> &A = corners[side];
        const Point<2> &B = corners[(side + 1) % 4];
        for (unsigned int a = 0; a < gauss.size(); ++a)
          for (unsigned int b = 0; b < gauss.size(); ++b)
            {
              const double s = gauss.point(a)[0], t = gauss.point(b)[0];
              points.push_back(P + s * ((A - P) + t * (B - A)));
              weights.push_back(gauss.weight(a) * gauss.weight(b) * s * 0.5);
            }
      }
    return Quadrature<2>(points, weights);
  }
} // namespace


KelvinCollocation::KelvinCollocation(const Triangulation<2, 3> &triangulation,
                                     const Mapping<2, 3>       &mapping,
                                     const double               young_modulus,
                                     const double               poisson_ratio,
                                     const MPI_Comm             comm,
                                     const bool                 exterior)
  : triangulation(triangulation)
  , mapping(mapping)
  , comm(comm)
  , mu(young_modulus / (2 * (1 + poisson_ratio)))
  , nu(poisson_ratio)
  , exterior(exterior)
{
  AssertThrow(young_modulus > 0 && poisson_ratio > -1 && poisson_ratio < 0.5,
              ExcMessage("Kelvin's solution needs E > 0, -1 < nu < 1/2."));

  const FE_DGQ<2, 3> fe(0);
  const QGauss<2>    far(2), middle(4);
  FEValues<2, 3>     values(mapping,
                        fe,
                        far,
                        update_quadrature_points | update_normal_vectors |
                          update_JxW_values);
  FEValues<2, 3>     for_areas(mapping, fe, middle, update_JxW_values);
  FEValues<2, 3>     at_centre(mapping,
                           fe,
                           Quadrature<2>(Point<2>(0.5, 0.5)),
                           update_quadrature_points | update_normal_vectors);
  for (const auto &cell : triangulation.active_cell_iterators())
    {
      at_centre.reinit(cell);
      cells.push_back(cell);
      centres.push_back(at_centre.quadrature_point(0));
      normals.push_back(at_centre.normal_vector(0));
      diameters.push_back(cell->diameter());
      values.reinit(cell);
      std::array<Rule, 4> cell_rules;
      cell_rules[0] = {values.get_quadrature_points(),
                       values.get_normal_vectors(),
                       values.get_JxW_values()};
      rules.push_back(std::move(cell_rules));
      for_areas.reinit(cell);
      double area = 0;
      for (const double w : for_areas.get_JxW_values())
        area += w;
      areas.push_back(area);
    }

  // Normals out of the enclosed region: int n . (x - x0) = 3 |Omega| > 0;
  // into it for the medium around.
  Point<3> centroid;
  double   total = 0;
  for (unsigned int i = 0; i < centres.size(); ++i)
    {
      centroid += areas[i] * centres[i];
      total += areas[i];
    }
  centroid /= total;
  double flux = 0;
  for (unsigned int i = 0; i < centres.size(); ++i)
    flux += areas[i] * (normals[i] * (centres[i] - centroid));
  inward = (flux < 0) != exterior;
  if (inward)
    {
      for (auto &n : normals)
        n *= -1;
      for (auto &cell_rules : rules)
        for (auto &rule : cell_rules)
          for (auto &n : rule.normals)
            n *= -1;
    }
  distribute_cells();
}


void
KelvinCollocation::sum(std::vector<Tensor<1, 3>> &values) const
{
  std::vector<double> all(3 * values.size());
  for (unsigned int i = 0; i < values.size(); ++i)
    for (unsigned int c = 0; c < 3; ++c)
      all[3 * i + c] = values[i][c];
  Utilities::MPI::sum(all, comm, all);
  for (unsigned int i = 0; i < values.size(); ++i)
    for (unsigned int c = 0; c < 3; ++c)
      values[i][c] = all[3 * i + c];
}


std::vector<unsigned int>
KelvinCollocation::compute_near_rules(const std::vector<unsigned int> &rows)
{
  std::vector<unsigned int> needed;
  if (rows.empty())
    return needed;
  // A ball about the centres of the rows rules most cells out.
  Point<3> middle;
  for (const unsigned int i : rows)
    middle += centres[i] / double(rows.size());
  double radius = 0;
  for (const unsigned int i : rows)
    radius = std::max(radius, middle.distance(centres[i]));
  for (unsigned int j = 0; j < n_cells(); ++j)
    if (middle.distance(centres[j]) <= (radius + 4 * diameters[j]) * 1.001)
      for (const unsigned int i : rows)
        if (rule_of(i, j) != 0)
          {
            needed.push_back(j);
            break;
          }

  const FE_DGQ<2, 3>                 fe(0);
  const std::array<Quadrature<2>, 3> quadratures{
    {QGauss<2>(4), QIterated<2>(QGauss<1>(4), 4), centre_duffy_rule(8)}};
  for (unsigned int r = 0; r < 3; ++r)
    {
      FEValues<2, 3> values(mapping,
                            fe,
                            quadratures[r],
                            update_quadrature_points | update_normal_vectors |
                              update_JxW_values);
      for (const unsigned int j : needed)
        {
          values.reinit(cells[j]);
          Rule &rule = rules[j][r + 1];
          rule       = {values.get_quadrature_points(),
                        values.get_normal_vectors(),
                        values.get_JxW_values()};
          if (inward)
            for (auto &n : rule.normals)
              n *= -1;
        }
    }
  return needed;
}


void
KelvinCollocation::clear_near_rules(const std::vector<unsigned int> &cells)
{
  for (const unsigned int j : cells)
    for (unsigned int r = 1; r < 4; ++r)
      rules[j][r] = Rule();
}


template <typename AddH, typename AddG>
void
KelvinCollocation::for_near_blocks(const unsigned int row,
                                   const AddH        &add_H,
                                   const AddG        &add_G) const
{
  const NearBlocks  &group = near[row / near_rows];
  const unsigned int r     = row % near_rows;
  Tensor<2, 3>       block;
  for (unsigned int k = group.start_G[r]; k < group.start_G[r + 1]; ++k)
    {
      unsigned int e = 0;
      for (unsigned int a = 0; a < 3; ++a)
        for (unsigned int b = a; b < 3; ++b)
          block[a][b] = block[b][a] = group.G[k][e++];
      add_G(group.columns_G[k], block);
    }
  for (unsigned int k = group.start_H[r]; k < group.start_H[r + 1]; ++k)
    {
      for (unsigned int a = 0; a < 3; ++a)
        for (unsigned int b = 0; b < 3; ++b)
          block[a][b] = group.H[k][3 * a + b];
      add_H(group.columns_H[k], block);
    }
}


std::vector<KelvinCollocation::GradientStencil>
KelvinCollocation::gradient_stencils() const
{
  const unsigned int           N = n_cells();
  std::vector<GradientStencil> stencils(N);
  parallel::apply_to_subranges(
    0u,
    static_cast<unsigned int>(my_rows.size()),
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int row = begin; row < end; ++row)
        {
          const unsigned int j = my_rows[row];
          GradientStencil   &stencil = stencils[j];
          const Tensor<1, 3> e1 =
            [&]() {
              Tensor<1, 3> axis;
              axis[std::abs(normals[j][0]) < 0.6 ? 0 : 1] = 1;
              const Tensor<1, 3> t = cross_product_3d(normals[j], axis);
              return t / t.norm();
            }();
          const Tensor<1, 3> e2 = cross_product_3d(normals[j], e1);
          // On a uniform mesh of squares the eight cells around j. Where the
          // cells next to j are too few for a gradient (long cells, or few
          // on a narrow face), farther ones as well. None beyond an edge of
          // the body: across a right angle the product of the normals is
          // zero up to rounding, which must not decide.
          Tensor<2, 2>              moments;
          std::vector<Tensor<1, 2>> offsets;
          std::vector<double>       squares;
          for (double reach = 0.55; reach < 5; reach *= 1.4)
            {
              moments = 0;
              offsets.clear();
              squares.clear();
              stencil.cells.clear();
              for (unsigned int k = 0; k < N; ++k)
                {
                  const Tensor<1, 3> d = centres[k] - centres[j];
                  if (k == j || normals[k] * normals[j] < 1e-3 ||
                      d.norm() > reach * (diameters[j] + diameters[k]))
                    continue;
                  const Tensor<1, 2> s({d * e1, d * e2});
                  const double       w = 1. / s.norm_square();
                  moments += w * outer_product(s, s);
                  stencil.cells.push_back(k);
                  offsets.push_back(s);
                  squares.push_back(w);
                }
              if (stencil.cells.size() >= 2 &&
                  determinant(moments) >
                    1e-6 * trace(moments) * trace(moments))
                break;
              stencil.cells.clear();
            }
          // An exception thrown in a thread would be lost: checked below.
          if (stencil.cells.empty())
            continue;
          const Tensor<2, 2> inverse = invert(moments);
          for (unsigned int k = 0; k < offsets.size(); ++k)
            {
              const Tensor<1, 2> g = squares[k] * (inverse * offsets[k]);
              stencil.weights.push_back(g[0] * e1 + g[1] * e2);
            }
        }
    },
    8);

  // Every process takes the stencils of the others: the lengths, then the
  // cells and the weights one after another.
  std::vector<double> lengths(N, 0.);
  for (const unsigned int j : my_rows)
    lengths[j] = stencils[j].cells.size();
  Utilities::MPI::sum(lengths, comm, lengths);
  std::vector<unsigned int> start(N + 1, 0);
  for (unsigned int j = 0; j < N; ++j)
    start[j + 1] = start[j] + static_cast<unsigned int>(lengths[j]);
  std::vector<double> all(4 * start[N], 0.);
  for (const unsigned int j : my_rows)
    for (unsigned int k = 0; k < stencils[j].cells.size(); ++k)
      {
        double *entry = &all[4 * (start[j] + k)];
        entry[0]      = stencils[j].cells[k];
        for (unsigned int c = 0; c < 3; ++c)
          entry[c + 1] = stencils[j].weights[k][c];
      }
  Utilities::MPI::sum(all, comm, all);
  for (unsigned int j = 0; j < N; ++j)
    {
      stencils[j].cells.clear();
      stencils[j].weights.clear();
      for (unsigned int k = start[j]; k < start[j + 1]; ++k)
        {
          const double *entry = &all[4 * k];
          stencils[j].cells.push_back(static_cast<unsigned int>(entry[0]));
          stencils[j].weights.push_back(
            Tensor<1, 3>({entry[1], entry[2], entry[3]}));
        }
    }
  for (const auto &stencil : stencils)
    AssertThrow(!stencil.cells.empty(),
                ExcMessage("Too few cells around one for a gradient."));
  return stencils;
}


void
KelvinCollocation::assemble(const bool linear_displacements)
{
  const unsigned int                 N = n_cells();
  const std::vector<GradientStencil> stencils =
    linear_displacements ? gradient_stencils() : std::vector<GradientStencil>();
  H.reinit(3 * my_rows.size(), 3 * N);
  G.reinit(3 * my_rows.size(), 3 * N);

  fmm                         = nullptr;
  const auto cells_with_rules = compute_near_rules(my_rows);

  const auto rows = [&](const unsigned int begin, const unsigned int end) {
    for (unsigned int row = begin; row < end; ++row)
      {
        const unsigned int i   = my_rows[row];
        const auto         add = [&](FullMatrix<double> &matrix,
                             const unsigned int  k,
                             const Tensor<2, 3> &block,
                             const double        sign) {
          for (unsigned int a = 0; a < 3; ++a)
            for (unsigned int b = 0; b < 3; ++b)
              matrix(3 * row + a, 3 * k + b) += sign * block[a][b];
        };
        for (unsigned int j = 0; j < N; ++j)
          {
            const PairIntegrals pair = integrate(i, j, rule_of(i, j));
            add(G, j, pair.g, 1.);
            // On the cell itself the integral of T belongs to the diagonal;
            // in the moment y - x_i leaves a singularity 1/r, which the
            // Duffy rule takes.
            if (j != i)
              add(H, j, pair.h, 1.);
            // The gradient of a constant is zero: the rows keep their sums.
            if (linear_displacements)
              for (unsigned int k = 0; k < stencils[j].cells.size(); ++k)
                {
                  Tensor<2, 3> c;
                  for (unsigned int d = 0; d < 3; ++d)
                    c += stencils[j].weights[k][d] * pair.moment[d];
                  add(H, stencils[j].cells[k], c, 1.);
                  add(H, j, c, -1.);
                }
          }
        // A rigid translation: the rows of H sum to zero, or to one.
        for (unsigned int a = 0; a < 3; ++a)
          for (unsigned int b = 0; b < 3; ++b)
            {
              double sum = 0;
              for (unsigned int j = 0; j < N; ++j)
                if (j != i)
                  sum += H(3 * row + a, 3 * j + b);
              H(3 * row + a, 3 * i + b) = (exterior && a == b ? 1. : 0.) - sum;
            }
      }
  };
  parallel::apply_to_subranges(0u,
                               static_cast<unsigned int>(my_rows.size()),
                               rows,
                               8);
  clear_near_rules(cells_with_rules);
}


void
KelvinCollocation::factorize(const std::vector<bool> &dirichlet_cells)
{
  const unsigned int N = n_cells();
  AssertThrow(dirichlet_cells.size() == N, ExcMessage("One flag per cell."));
  dirichlet = dirichlet_cells;
  krylov_images.clear();
  krylov_directions.clear();
  if (is_multipole())
    {
      build_preconditioner();
      return;
    }
  // With more processes than groups of cells some have no rows.
  AssertThrow(my_rows.empty() || H.n() == 3 * N,
              ExcMessage("Assemble before factorising."));
  // The rows of the unknowns, gathered on process 0, one cell at a time.
  const unsigned int  rank  = Utilities::MPI::this_mpi_process(comm),
                     ranks = Utilities::MPI::n_mpi_processes(comm);
  std::vector<double> buffer(9 * N);
  const auto          fill = [&](const unsigned int row) {
    for (unsigned int a = 0; a < 3; ++a)
      for (unsigned int j = 0; j < N; ++j)
        for (unsigned int b = 0; b < 3; ++b)
          buffer[3 * N * a + 3 * j + b] =
            dirichlet[j] ? -G(3 * row + a, 3 * j + b) :
                           H(3 * row + a, 3 * j + b);
  };
  if (rank != 0)
    {
      for (unsigned int row = 0; row < my_rows.size(); ++row)
        {
          fill(row);
          const int ierr =
            MPI_Send(buffer.data(), buffer.size(), MPI_DOUBLE, 0, 0, comm);
          AssertThrowMPI(ierr);
        }
      return;
    }
  system.reinit(3 * N, 3 * N);
  for (unsigned int process = 0; process < ranks; ++process)
    {
      const auto cells = rows_of(process);
      for (unsigned int row = 0; row < cells.size(); ++row)
        {
          if (process == 0)
            fill(row);
          else
            {
              const int ierr = MPI_Recv(buffer.data(),
                                        buffer.size(),
                                        MPI_DOUBLE,
                                        process,
                                        0,
                                        comm,
                                        MPI_STATUS_IGNORE);
              AssertThrowMPI(ierr);
            }
          for (unsigned int a = 0; a < 3; ++a)
            for (unsigned int c = 0; c < 3 * N; ++c)
              system(3 * cells[row] + a, c) = buffer[3 * N * a + c];
        }
    }
  system.compute_lu_factorization();
}


std::vector<Tensor<1, 3>>
KelvinCollocation::solve(const std::vector<Tensor<1, 3>> &prescribed) const
{
  return solve(prescribed, std::vector<Tensor<1, 3>>(n_cells()));
}


std::vector<Tensor<1, 3>>
KelvinCollocation::solve(const std::vector<Tensor<1, 3>> &prescribed,
                         const std::vector<Tensor<1, 3>> &guess,
                         const double                     tolerance) const
{
  const unsigned int N = n_cells();
  AssertThrow(prescribed.size() == N && guess.size() == N,
              ExcMessage("One value per cell."));
  if (is_multipole())
    {
      // The unknowns z, u on the traction cells and t on the others, solve
      // (H u - G t)(z) = (G t - H u)(prescribed).
      using Values     = std::vector<Tensor<1, 3>>;
      const auto apply = [&](const Values &values, const bool unknown) {
        Values u(N), t(N);
        for (unsigned int j = 0; j < N; ++j)
          (dirichlet[j] == unknown ? t : u)[j] = values[j];
        return residual(u, t);
      };
      // GCR, for the first solution the same as GMRES: directions z_k with
      // orthonormal images c_k = A z_k, the residual orthogonal to them. Those
      // of the last solutions are kept, and take out of the residual at once
      // what they span. Here the vectors hold the rows of this process.
      const unsigned int n   = 3 * my_rows.size();
      const auto         own = [&](const Values &values) {
        std::vector<double> part(n);
        for (unsigned int row = 0; row < my_rows.size(); ++row)
          for (unsigned int b = 0; b < 3; ++b)
            part[3 * row + b] = values[my_rows[row]][b];
        return part;
      };
      const auto products = [&](const std::vector<std::vector<double>> &a,
                                const std::vector<double>              &b) {
        std::vector<double> result(a.size(), 0.);
        for (unsigned int k = 0; k < a.size(); ++k)
          for (unsigned int row = 0; row < n; ++row)
            result[k] += a[k][row] * b[row];
        Utilities::MPI::sum(result, comm, result);
        return result;
      };
      const auto add = [&](std::vector<double>       &a,
                           const double               factor,
                           const std::vector<double> &b) {
        for (unsigned int row = 0; row < n; ++row)
          a[row] += factor * b[row];
      };
      const auto norm = [&](const std::vector<double> &a) {
        return std::sqrt(products({a}, a)[0]);
      };

      iterations              = 0;
      std::vector<double> r   = own(apply(prescribed, false));
      const double        rhs = norm(r);
      if (rhs == 0)
        return Values(N);
      const double accuracy =
        (tolerance > 0 ? tolerance : multipole.tolerance) * rhs;
      std::vector<double> x = own(guess);
      if (norm(x) > 0)
        add(r, 1., own(apply(guess, true)));
      const auto known = products(krylov_images, r);
      for (unsigned int k = 0; k < known.size(); ++k)
        {
          add(x, known[k], krylov_directions[k]);
          add(r, -known[k], krylov_images[k]);
        }
      double residual_norm = norm(r);
      // The next direction is the residual, preconditioned; the last image if
      // the residual did not fall, which would give the same direction again.
      bool stagnates = false;
      while (residual_norm > accuracy)
        {
          AssertThrow(iterations < 500,
                      ExcMessage("The solution of the body does not converge."));
          ++iterations;
          const auto &next = stagnates ? krylov_images.back() : r;
          Vector<double> source(3 * N), direction(3 * N);
          for (unsigned int row = 0; row < my_rows.size(); ++row)
            for (unsigned int b = 0; b < 3; ++b)
              source(3 * my_rows[row] + b) = next[3 * row + b];
          precondition(direction, source);
          Values z(N);
          for (unsigned int j = 0; j < N; ++j)
            for (unsigned int b = 0; b < 3; ++b)
              z[j][b] = direction(3 * j + b);
          std::vector<double> image = own(apply(z, true)), step = own(z);
          for (double &value : image)
            value = -value;
          for (unsigned int pass = 0; pass < 2; ++pass)
            {
              const auto along = products(krylov_images, image);
              for (unsigned int k = 0; k < along.size(); ++k)
                {
                  add(image, -along[k], krylov_images[k]);
                  add(step, -along[k], krylov_directions[k]);
                }
            }
          const double length = norm(image);
          AssertThrow(length > 0, ExcMessage("The system is singular."));
          for (unsigned int row = 0; row < n; ++row)
            {
              image[row] /= length;
              step[row] /= length;
            }
          const double factor = products({image}, r)[0];
          add(x, factor, step);
          add(r, -factor, image);
          krylov_images.push_back(std::move(image));
          krylov_directions.push_back(std::move(step));
          stagnates     = std::abs(factor) < 1e-3 * residual_norm;
          residual_norm = norm(r);
        }
      // The first ones hold the smooth fields common to all solutions.
      if (krylov_images.size() > multipole.recycled)
        {
          krylov_images.resize(multipole.recycled);
          krylov_directions.resize(multipole.recycled);
        }
      Values unknown(N);
      for (unsigned int row = 0; row < my_rows.size(); ++row)
        for (unsigned int b = 0; b < 3; ++b)
          unknown[my_rows[row]][b] = x[3 * row + b];
      sum(unknown);
      return unknown;
    }
  std::vector<Tensor<1, 3>> known_u(N), known_t(N);
  for (unsigned int j = 0; j < N; ++j)
    (dirichlet[j] ? known_u : known_t)[j] = prescribed[j];
  const auto     known = residual(known_u, known_t);
  Vector<double> rhs(3 * N);
  if (Utilities::MPI::this_mpi_process(comm) == 0)
    {
      for (unsigned int j = 0; j < N; ++j)
        for (unsigned int b = 0; b < 3; ++b)
          rhs(3 * j + b) = known[j][b];
      system.solve(rhs);
    }
  Utilities::MPI::sum(rhs, comm, rhs);
  std::vector<Tensor<1, 3>> unknown(N);
  for (unsigned int j = 0; j < N; ++j)
    for (unsigned int b = 0; b < 3; ++b)
      unknown[j][b] = rhs(3 * j + b);
  return unknown;
}


std::vector<std::vector<Tensor<1, 3>>>
KelvinCollocation::responses(const std::vector<unsigned int> &sources,
                             const std::vector<Tensor<1, 3>> &directions,
                             const std::vector<unsigned int> &targets) const
{
  const unsigned int N = n_cells();
  AssertThrow(sources.size() == directions.size(),
              ExcMessage("One direction per source."));
  for (const unsigned int j : sources)
    AssertThrow(!dirichlet[j],
                ExcMessage("A traction is applied on a Dirichlet cell."));
  if (is_multipole())
    {
      std::vector<std::vector<Tensor<1, 3>>> result;
      for (unsigned int s = 0; s < sources.size(); ++s)
        {
          std::vector<Tensor<1, 3>> traction(N);
          traction[sources[s]] = directions[s];
          const auto u         = solve(traction);
          result.emplace_back();
          for (const unsigned int k : targets)
            result.back().push_back(dirichlet[k] ? Tensor<1, 3>() : u[k]);
        }
      return result;
    }
  // The loads, in groups: the right-hand sides from the rows of each
  // process, the solutions from process 0.
  const bool          root = Utilities::MPI::this_mpi_process(comm) == 0;
  const unsigned int  group = 300;
  std::vector<double> all(3 * sources.size() * targets.size(), 0.);
  for (unsigned int first = 0; first < sources.size(); first += group)
    {
      const unsigned int  n = std::min<unsigned int>(group,
                                                    sources.size() - first);
      std::vector<double> loads(std::size_t(3 * N) * n, 0.);
      for (unsigned int s = 0; s < n; ++s)
        for (unsigned int row = 0; row < my_rows.size(); ++row)
          for (unsigned int a = 0; a < 3; ++a)
            for (unsigned int b = 0; b < 3; ++b)
              loads[std::size_t(3 * N) * s + 3 * my_rows[row] + a] +=
                G(3 * row + a, 3 * sources[first + s] + b) *
                directions[first + s][b];
      const int ierr = MPI_Reduce(root ? MPI_IN_PLACE : loads.data(),
                                  loads.data(),
                                  loads.size(),
                                  MPI_DOUBLE,
                                  MPI_SUM,
                                  0,
                                  comm);
      AssertThrowMPI(ierr);
      if (!root)
        continue;
      LAPACKFullMatrix<double> rhs(3 * N, n);
      for (unsigned int s = 0; s < n; ++s)
        for (unsigned int row = 0; row < 3 * N; ++row)
          rhs(row, s) = loads[std::size_t(3 * N) * s + row];
      system.solve(rhs);
      for (unsigned int s = 0; s < n; ++s)
        for (unsigned int k = 0; k < targets.size(); ++k)
          for (unsigned int b = 0; b < 3; ++b)
            all[3 * (std::size_t(first + s) * targets.size() + k) + b] =
              rhs(3 * targets[k] + b, s);
    }
  Utilities::MPI::sum(all, comm, all);
  std::vector<std::vector<Tensor<1, 3>>> result(
    sources.size(), std::vector<Tensor<1, 3>>(targets.size()));
  for (unsigned int s = 0; s < sources.size(); ++s)
    for (unsigned int k = 0; k < targets.size(); ++k)
      for (unsigned int b = 0; b < 3; ++b)
        result[s][k][b] = all[3 * (std::size_t(s) * targets.size() + k) + b];
  return result;
}


unsigned int
KelvinCollocation::rule_of(const unsigned int i, const unsigned int j) const
{
  const double ratio = centres[i].distance(centres[j]) / diameters[j];
  return j == i ? 3 : ratio > 4.0 ? 0 : ratio > 1.5 ? 1 : 2;
}


KelvinCollocation::PairIntegrals
KelvinCollocation::integrate(const unsigned int i,
                             const unsigned int j,
                             const unsigned int r) const
{
  const double cu = 1. / (16 * numbers::PI * mu * (1 - nu));
  const double ct = 1. / (8 * numbers::PI * (1 - nu));
  const Rule  &rule = rules[j][r];
  PairIntegrals result;
  for (unsigned int q = 0; q < rule.weights.size(); ++q)
    {
      const Tensor<1, 3>  d      = rule.points[q] - centres[i];
      const double        length = d.norm();
      const Tensor<1, 3>  e      = d / length;
      const Tensor<1, 3> &n      = rule.normals[q];
      const Tensor<1, 3>  offset = rule.points[q] - centres[j];
      const double        drdn = e * n, w = rule.weights[q];
      for (unsigned int a = 0; a < 3; ++a)
        for (unsigned int b = 0; b < 3; ++b)
          {
            const double delta = a == b ? 1. : 0.;
            result.g[a][b] +=
              w * cu / length * ((3 - 4 * nu) * delta + e[a] * e[b]);
            const double t = -w * ct / (length * length) *
                             (drdn * ((1 - 2 * nu) * delta + 3 * e[a] * e[b]) -
                              (1 - 2 * nu) * (e[a] * n[b] - e[b] * n[a]));
            result.h[a][b] += t;
            for (unsigned int c = 0; c < 3; ++c)
              result.moment[c][a][b] += t * offset[c];
          }
    }
  return result;
}


void
KelvinCollocation::assemble_multipole(const bool           linear_displacements,
                                      const MultipoleData &data)
{
  const unsigned int N = n_cells();
  multipole            = data;
  krylov_images.clear();
  krylov_directions.clear();
  H.reinit(0, 0);
  G.reinit(0, 0);
  stencils = linear_displacements ? gradient_stencils() :
                                    std::vector<GradientStencil>(N);
  std::vector<Point<3>> points;
  std::vector<bool>     targets;
  origin = Point<3>();
  for (unsigned int j = 0; j < N; ++j)
    {
      for (const auto &y : rules[j][0].points)
        points.push_back(y);
      origin += centres[j] / double(N);
    }
  targets.assign(points.size(), false);
  points.insert(points.end(), centres.begin(), centres.end());
  targets.resize(points.size(), true);
  LaplaceFMM::AdditionalData fmm_data;
  fmm_data.order               = data.order;
  fmm_data.theta               = data.theta;
  fmm_data.max_points_per_leaf = data.max_points_per_leaf;
  fmm = std::make_unique<LaplaceFMM>(comm);
  fmm->reinit(points, fmm_data, targets);

  // The near cells: their integrals less those of the far rule, which the
  // multipole method includes. The one of T over a cell from its own centre
  // belongs to the diagonal, the row sum.
  // The rules of the near cells are kept only for the rows of a group.
  near.assign((my_rows.size() + near_rows - 1) / near_rows, NearBlocks());
  using Row = std::vector<std::pair<unsigned int, Tensor<2, 3>>>;
  for (unsigned int g = 0; g < near.size(); ++g)
    {
      const std::vector<unsigned int> rows(
        my_rows.begin() + g * near_rows,
        my_rows.begin() +
          std::min<std::size_t>((g + 1) * near_rows, my_rows.size()));
      const auto       near_cells = compute_near_rules(rows);
      std::vector<Row> rows_H(rows.size()), rows_G(rows.size());
      parallel::apply_to_subranges(
        0u,
        static_cast<unsigned int>(rows.size()),
        [&](const unsigned int begin, const unsigned int end) {
          for (unsigned int m = begin; m < end; ++m)
            {
              const unsigned int i   = rows[m];
              Row               &row = rows_H[m];
              for (const unsigned int j : near_cells)
                {
                  const unsigned int r = rule_of(i, j);
                  if (r == 0)
                    continue;
                  PairIntegrals       change = integrate(i, j, r);
                  const PairIntegrals far    = integrate(i, j, 0);
                  if (j == i)
                    change.h = 0;
                  change.h -= far.h;
                  rows_G[m].emplace_back(j, change.g - far.g);
                  for (unsigned int k = 0; k < stencils[j].cells.size(); ++k)
                    {
                      Tensor<2, 3> c;
                      for (unsigned int d = 0; d < 3; ++d)
                        c += stencils[j].weights[k][d] *
                             (change.moment[d] - far.moment[d]);
                      row.emplace_back(stencils[j].cells[k], c);
                      change.h -= c;
                    }
                  row.emplace_back(j, change.h);
                }
              // One entry per column.
              std::sort(row.begin(),
                        row.end(),
                        [](const auto &a, const auto &b) {
                          return a.first < b.first;
                        });
              unsigned int last = 0;
              for (unsigned int k = 1; k < row.size(); ++k)
                if (row[k].first == row[last].first)
                  row[last].second += row[k].second;
                else
                  row[++last] = row[k];
              row.resize(last + 1);
            }
        },
        8);
      clear_near_rules(near_cells);

      NearBlocks &group = near[g];
      group.start_H     = {0};
      group.start_G     = {0};
      for (unsigned int m = 0; m < rows.size(); ++m)
        {
          group.start_H.push_back(group.start_H.back() + rows_H[m].size());
          group.start_G.push_back(group.start_G.back() + rows_G[m].size());
        }
      group.columns_H.reserve(group.start_H.back());
      group.H.reserve(group.start_H.back());
      group.columns_G.reserve(group.start_G.back());
      group.G.reserve(group.start_G.back());
      for (unsigned int m = 0; m < rows.size(); ++m)
        {
          for (const auto &[j, block] : rows_H[m])
            {
              group.columns_H.push_back(j);
              std::array<float, 9> values;
              for (unsigned int a = 0; a < 3; ++a)
                for (unsigned int b = 0; b < 3; ++b)
                  values[3 * a + b] = block[a][b];
              group.H.push_back(values);
            }
          for (const auto &[j, block] : rows_G[m])
            {
              group.columns_G.push_back(j);
              group.G.push_back({{float(block[0][0]),
                                  float(block[0][1]),
                                  float(block[0][2]),
                                  float(block[1][1]),
                                  float(block[1][2]),
                                  float(block[2][2])}});
            }
        }
    }

  // A rigid translation: the rows of H sum to zero, or to one.
  diagonal_H.assign(N, Tensor<2, 3>());
  std::vector<Tensor<2, 3>> sums(N);
  for (unsigned int b = 0; b < 3; ++b)
    {
      Tensor<1, 3> axis;
      axis[b]      = 1;
      const auto r = residual(std::vector<Tensor<1, 3>>(N, axis),
                              std::vector<Tensor<1, 3>>(N));
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int a = 0; a < 3; ++a)
          sums[i][a][b] = r[i][a] + (exterior && a == b ? 1. : 0.);
    }
  diagonal_H = sums;
}


std::vector<Tensor<1, 3>>
KelvinCollocation::residual(const std::vector<Tensor<1, 3>> &u,
                            const std::vector<Tensor<1, 3>> &t) const
{
  const unsigned int N = n_cells();
  AssertThrow(u.size() == N && t.size() == N,
              ExcMessage("One value per cell."));
  std::vector<Tensor<1, 3>> result(N);
  if (!is_multipole())
    {
      Vector<double> x(3 * N), y(3 * N), z(3 * my_rows.size());
      for (unsigned int j = 0; j < N; ++j)
        for (unsigned int b = 0; b < 3; ++b)
          {
            x(3 * j + b) = -u[j][b];
            y(3 * j + b) = t[j][b];
          }
      if (!my_rows.empty())
        {
          G.vmult(z, y);
          H.vmult_add(z, x);
        }
      for (unsigned int row = 0; row < my_rows.size(); ++row)
        for (unsigned int b = 0; b < 3; ++b)
          result[my_rows[row]][b] = z(3 * row + b);
      sum(result);
      return result;
    }

  // The four sets of sources of G t - H u at the points of the far rule.
  const double       cu  = 1. / (16 * numbers::PI * mu * (1 - nu));
  const double       ct  = 1. / (8 * numbers::PI * (1 - nu));
  const unsigned int n_q = rules[0][0].points.size(), n = N * (n_q + 1);
  std::vector<std::vector<double>> charges(4, std::vector<double>(n, 0.));
  std::vector<std::vector<Tensor<1, 3>>> dipoles(4,
                                                 std::vector<Tensor<1, 3>>(n));
  for (unsigned int j = 0; j < N; ++j)
    {
      const Rule  &rule = rules[j][0];
      Tensor<2, 3> gradient;
      for (unsigned int k = 0; k < stencils[j].cells.size(); ++k)
        gradient += outer_product(u[stencils[j].cells[k]] - u[j],
                                  stencils[j].weights[k]);
      for (unsigned int q = 0; q < n_q; ++q)
        {
          const unsigned int  k = j * n_q + q;
          const double        w = rule.weights[q];
          const Tensor<1, 3> &m = rule.normals[q];
          const Tensor<1, 3>  y = rule.points[q] - origin;
          const Tensor<1, 3>  v =
            u[j] + gradient * (rule.points[q] - centres[j]);
          // S = (m v^T + v m^T) / 2
          const Tensor<1, 3> Sy = 0.5 * ((v * y) * m + (m * y) * v);
          for (unsigned int c = 0; c < 3; ++c)
            {
              charges[c][k] = w * cu * t[j][c];
              dipoles[c][k] = -w * ct * 0.5 * (m[c] * v + v[c] * m);
            }
          charges[3][k] =
            w * (cu * (y * t[j]) - ct * (1 - 2 * nu) * (m * v));
          dipoles[3][k] = -w * ct * Sy;
        }
    }
  std::vector<std::vector<double>>       V;
  std::vector<std::vector<Tensor<1, 3>>> dV;
  fmm->evaluate_combined_sets_with_gradient(std::move(charges),
                                            std::move(dipoles),
                                            V,
                                            dV);

  parallel::apply_to_subranges(
    0u,
    static_cast<unsigned int>(my_rows.size()),
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int row = begin; row < end; ++row)
        {
          const unsigned int i = my_rows[row];
          const Tensor<1, 3> x = centres[i] - origin;
          Tensor<1, 3>       r = dV[3][i] - diagonal_H[i] * u[i];
          for (unsigned int c = 0; c < 3; ++c)
            {
              r[c] += (3 - 4 * nu) * V[c][i];
              r -= x[c] * dV[c][i];
            }
          for_near_blocks(
            row,
            [&](const unsigned int j, const Tensor<2, 3> &block) {
              r -= block * u[j];
            },
            [&](const unsigned int j, const Tensor<2, 3> &block) {
              r += block * t[j];
            });
          result[i] = r;
        }
    },
    64);
  sum(result);
  return result;
}


void
KelvinCollocation::distribute_cells()
{
  // Blocks of cells close to each other, by bisection of the longest side.
  const unsigned int N = n_cells();
  blocks.clear();
  std::vector<unsigned int> all(N);
  std::iota(all.begin(), all.end(), 0u);
  std::vector<std::vector<unsigned int>> stack = {all};
  while (!stack.empty())
    {
      auto cells = std::move(stack.back());
      stack.pop_back();
      if (cells.size() <= block_size)
        {
          std::sort(cells.begin(), cells.end());
          blocks.push_back(std::move(cells));
          continue;
        }
      Point<3> lower = centres[cells[0]], upper = lower;
      for (const unsigned int i : cells)
        for (unsigned int d = 0; d < 3; ++d)
          {
            lower[d] = std::min(lower[d], centres[i][d]);
            upper[d] = std::max(upper[d], centres[i][d]);
          }
      unsigned int axis = 0;
      for (unsigned int d = 1; d < 3; ++d)
        if (upper[d] - lower[d] > upper[axis] - lower[axis])
          axis = d;
      const auto middle = cells.begin() + cells.size() / 2;
      std::nth_element(cells.begin(),
                       middle,
                       cells.end(),
                       [&](const unsigned int a, const unsigned int b) {
                         return centres[a][axis] < centres[b][axis];
                       });
      stack.emplace_back(cells.begin(), middle);
      stack.emplace_back(middle, cells.end());
    }

  const unsigned int rank  = Utilities::MPI::this_mpi_process(comm),
                     ranks = Utilities::MPI::n_mpi_processes(comm);
  my_blocks = {std::size_t(blocks.size()) * rank / ranks,
               std::size_t(blocks.size()) * (rank + 1) / ranks};
  my_rows   = rows_of(rank);
}


std::vector<unsigned int>
KelvinCollocation::rows_of(const unsigned int process) const
{
  const unsigned int ranks = Utilities::MPI::n_mpi_processes(comm);
  std::vector<unsigned int> rows;
  for (std::size_t b = std::size_t(blocks.size()) * process / ranks;
       b < std::size_t(blocks.size()) * (process + 1) / ranks;
       ++b)
    rows.insert(rows.end(), blocks[b].begin(), blocks[b].end());
  return rows;
}


void
KelvinCollocation::build_preconditioner()
{
  const unsigned int N = n_cells();
  block_inverses.clear();
  block_inverses.resize(my_blocks.second - my_blocks.first);
  // The position in my_rows of the first cell of each block.
  std::vector<unsigned int> first_row = {0};
  for (unsigned int b = my_blocks.first; b < my_blocks.second; ++b)
    first_row.push_back(first_row.back() + blocks[b].size());
  parallel::apply_to_subranges(
    my_blocks.first,
    my_blocks.second,
    [&](const unsigned int begin, const unsigned int end) {
      std::vector<int> position(N, -1);
      for (unsigned int b = begin; b < end; ++b)
        {
          const auto        &cells = blocks[b];
          const unsigned int m     = cells.size();
          for (unsigned int k = 0; k < m; ++k)
            position[cells[k]] = k;
          FullMatrix<double> matrix(3 * m, 3 * m);
          const auto         add = [&](const unsigned int  row,
                               const unsigned int  cell,
                               const Tensor<2, 3> &block,
                               const double        factor) {
            if (position[cell] >= 0)
              for (unsigned int r = 0; r < 3; ++r)
                for (unsigned int c = 0; c < 3; ++c)
                  matrix(3 * row + r, 3 * position[cell] + c) +=
                    factor * block[r][c];
          };
          for (unsigned int row = 0; row < m; ++row)
            {
              const unsigned int i = cells[row];
              for (const unsigned int j : cells)
                {
                  PairIntegrals far = integrate(i, j, 0);
                  if (dirichlet[j])
                    add(row, j, far.g, -1.);
                  for (unsigned int k = 0; k < stencils[j].cells.size(); ++k)
                    {
                      Tensor<2, 3> c;
                      for (unsigned int d = 0; d < 3; ++d)
                        c += stencils[j].weights[k][d] * far.moment[d];
                      if (!dirichlet[stencils[j].cells[k]])
                        add(row, stencils[j].cells[k], c, 1.);
                      far.h -= c;
                    }
                  if (!dirichlet[j])
                    add(row, j, far.h, 1.);
                }
              if (!dirichlet[i])
                add(row, i, diagonal_H[i], 1.);
              for_near_blocks(
                first_row[b - my_blocks.first] + row,
                [&](const unsigned int j, const Tensor<2, 3> &block) {
                  if (!dirichlet[j])
                    add(row, j, block, 1.);
                },
                [&](const unsigned int j, const Tensor<2, 3> &block) {
                  if (dirichlet[j])
                    add(row, j, block, -1.);
                });
            }
          for (const unsigned int i : cells)
            position[i] = -1;
          auto &inverse = block_inverses[b - my_blocks.first];
          inverse.reinit(3 * m, 3 * m);
          inverse = matrix;
          inverse.compute_lu_factorization();
        }
    },
    1);
}


void
KelvinCollocation::precondition(Vector<double>       &dst,
                                const Vector<double> &src) const
{
  dst = 0;
  parallel::apply_to_subranges(
    my_blocks.first,
    my_blocks.second,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int b = begin; b < end; ++b)
        {
          const auto    &cells = blocks[b];
          Vector<double> x(3 * cells.size());
          for (unsigned int k = 0; k < cells.size(); ++k)
            for (unsigned int c = 0; c < 3; ++c)
              x(3 * k + c) = src(3 * cells[k] + c);
          block_inverses[b - my_blocks.first].solve(x);
          for (unsigned int k = 0; k < cells.size(); ++k)
            for (unsigned int c = 0; c < 3; ++c)
              dst(3 * cells[k] + c) = x(3 * k + c);
        }
    },
    4);
  Utilities::MPI::sum(dst, comm, dst);
}
