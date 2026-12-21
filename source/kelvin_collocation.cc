#include "../include/kelvin_collocation.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/lac/vector.h>

#include <cmath>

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
                                     const double               poisson_ratio)
  : mu(young_modulus / (2 * (1 + poisson_ratio)))
  , nu(poisson_ratio)
{
  AssertThrow(young_modulus > 0 && poisson_ratio > -1 && poisson_ratio < 0.5,
              ExcMessage("Kelvin's solution needs E > 0, -1 < nu < 1/2."));

  const FE_DGQ<2, 3>                           fe(0);
  const std::array<Quadrature<2>, 4>           quadratures{{QGauss<2>(2),
                                                            QGauss<2>(4),
                                                            QIterated<2>(QGauss<1>(4), 4),
                                                            centre_duffy_rule(8)}};
  std::vector<std::unique_ptr<FEValues<2, 3>>> values;
  for (const auto &quadrature : quadratures)
    values.push_back(std::make_unique<FEValues<2, 3>>(mapping,
                                                      fe,
                                                      quadrature,
                                                      update_quadrature_points |
                                                        update_normal_vectors |
                                                        update_JxW_values));
  FEValues<2, 3> at_centre(mapping,
                           fe,
                           Quadrature<2>(Point<2>(0.5, 0.5)),
                           update_quadrature_points | update_normal_vectors);

  for (const auto &cell : triangulation.active_cell_iterators())
    {
      at_centre.reinit(cell);
      centres.push_back(at_centre.quadrature_point(0));
      normals.push_back(at_centre.normal_vector(0));
      diameters.push_back(cell->diameter());
      std::array<Rule, 4> cell_rules;
      for (unsigned int r = 0; r < 4; ++r)
        {
          values[r]->reinit(cell);
          cell_rules[r].points  = values[r]->get_quadrature_points();
          cell_rules[r].normals = values[r]->get_normal_vectors();
          cell_rules[r].weights = values[r]->get_JxW_values();
        }
      double area = 0;
      for (const double w : cell_rules[1].weights)
        area += w;
      areas.push_back(area);
      rules.push_back(std::move(cell_rules));
    }

  // Normals out of the enclosed region: int n . (x - x0) = 3 |Omega| > 0.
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
  if (flux < 0)
    {
      for (auto &n : normals)
        n *= -1;
      for (auto &cell_rules : rules)
        for (auto &rule : cell_rules)
          for (auto &n : rule.normals)
            n *= -1;
    }
}


std::vector<KelvinCollocation::GradientStencil>
KelvinCollocation::gradient_stencils() const
{
  const unsigned int           N = n_cells();
  std::vector<GradientStencil> stencils(N);
  parallel::apply_to_subranges(
    0u,
    N,
    [&](const unsigned int begin, const unsigned int end) {
      for (unsigned int j = begin; j < end; ++j)
        {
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
  H.reinit(3 * N, 3 * N);
  G.reinit(3 * N, 3 * N);

  const double cu = 1. / (16 * numbers::PI * mu * (1 - nu));
  const double ct = 1. / (8 * numbers::PI * (1 - nu));

  const auto rows = [&](const unsigned int begin, const unsigned int end) {
    for (unsigned int i = begin; i < end; ++i)
      {
        const Point<3> &x = centres[i];
        for (unsigned int j = 0; j < N; ++j)
          {
            const double       ratio   = x.distance(centres[j]) / diameters[j];
            const unsigned int r       = j == i      ? 3 :
                                         ratio > 4.0 ? 0 :
                                         ratio > 1.5 ? 1 :
                                                       2;
            const Rule        &rule    = rules[j][r];
            double             h[3][3] = {}, g[3][3] = {};
            // int T_ab (y - x_j), with linear displacements.
            Tensor<1, 3> moment[3][3];
            for (unsigned int q = 0; q < rule.weights.size(); ++q)
              {
                const Tensor<1, 3>  d      = rule.points[q] - x;
                const double        length = d.norm();
                const Tensor<1, 3>  e      = d / length;
                const Tensor<1, 3> &n      = rule.normals[q];
                const double        drdn   = e * n;
                const double        w      = rule.weights[q];
                for (unsigned int a = 0; a < 3; ++a)
                  for (unsigned int b = 0; b < 3; ++b)
                    {
                      const double delta = a == b ? 1. : 0.;
                      g[a][b] +=
                        w * cu / length * ((3 - 4 * nu) * delta + e[a] * e[b]);
                      const double t =
                        -w * ct / (length * length) *
                        (drdn * ((1 - 2 * nu) * delta + 3 * e[a] * e[b]) -
                         (1 - 2 * nu) * (e[a] * n[b] - e[b] * n[a]));
                      if (j != i)
                        h[a][b] += t;
                      // On the cell itself the factor y - x_i leaves a
                      // singularity 1/r, which the Duffy rule takes.
                      if (linear_displacements)
                        moment[a][b] += t * (rule.points[q] - centres[j]);
                    }
              }
            for (unsigned int a = 0; a < 3; ++a)
              for (unsigned int b = 0; b < 3; ++b)
                {
                  G(3 * i + a, 3 * j + b) = g[a][b];
                  H(3 * i + a, 3 * j + b) += h[a][b];
                }
            // The gradient of a constant is zero: the rows keep their sums.
            if (linear_displacements)
              for (unsigned int k = 0; k < stencils[j].cells.size(); ++k)
                for (unsigned int a = 0; a < 3; ++a)
                  for (unsigned int b = 0; b < 3; ++b)
                    {
                      const double c = moment[a][b] * stencils[j].weights[k];
                      H(3 * i + a, 3 * stencils[j].cells[k] + b) += c;
                      H(3 * i + a, 3 * j + b) -= c;
                    }
          }
        // A rigid translation: the rows of H sum to zero.
        for (unsigned int a = 0; a < 3; ++a)
          for (unsigned int b = 0; b < 3; ++b)
            {
              double sum = 0;
              for (unsigned int j = 0; j < N; ++j)
                if (j != i)
                  sum += H(3 * i + a, 3 * j + b);
              H(3 * i + a, 3 * i + b) = -sum;
            }
      }
  };
  parallel::apply_to_subranges(0u, N, rows, 8);
}


void
KelvinCollocation::factorize(const std::vector<bool> &dirichlet_cells)
{
  const unsigned int N = n_cells();
  AssertThrow(dirichlet_cells.size() == N, ExcMessage("One flag per cell."));
  AssertThrow(H.m() == 3 * N, ExcMessage("Assemble before factorising."));
  dirichlet = dirichlet_cells;
  system.reinit(3 * N, 3 * N);
  for (unsigned int row = 0; row < 3 * N; ++row)
    for (unsigned int j = 0; j < N; ++j)
      for (unsigned int b = 0; b < 3; ++b)
        system(row, 3 * j + b) =
          dirichlet[j] ? -G(row, 3 * j + b) : H(row, 3 * j + b);
  system.compute_lu_factorization();
}


std::vector<Tensor<1, 3>>
KelvinCollocation::solve(const std::vector<Tensor<1, 3>> &prescribed) const
{
  const unsigned int N = n_cells();
  AssertThrow(prescribed.size() == N, ExcMessage("One value per cell."));
  Vector<double> known_u(3 * N), known_t(3 * N), rhs(3 * N), work(3 * N);
  for (unsigned int j = 0; j < N; ++j)
    for (unsigned int b = 0; b < 3; ++b)
      (dirichlet[j] ? known_u : known_t)(3 * j + b) = prescribed[j][b];
  G.vmult(rhs, known_t);
  H.vmult(work, known_u);
  rhs -= work;
  system.solve(rhs);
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
  LAPACKFullMatrix<double> rhs(3 * N, sources.size());
  for (unsigned int s = 0; s < sources.size(); ++s)
    for (unsigned int row = 0; row < 3 * N; ++row)
      {
        double value = 0;
        for (unsigned int b = 0; b < 3; ++b)
          value += G(row, 3 * sources[s] + b) * directions[s][b];
        rhs(row, s) = value;
      }
  system.solve(rhs);
  std::vector<std::vector<Tensor<1, 3>>> result(
    sources.size(), std::vector<Tensor<1, 3>>(targets.size()));
  for (unsigned int s = 0; s < sources.size(); ++s)
    for (unsigned int k = 0; k < targets.size(); ++k)
      for (unsigned int b = 0; b < 3; ++b)
        result[s][k][b] = rhs(3 * targets[k] + b, s);
  return result;
}
