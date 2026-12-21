// The screened field outside of a closed surface: the flux computed by
// screened_dirichlet_flux() and the field of ObstacleDistance with
// AdditionalData::exterior, against closed forms.
// - A sphere of radius R with phi = 1, on a mesh graded towards a pole:
//   phi = R / r exp(-kappa (r - R)), with the flux -(kappa + 1 / R) along the
//   outward normal. The gap d_kappa over the boundary slope kappa + 1 / R,
//   the slope from the computed flux, is that of a contact with the sphere.
//   The inside of the same mesh, where the flux is kappa coth(kappa R) -
//   1 / R, checks the other sign.
// - A cube, with the field of a source inside of it: the flux jumps at the
//   edges and the trace is not constant.
// Each with the normals of the mesh out of the body and into it.

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/numerics/vector_tools.h>

#include <cmath>

#include "obstacle_distance.h"
#include "screened_dirichlet_flux.h"
#include "tests.h"

namespace
{
  const double kappa = 5.;

  // exp(-kappa (r - 1)) / r, r the distance from the source.
  class Source : public Function<3>
  {
  public:
    Source(const Point<3> &source)
      : source(source)
    {}
    double
    value(const Point<3> &x, const unsigned int = 0) const override
    {
      const double r = x.distance(source);
      return std::exp(-kappa * (r - 1)) / r;
    }
    Tensor<1, 3>
    gradient(const Point<3> &x, const unsigned int = 0) const override
    {
      const Tensor<1, 3> r = x - source;
      return -(kappa + 1 / r.norm()) / r.norm() * value(x) * r;
    }

  private:
    const Point<3> source;
  };


  // The same surface with the normals reversed: the vertices of every cell
  // in the other order.
  void
  reverse(const Triangulation<2, 3> &tria, Triangulation<2, 3> &reversed)
  {
    auto [vertices, cells, subcells] =
      GridTools::get_coarse_mesh_description(tria);
    for (auto &cell : cells)
      std::swap(cell.vertices[1], cell.vertices[2]);
    reversed.create_triangulation(vertices, cells, subcells);
  }


  // The largest error of a computed flux, against the exact one along the
  // normal of the mesh, relative to the largest flux; the average one in the
  // L2 norm.
  template <typename Exact>
  std::pair<double, double>
  flux_error(const Mapping<2, 3>    &mapping,
             const DoFHandler<2, 3> &dof_handler,
             const Vector<double>   &flux,
             const Exact            &exact)
  {
    const QGauss<2>     rule(3);
    FEValues<2, 3>      values(mapping,
                          dof_handler.get_fe(),
                          rule,
                          update_values | update_normal_vectors |
                            update_quadrature_points | update_JxW_values);
    std::vector<double> computed(rule.size());
    double              error = 0, norm = 0, largest = 0, square = 0;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        values.reinit(cell);
        values.get_function_values(flux, computed);
        for (const unsigned int q : values.quadrature_point_indices())
          {
            const double reference =
              exact(values.quadrature_point(q), values.normal_vector(q));
            const double difference = std::abs(computed[q] - reference);
            error                   = std::max(error, difference);
            largest                 = std::max(largest, std::abs(reference));
            square += difference * difference * values.JxW(q);
            norm += reference * reference * values.JxW(q);
          }
      }
    return {error / largest, std::sqrt(square / norm)};
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  initlog();
  deallog << std::setprecision(3);
  const MappingQ<2, 3> mapping(2);

  deallog << "Sphere" << std::endl;
  for (const bool reversed : {false, true})
    for (const auto &[global, levels] :
         std::vector<std::pair<unsigned int, unsigned int>>{{2, 1},
                                                            {2, 3},
                                                            {3, 2}})
      {
        if (reversed && global + levels > 3)
          continue;
        const double        radius = 1.;
        const Point<3>      pole(0., 0., radius);
        Triangulation<2, 3> outward, tria;
        GridGenerator::hyper_sphere(outward, Point<3>(), radius);
        if (reversed)
          reverse(outward, tria);
        else
          tria.copy_triangulation(outward);
        tria.set_all_manifold_ids(0);
        tria.set_manifold(0, SphericalManifold<2, 3>());
        tria.refine_global(global);
        for (unsigned int level = 0; level < levels; ++level)
          {
            for (const auto &cell : tria.active_cell_iterators())
              if (cell->center().distance(pole) < 0.6 * std::pow(0.6, level))
                cell->set_refine_flag();
            tria.execute_coarsening_and_refinement();
          }
        const FE_DGQ<2, 3> fe(1);
        DoFHandler<2, 3>   dof_handler(tria);
        dof_handler.distribute_dofs(fe);
        Vector<double> trace(dof_handler.n_dofs());
        trace = 1;

        const Functions::ConstantFunction<3> one(1.);
        const Vector<double>                 flux =
          screened_dirichlet_flux(mapping, dof_handler, one, kappa, true);
        const double slope = kappa + 1 / radius;
        const auto   outer = flux_error(
          mapping,
          dof_handler,
          flux,
          [&](const Point<3> &x, const Tensor<1, 3> &n) {
            return n * x > 0 ? -slope : slope;
          });
        const auto inner = flux_error(
          mapping,
          dof_handler,
          screened_dirichlet_flux(mapping, dof_handler, one, kappa),
          [&](const Point<3> &x, const Tensor<1, 3> &n) {
            const double q = kappa / std::tanh(kappa * radius) - 1 / radius;
            return n * x > 0 ? q : -q;
          });
        deallog << (reversed ? "  normals inwards, " : "  normals outwards, ")
                << tria.n_active_cells() << " cells: relative error of the "
                << "flux outside "
                << outer.first << " (largest) " << outer.second
                << " (L2), inside " << inner.first << ' ' << inner.second
                << std::endl;

        for (const bool use_fmm : {false, true})
          {
            ObstacleDistance::AdditionalData data;
            data.exterior = true;
            data.use_fmm  = use_fmm;
            // The truncation error is absolute; at the height 1, five times
            // 1 / kappa, phi is 3e-3 and the default order leaves 1e-4 of it.
            data.fmm_order = 14;
            const ObstacleDistance distance(mapping,
                                            dof_handler,
                                            2,
                                            trace,
                                            flux,
                                            kappa,
                                            MPI_COMM_WORLD,
                                            data);
            // Points above and around the pole.
            std::vector<Point<3>> points, feet;
            std::vector<double>   heights;
            for (const double height : {1e-3, 1e-2, 1e-1, 1.})
              for (const double angle : {0.03, 0.17, 2.3})
                {
                  const Point<3> foot(radius * std::sin(angle) * 0.6,
                                      radius * std::sin(angle) * 0.8,
                                      radius * std::cos(angle));
                  feet.push_back(foot);
                  heights.push_back(height);
                  points.push_back((1 + height / radius) * foot);
                }
            const auto values = distance.evaluate(points, true);
            const auto slopes = distance.boundary_slopes(feet);
            double     field = 0, gradient = 0, gap = 0;
            for (unsigned int i = 0; i < points.size(); ++i)
              {
                const double r     = radius + heights[i];
                const double exact = heights[i] + std::log(r / radius) / kappa;
                field = std::max(field, std::abs(values[i].distance - exact));
                gradient =
                  std::max(gradient,
                           (values[i].distance_gradient -
                            (1 + 1 / (kappa * r)) * (points[i] / r))
                             .norm());
                if (heights[i] < 2e-3)
                  gap = std::max(gap,
                                 std::abs(values[i].distance / slopes[i] -
                                          heights[i]));
              }
            deallog << (use_fmm ? "    fmm" : "    direct")
                    << ": error of d_kappa " << field
                    << ", of its gradient " << gradient
                    << ", of the matched gap " << gap
                    << std::endl;
          }
      }

  deallog << "Cube" << std::endl;
  const Source source(Point<3>(0.1, -0.05, 0.2));
  for (const bool reversed : {false, true})
    for (const unsigned int refinement : {2, 3})
      {
        if (reversed && refinement == 3)
          continue;
        Triangulation<3>    volume;
        Triangulation<2, 3> outward, tria;
        GridGenerator::hyper_cube(volume, -0.5, 0.5);
        GridGenerator::extract_boundary_mesh(volume, outward);
        if (reversed)
          reverse(outward, tria);
        else
          tria.copy_triangulation(outward);
        tria.refine_global(refinement);
        const FE_DGQ<2, 3> fe(1);
        DoFHandler<2, 3>   dof_handler(tria);
        dof_handler.distribute_dofs(fe);
        Vector<double> trace(dof_handler.n_dofs());
        VectorTools::interpolate(mapping, dof_handler, source, trace);
        const Vector<double> flux =
          screened_dirichlet_flux(mapping, dof_handler, source, kappa, true);
        const auto error = flux_error(mapping,
                                      dof_handler,
                                      flux,
                                      [&](const Point<3>     &x,
                                          const Tensor<1, 3> &n) {
                                        return source.gradient(x) * n;
                                      });

        ObstacleDistance::AdditionalData data;
        data.exterior = true;
        const ObstacleDistance      distance(mapping,
                                        dof_handler,
                                        1,
                                        trace,
                                        flux,
                                        kappa,
                                        MPI_COMM_WORLD,
                                        data);
        const std::vector<Point<3>> points = {{0.51, 0.13, 0.07},
                                              {0.03, 0.02, 0.6},
                                              {0.51, 0.51, 0.51},
                                              {-0.9, 0.2, 0.1},
                                              {0.52, 0.52, 0.}};
        const auto                  values = distance.evaluate(points);
        double                      field  = 0;
        for (unsigned int i = 0; i < points.size(); ++i)
          field = std::max(field,
                           std::abs(values[i].potential /
                                      source.value(points[i]) -
                                    1));
        deallog << (reversed ? "  normals inwards, " : "  normals outwards, ")
                << tria.n_active_cells() << " cells: relative error of the "
                << "flux " << error.first
                << " (largest) " << error.second
                << " (L2), of phi " << field << std::endl;
      }
}
