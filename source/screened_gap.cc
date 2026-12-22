#include "screened_gap.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/function.h>

#include <deal.II/fe/fe_values.h>

#include <cmath>
#include <limits>

#include "screened_dirichlet_flux.h"

namespace
{
  // Whether each active cell touches a sharp edge of the surface: a vertex
  // where the normals of two cells differ by over 30 degrees.
  std::vector<bool>
  touch_sharp_edges(const Triangulation<2, 3> &tria,
                    const Mapping<2, 3>       &mapping)
  {
    const FE_DGQ<2, 3> fe(0);
    FEValues<2, 3>     values(mapping,
                          fe,
                          Quadrature<2>(std::vector<Point<2>>{
                            {0., 0.}, {1., 0.}, {0., 1.}, {1., 1.}}),
                          update_normal_vectors);
    std::vector<std::vector<Tensor<1, 3>>> normals(tria.n_vertices());
    for (const auto &cell : tria.active_cell_iterators())
      {
        values.reinit(cell);
        for (unsigned int v = 0; v < 4; ++v)
          normals[cell->vertex_index(v)].push_back(values.normal_vector(v));
      }
    std::vector<bool> sharp(tria.n_vertices(), false);
    for (unsigned int v = 0; v < normals.size(); ++v)
      for (const auto &a : normals[v])
        for (const auto &b : normals[v])
          if (a * b < std::sqrt(0.75))
            sharp[v] = true;
    std::vector<bool> touch(tria.n_active_cells(), false);
    for (const auto &cell : tria.active_cell_iterators())
      for (unsigned int v = 0; v < 4; ++v)
        if (sharp[cell->vertex_index(v)])
          touch[cell->active_cell_index()] = true;
    return touch;
  }
} // namespace


ScreenedGap::ScreenedGap(const Triangulation<2, 3>   &body,
                         const unsigned int           mapping_degree,
                         const double                 kappa,
                         const std::vector<Point<3>> &points,
                         const double                 reach,
                         const MPI_Comm               comm,
                         const AdditionalData        &data,
                         const DeformedSurface       *deformed)
  : kappa(kappa)
  , reach(reach)
  , steps(data.steps)
  , mapping(std::make_unique<MappingQ<2, 3>>(mapping_degree))
  , fe(1)
  , dof_handler(triangulation)
{
  AssertThrow(steps > 0, ExcMessage("At least one step."));
  triangulation.copy_triangulation(body);

  // The flux of a cell is felt up to some 1 / kappa beyond the reach.
  const auto tree_of_points = pack_rtree(points);
  for (unsigned int level = 0; level < data.edge_refinements; ++level)
    {
      const auto sharp = touch_sharp_edges(triangulation, *mapping);
      bool       any   = false;
      for (const auto &cell : triangulation.active_cell_iterators())
        if (sharp[cell->active_cell_index()])
          {
            auto box = cell->bounding_box();
            box.extend(reach + 3 / kappa);
            if (tree_of_points.qbegin(
                  boost::geometry::index::intersects(box)) !=
                tree_of_points.qend())
              {
                cell->set_refine_flag();
                any = true;
              }
          }
      if (!any)
        break;
      triangulation.execute_coarsening_and_refinement();
    }
  if (deformed != nullptr)
    {
      auto moved = std::make_unique<MappingQCache<2, 3>>(mapping_degree);
      deformed->move(triangulation, *moved);
      mapping = std::move(moved);
    }
  dof_handler.distribute_dofs(fe);
  std::vector<BoundingBox<3>> boxes;
  for (const auto &cell : triangulation.active_cell_iterators())
    {
      boxes.push_back(cell->bounding_box());
      boxes.back().extend(0.1 * cell->diameter());
    }
  tree = pack_rtree(boxes);
  std::vector<bool> relevant;
  for (auto box : boxes)
    {
      box.extend(reach + 12 / kappa);
      relevant.push_back(
        tree_of_points.qbegin(boost::geometry::index::intersects(box)) !=
        tree_of_points.qend());
    }

  Vector<double> trace(dof_handler.n_dofs());
  trace = 1;
  const Vector<double> flux =
    screened_dirichlet_flux(*mapping,
                            dof_handler,
                            Functions::ConstantFunction<3>(1.),
                            kappa,
                            true,
                            4,
                            comm,
                            data.use_fmm ? &data.fmm : nullptr,
                            &iterations,
                            relevant);
  ObstacleDistance::AdditionalData distance_data;
  distance_data.exterior  = true;
  distance_data.use_fmm   = data.use_fmm;
  distance_data.fmm_order = data.fmm.order;
  distance = std::make_unique<ObstacleDistance>(*mapping,
                                                dof_handler,
                                                mapping_degree,
                                                trace,
                                                flux,
                                                kappa,
                                                comm,
                                                distance_data);
}


std::vector<ScreenedGap::Gap>
ScreenedGap::evaluate(const std::vector<Point<3>> &points) const
{
  std::vector<Gap> gaps(points.size(),
                        {std::numeric_limits<double>::infinity(),
                         Point<3>(),
                         Tensor<1, 3>()});
  // d exceeds the distance by less than some 1 / kappa: farther points have
  // no gap within reach, and phi underflows there.
  const double              farthest = 2 * reach + 1 / kappa;
  std::vector<unsigned int> index;
  std::vector<Point<3>>     x;
  for (unsigned int i = 0; i < points.size(); ++i)
    {
      BoundingBox<3> around({points[i], points[i]});
      around.extend(farthest);
      if (tree.qbegin(boost::geometry::index::intersects(around)) !=
          tree.qend())
        {
          index.push_back(i);
          x.push_back(points[i]);
        }
    }

  for (unsigned int step = 0; step < steps && !index.empty(); ++step)
    {
      const auto                values = distance->evaluate(x, true);
      std::vector<unsigned int> next;
      std::vector<Point<3>>     next_x;
      for (unsigned int k = 0; k < index.size(); ++k)
        {
          const unsigned int  i = index[k];
          const Tensor<1, 3> &g = values[k].distance_gradient;
          Gap                &gap = gaps[i];
          // Farther, or inside, where phi is 0.
          if (step == 0 && !(values[k].distance < farthest))
            continue;
          // Closer to the body than the error of the field: the last foot.
          if (step > 0 && !(values[k].distance > 0 && g.norm() > 0.1))
            continue;
          gap.foot     = x[k] - values[k].distance / g.norm_square() * g;
          gap.normal   = points[i] - gap.foot;
          gap.distance = gap.normal.norm();
          if (gap.distance > 0)
            gap.normal /= gap.distance;
          next.push_back(i);
          next_x.push_back(gap.foot + 0.1 * (points[i] - gap.foot));
        }
      index = next;
      x     = next_x;
    }
  for (auto &gap : gaps)
    if (gap.distance > reach)
      gap.distance = std::numeric_limits<double>::infinity();
  return gaps;
}
