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
  , comm(comm)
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
                            !data.interior,
                            4,
                            comm,
                            data.use_fmm ? &data.fmm : nullptr,
                            &iterations,
                            relevant);
  ObstacleDistance::AdditionalData distance_data;
  distance_data.exterior  = !data.interior;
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
  distance_data.use_fmm = false;
  direct   = std::make_unique<ObstacleDistance>(*mapping,
                                                dof_handler,
                                                mapping_degree,
                                                trace,
                                                flux,
                                                kappa,
                                                comm,
                                                distance_data);
}


std::vector<ScreenedGap::Gap>
ScreenedGap::evaluate(const std::vector<Point<3>>     &points,
                      const std::vector<Tensor<1, 3>> &facing) const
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

  // The search from each point: a foot, with the normal measured close to
  // it, and one on trial.
  struct Search
  {
    Point<3>     foot;
    Tensor<1, 3> normal;
    double       distance = std::numeric_limits<double>::infinity();
    // The height over the foot of the last Newton step, the length of the
    // way along the surface on trial, 0 before the first, and the part of
    // the whole way that it is.
    double height = 0, way = 0, part = 1;
    // Where the field was last read, outside; the factor of the next height,
    // and whether nothing was read yet on this way.
    Point<3> outside;
    double   closer = 0.1;
    bool     start  = true;
  };
  const double        tolerance = 3e-4;
  std::vector<Search> best(points.size()), trial(points.size());
  for (unsigned int step = 0; step < steps && !index.empty(); ++step)
    {
      // Few points against all cells take less than the expansions.
      const bool few = x.size() * triangulation.n_active_cells() <
                       1000000 * Utilities::MPI::n_mpi_processes(comm);
      const auto values = (few ? *direct : *distance).evaluate(x, true);
      std::vector<unsigned int> next;
      std::vector<Point<3>>     next_x;
      for (unsigned int k = 0; k < index.size(); ++k)
        {
          const unsigned int  i     = index[k];
          const Tensor<1, 3> &g     = values[k].distance_gradient;
          const double        slope = g.norm();
          Search             &now = trial[i], &old = best[i];
          // Not in the body, nor closer to it than the error of the field.
          const bool valid = std::isfinite(values[k].distance) &&
                             values[k].distance > 0 && std::isfinite(slope) &&
                             slope > 0.1;
          if (step == 0 && !(valid && values[k].distance < farthest))
            continue;
          double moved = 0;
          if (valid)
            {
              const Point<3> foot =
                x[k] - values[k].distance / (slope * slope) * g;
              moved        = step == 0 ? foot.distance(x[k]) :
                                         foot.distance(now.foot);
              now.foot     = foot;
              now.normal   = g / slope;
              now.distance = points[i].distance(foot);
              now.outside  = x[k];
              now.start    = false;
            }
          else if (!now.start && now.height > 1e-3 * now.distance)
            {
              // Beyond an edge d grows like a power of the distance from it
              // smaller than one, and the Newton step leads into the body:
              // half the way back.
              next_x.push_back(now.outside + 0.5 * (x[k] - now.outside));
              next.push_back(i);
              now.height = next_x.back().distance(now.foot);
              now.closer = 0.5;
              continue;
            }
          const double scale = now.distance;
          if (!(scale > 0))
            {
              old = now;
              continue;
            }
          // Again from closer to the foot, until it stays.
          const double lowest = 1e-3 * scale;
          if (valid && moved > 0.1 * std::max(now.way, tolerance * scale) &&
              (step == 0 || now.height > 1.001 * lowest))
            {
              now.height =
                std::max(lowest,
                         now.closer * (step == 0 ? scale : now.height));
              next.push_back(i);
              next_x.push_back(now.foot + now.height * now.normal);
              continue;
            }
          // A way that does not lead closer was too long.
          if (now.way == 0 || (valid && now.distance < old.distance))
            {
              now.part = std::min(1., 2 * now.part);
              old      = now;
            }
          else
            old.part = 0.25 * now.part;
          const Tensor<1, 3> r     = points[i] - old.foot;
          // Too far, or the face there is turned away: not wanted.
          if (old.distance > 1.5 * reach ||
              (!facing.empty() && r * facing[i] > -0.3 * old.distance))
            {
              old.distance = std::numeric_limits<double>::infinity();
              now          = old;
              continue;
            }
          const Tensor<1, 3> along = r - (r * old.normal) * old.normal;
          now                      = old;
          now.way                  = old.part * along.norm();
          if (now.way < tolerance * old.distance)
            continue;
          now.height = std::max(0.1 * now.way, 1e-3 * old.distance);
          now.foot += old.part * along;
          now.start = true;
          next.push_back(i);
          next_x.push_back(now.foot + now.height * old.normal);
        }
      index = next;
      x     = next_x;
    }
  for (unsigned int i = 0; i < points.size(); ++i)
    {
      const Search &found =
        std::isfinite(best[i].distance) ? best[i] : trial[i];
      gaps[i].foot     = found.foot;
      gaps[i].distance = found.distance;
      if (found.distance > 0 && std::isfinite(found.distance))
        gaps[i].normal = (points[i] - found.foot) / found.distance;
      else
        gaps[i].normal = found.normal;
    }
  for (auto &gap : gaps)
    if (gap.distance > reach)
      gap.distance = std::numeric_limits<double>::infinity();
  return gaps;
}
