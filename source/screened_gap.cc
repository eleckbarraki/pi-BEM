#include "screened_gap.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/function.h>

#include <deal.II/fe/fe_values.h>

#include <algorithm>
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


  // Whether a value was read outside of the body, given how far from there a
  // point of its surface is. In the body phi is zero up to the error of the
  // integrals, that may be positive: d is finite there, but too large.
  bool
  outside(const ObstacleDistance::Value &value,
          const double                   length,
          const double                   kappa)
  {
    const double slope = value.distance_gradient.norm();
    return std::isfinite(value.distance) && value.distance > 0 &&
           value.distance < 1.5 * length + 2 / kappa && std::isfinite(slope) &&
           slope > 0.1;
  }


  // The body beside a plane: (z - foot) * normal <= 0.
  struct HalfSpace
  {
    Point<3>     foot;
    Tensor<1, 3> normal;
  };


  // The point closest to x of the intersection of half-spaces. That of only
  // some of them is never farther: the farthest over all sets of up to three
  // planes on which x is held. False where x lies in all of them.
  bool
  project(const Point<3>               &x,
          const std::vector<HalfSpace> &spaces,
          Point<3>                     &foot)
  {
    const unsigned int n       = spaces.size();
    double             longest = 0;
    for (unsigned int size = 1; size <= 3; ++size)
      for (unsigned int set = 1; set < (1u << n); ++set)
        {
          std::vector<unsigned int> active;
          for (unsigned int i = 0; i < n; ++i)
            if (set & (1u << i))
              active.push_back(i);
          if (active.size() != size)
            continue;
          // Unused rows are those of the identity.
          Tensor<2, 3> gram = unit_symmetric_tensor<3>();
          Tensor<1, 3> height;
          for (unsigned int a = 0; a < size; ++a)
            {
              const HalfSpace &space = spaces[active[a]];
              height[a]              = (x - space.foot) * space.normal;
              for (unsigned int b = 0; b < size; ++b)
                gram[a][b] = space.normal * spaces[active[b]].normal;
            }
          // Planes almost parallel meet nowhere near.
          if (determinant(gram) < 0.05)
            continue;
          const Tensor<1, 3> force = invert(gram) * height;
          Point<3>           z     = x;
          bool               holds = true;
          for (unsigned int a = 0; a < size; ++a)
            {
              holds = holds && force[a] > 0;
              z -= force[a] * spaces[active[a]].normal;
            }
          if (holds && x.distance(z) > longest)
            {
              foot    = z;
              longest = x.distance(z);
            }
        }
    return longest > 0;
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
  {
    const auto sharp = touch_sharp_edges(triangulation, *mapping);
    std::vector<std::pair<BoundingBox<3>, double>> edges;
    for (const auto &cell : triangulation.active_cell_iterators())
      if (sharp[cell->active_cell_index()])
        edges.emplace_back(cell->bounding_box(),
                           cell->diameter() / std::sqrt(2.));
    edge_tree = pack_rtree(edges);
  }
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
  distance_data.fmm_order = data.evaluation_order;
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


std::vector<ObstacleDistance::Value>
ScreenedGap::read(const std::vector<Point<3>> &x) const
{
  // Few points against all cells take less than the expansions.
  const bool few = x.size() * triangulation.n_active_cells() <
                   1000000 * Utilities::MPI::n_mpi_processes(comm);
  return (few ? *direct : *distance).evaluate(x, true);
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
  // The feet of one Newton step tell the points close to a sharp edge.
  std::vector<bool> at_edge(points.size(), false);
  for (unsigned int step = 0; step < steps && !index.empty(); ++step)
    {
      const auto                values = read(x);
      if (step == 0 && steps > 1)
        {
          for (unsigned int k = 0; k < index.size(); ++k)
            {
              const Tensor<1, 3> &g = values[k].distance_gradient;
              if (outside(values[k], farthest, kappa) &&
                  values[k].distance < farthest)
                {
                  Gap &gap     = gaps[index[k]];
                  gap.foot =
                    x[k] - values[k].distance / g.norm_square() * g;
                  gap.distance = x[k].distance(gap.foot);
                }
            }
          search_edges(points, gaps, at_edge);
        }
      std::vector<unsigned int> next;
      std::vector<Point<3>>     next_x;
      for (unsigned int k = 0; k < index.size(); ++k)
        {
          const unsigned int  i     = index[k];
          if (at_edge[i])
            continue;
          const Tensor<1, 3> &g     = values[k].distance_gradient;
          const double        slope = g.norm();
          Search             &now = trial[i], &old = best[i];
          // Not in the body, nor closer to it than the error of the field.
          const bool valid = outside(values[k],
                                     step == 0 ? farthest :
                                                 x[k].distance(now.foot),
                                     kappa);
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
      if (at_edge[i])
        {
          // Turned away, as in the search.
          if (!facing.empty() && gaps[i].normal * facing[i] > -0.3)
            gaps[i].distance = std::numeric_limits<double>::infinity();
          continue;
        }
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


void
ScreenedGap::search_edges(const std::vector<Point<3>> &points,
                          std::vector<Gap>            &gaps,
                          std::vector<bool>           &found) const
{
  found.assign(points.size(), false);
  if (edge_tree.empty())
    return;
  // The ways from the foot along the surface. In the first pass four, square
  // to each other and bent into the body: at an edge they lead to both
  // faces, at a corner to all three. Then two on each face found, away from
  // the others.
  struct Way
  {
    Tensor<1, 3> direction;
    // From the last reading.
    HalfSpace space;
    // Where the field was last read, outside.
    Point<3> outside;
    bool     valid = true;
    // The feet at one, two and three lengths from the edge.
    std::vector<HalfSpace> feet = {};
  };
  struct Search
  {
    unsigned int            point;
    double                  size, length;
    Point<3>                foot;
    std::vector<Way>        ways;
    std::vector<HalfSpace>  spaces;
    bool                    found = false, done = false;
  };
  std::vector<Search> searches;
  for (unsigned int i = 0; i < points.size(); ++i)
    if (std::isfinite(gaps[i].distance) && gaps[i].distance > 0)
      {
        const auto nearest =
          edge_tree.qbegin(boost::geometry::index::nearest(gaps[i].foot, 1));
        if (nearest == edge_tree.qend())
          continue;
        const double   size = nearest->second;
        BoundingBox<3> around({gaps[i].foot, gaps[i].foot});
        // The cells of an edge beyond reach are not refined.
        around.extend(std::max(std::min(3 * size, reach), gaps[i].distance));
        if (!boost::geometry::intersects(around, nearest->first))
          continue;
        Search search;
        search.point  = i;
        search.size   = size;
        search.length = std::max(3 * size, gaps[i].distance);
        search.foot   = gaps[i].foot;
        searches.push_back(search);
      }

  std::vector<Point<3>> x;
  std::vector<Way *>    ways;
  const double          sharp = std::sqrt(0.75);
  // A Newton step from each of the points x, one for each of the ways; those
  // in the body again from half the way back.
  const auto newton = [&]() {
    for (unsigned int again = 0; again < 4 && !x.empty(); ++again)
      {
        const auto            values = read(x);
        std::vector<Point<3>> next_x;
        std::vector<Way *>    next;
        for (unsigned int k = 0; k < x.size(); ++k)
          {
            const Tensor<1, 3> &g     = values[k].distance_gradient;
            const double        slope = g.norm();
            Way                &way   = *ways[k];
            way.valid =
              outside(values[k], x[k].distance(way.space.foot), kappa);
            if (way.valid)
              {
                way.outside = x[k];
                way.space   = {x[k] - values[k].distance / (slope * slope) * g,
                               g / slope};
              }
            else
              {
                next_x.push_back(way.outside + 0.5 * (x[k] - way.outside));
                next.push_back(&way);
              }
          }
        x    = next_x;
        ways = next;
      }
    x.clear();
    ways.clear();
  };
  // Next to read: over the tangent plane of each way, so many lengths from
  // the foot and so high, or at 0.4 of the present height.
  const auto slide = [&](const double factor, const double height) {
    for (auto &search : searches)
      if (!search.done)
        for (auto &way : search.ways)
          {
            const Tensor<1, 3> &n     = way.space.normal;
            Tensor<1, 3>        along = way.direction;
            along -= (along * n) * n;
            const Point<3> base =
              search.foot - ((search.foot - way.space.foot) * n) * n;
            const double over = height > 0 ? height * search.length :
                                             0.4 * ((way.outside - base) * n);
            x.push_back(base + factor * search.length / along.norm() * along +
                        over * n);
            ways.push_back(&way);
          }
  };

  for (unsigned int pass = 0; pass < 4; ++pass)
    {
      for (auto &search : searches)
        if (!search.done)
          {
            search.ways.clear();
            if (pass == 0)
              {
                Tensor<1, 3> out = points[search.point] - search.foot, first;
                out /= out.norm();
                unsigned int axis = 0;
                for (unsigned int d = 1; d < 3; ++d)
                  if (std::abs(out[d]) < std::abs(out[axis]))
                    axis = d;
                first[axis] = 1;
                first -= (first * out) * out;
                first /= first.norm();
                const Tensor<1, 3> second = cross_product_3d(out, first);
                for (const Tensor<1, 3> &across : {first + second,
                                                   second - first,
                                                   -first - second,
                                                   first - second})
                  {
                    const Tensor<1, 3> side = across / std::sqrt(2.);
                    search.ways.push_back({side - out,
                                           {search.foot, out},
                                           points[search.point]});
                    x.push_back(search.foot +
                                search.length * (2 * side + 0.5 * out));
                  }
              }
            else
              {
                // One plane for each face.
                std::vector<HalfSpace> faces;
                for (const auto &space : search.spaces)
                  if (std::none_of(faces.begin(),
                                   faces.end(),
                                   [&](const HalfSpace &face) {
                                     return space.normal * face.normal > sharp;
                                   }))
                    faces.push_back(space);
                for (const auto &face : faces)
                  {
                    Tensor<1, 3> away;
                    for (const auto &other : faces)
                      away -= other.normal -
                              (other.normal * face.normal) * face.normal;
                    if (!(away.norm() > 1e-3))
                      continue;
                    away /= away.norm();
                    const Tensor<1, 3> side =
                      0.1 * cross_product_3d(face.normal, away);
                    for (const Tensor<1, 3> &along : {away + side, away - side})
                      search.ways.push_back(
                        {along,
                         face,
                         search.foot + search.length * (along + face.normal)});
                  }
              }
            if (pass == 0)
              for (auto &way : search.ways)
                ways.push_back(&way);
          }
      if (pass == 0)
        {
          newton();
          for (unsigned int step = 0; step < 3; ++step)
            {
              slide(2., 0.);
              newton();
            }
        }
      else
        {
          slide(1.5, 0.1);
          newton();
        }
      for (const double factor : {1., 2., 3.})
        {
          slide(factor, pass == 0 ? 0.03 : 0.01);
          newton();
          for (auto &search : searches)
            if (!search.done)
              for (auto &way : search.ways)
                if (way.valid)
                  way.feet.push_back(way.space);
        }

      bool any = false;
      for (auto &search : searches)
        {
          if (search.done)
            continue;
          // The tangent plane at the foot from the parabola through the feet
          // of each way: they are far more exact than the normals.
          search.spaces.clear();
          for (const auto &way : search.ways)
            {
              if (way.feet.size() != 3)
                continue;
              const HalfSpace &a = way.feet[0], &b = way.feet[1],
                              &c     = way.feet[2];
              Tensor<1, 3>     along = c.foot - a.foot;
              along /= along.norm();
              Tensor<1, 3> normal = b.normal - (b.normal * along) * along;
              normal /= normal.norm();
              // By divided differences, from the first foot.
              const double t_a = (a.foot - search.foot) * along,
                           t_b = (b.foot - search.foot) * along,
                           t_c = (c.foot - search.foot) * along,
                           ab  = (b.foot - a.foot) * normal / (t_b - t_a),
                           bc  = (c.foot - b.foot) * normal / (t_c - t_b),
                           abc = (bc - ab) / (t_c - t_a);
              const Point<3> foot =
                a.foot - t_a * along + (abc * t_b - ab) * t_a * normal;
              normal -= (ab - abc * (t_a + t_b)) * along;
              normal /= normal.norm();
              // Otherwise the feet are not of one face.
              if (normal * a.normal > 0.9 && normal * b.normal > 0.9 &&
                  normal * c.normal > 0.9)
                search.spaces.push_back({foot, normal});
            }
          bool edge = false, convex = true;
          for (const auto &a : search.spaces)
            for (const auto &b : search.spaces)
              edge = edge || a.normal * b.normal < sharp;
          // Of an edge into the body the faces rise over each other: the
          // closest point is not there.
          for (const auto &way : search.ways)
            for (const auto &space : search.spaces)
              if (way.valid && way.space.normal * space.normal < sharp &&
                  (way.space.foot - space.foot) * space.normal >
                    0.1 * search.length)
                convex = false;
          Point<3> foot;
          search.found = edge && convex &&
                         project(points[search.point],
                                 search.spaces,
                                 foot);
          search.done = !search.found ||
                        (pass > 0 &&
                         foot.distance(search.foot) < 0.5 * search.size);
          any = any || !search.done;
          if (search.found)
            search.foot = foot;
          search.length = 3 * search.size;
        }
      if (!any)
        break;
    }

  // The field over the foot has the last word: the feet must be on the
  // surface. On a face, two cells or more from the edge, the foot read there
  // is more exact than the plane from farther away; at the edge a Newton step
  // is only too long, up to some two times.
  std::vector<const Search *> last;
  std::vector<double>         heights;
  std::vector<bool>           on_face;
  for (const auto &search : searches)
    if (search.found)
      {
        Tensor<1, 3> out = points[search.point] - search.foot;
        out /= out.norm();
        double from_edge = std::numeric_limits<double>::infinity();
        for (const auto &space : search.spaces)
          if (space.normal * out < sharp)
            from_edge = std::min(from_edge,
                                 (space.foot - search.foot) * space.normal);
        last.push_back(&search);
        on_face.push_back(from_edge > 2 * search.size);
        heights.push_back((on_face.back() ? 0.03 : 2.) * search.size);
        x.push_back(search.foot + heights.back() * out);
      }
  if (x.empty())
    return;
  const auto values = read(x);
  for (unsigned int k = 0; k < x.size(); ++k)
    {
      const Search &search = *last[k];
      if (!outside(values[k], heights[k], kappa))
        continue;
      const Tensor<1, 3> &g = values[k].distance_gradient;
      const Point<3>      read_foot =
        x[k] - values[k].distance / g.norm_square() * g;
      const double step = x[k].distance(read_foot);
      if (on_face[k] ? read_foot.distance(search.foot) > 0.2 * search.size :
                       step < 0.5 * heights[k] || step > 3 * heights[k])
        continue;
      Gap &gap = gaps[search.point];
      gap.foot = on_face[k] ? read_foot : search.foot;
      const Tensor<1, 3> r = points[search.point] - gap.foot;
      gap.distance         = r.norm();
      gap.normal           = r / gap.distance;
      found[search.point]  = true;
    }
}
