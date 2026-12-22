#ifndef FLAT_POLYGON_H
#define FLAT_POLYGON_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/grid/tria.h>

#include <array>
#include <cmath>
#include <vector>

/// Polygons of a plane, for the cells of a surface projected on one.
namespace FlatPolygon
{
  using namespace dealii;

  using Polygon = std::vector<Point<2>>;

  inline double
  cross(const Tensor<1, 2> &a, const Tensor<1, 2> &b)
  {
    return a[0] * b[1] - a[1] * b[0];
  }

  inline double
  signed_area(const Polygon &polygon)
  {
    double sum = 0;
    for (unsigned int i = 1; i + 1 < polygon.size(); ++i)
      sum += cross(polygon[i] - polygon[0], polygon[i + 1] - polygon[0]) / 2;
    return sum;
  }

  /// The corners of a cell, in the order of a polygon.
  inline std::array<Point<3>, 4>
  corners(const Triangulation<2, 3>::active_cell_iterator &cell)
  {
    return {{cell->vertex(0), cell->vertex(1), cell->vertex(3),
             cell->vertex(2)}};
  }

  /// Axes of the plane of the given normal, the first along the first side
  /// of a cell.
  inline std::array<Tensor<1, 3>, 2>
  tangent_axes(const Triangulation<2, 3>::active_cell_iterator &cell,
               const Tensor<1, 3>                              &normal)
  {
    std::array<Tensor<1, 3>, 2> axes;
    axes[0] = cell->vertex(1) - cell->vertex(0);
    axes[0] -= (axes[0] * normal) * normal;
    axes[0] /= axes[0].norm();
    axes[1] = cross_product_3d(normal, axes[0]);
    return axes;
  }

  /// Points projected on the plane through origin of the given axes.
  inline Polygon
  project(const std::array<Point<3>, 4>     &x,
          const Point<3>                    &origin,
          const std::array<Tensor<1, 3>, 2> &axes)
  {
    Polygon polygon;
    for (const auto &y : x)
      polygon.emplace_back(axes[0] * (y - origin), axes[1] * (y - origin));
    return polygon;
  }

  /// The integral of 1 / |x - y| over a polygon, y in its plane: for each
  /// side, h its distance from x and t the coordinates of its ends along it,
  /// h (asinh(t2 / |h|) - asinh(t1 / |h|)).
  inline double
  inverse_distance_integral(const Polygon &polygon, const Point<2> &x)
  {
    double sum = 0;
    for (unsigned int e = 0; e < polygon.size(); ++e)
      {
        const Tensor<1, 2> a    = polygon[e] - x,
                           b    = polygon[(e + 1) % polygon.size()] - x;
        const double length = (b - a).norm();
        if (length == 0)
          continue;
        const Tensor<1, 2> t = (b - a) / length;
        const double       h = cross(a, t);
        if (std::abs(h) > 1e-12 * length)
          sum += h * (std::asinh((b * t) / std::abs(h)) -
                      std::asinh((a * t) / std::abs(h)));
      }
    return std::abs(sum);
  }
} // namespace FlatPolygon

#endif
