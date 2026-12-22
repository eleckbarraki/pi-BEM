#ifndef PRESSURE_RECONSTRUCTION_H
#define PRESSURE_RECONSTRUCTION_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/grid/tria.h>

#include <array>
#include <utility>
#include <vector>

#include "kelvin_collocation.h"

using namespace dealii;

/**
 * Contact pressures that vary within the cells of a surface, from one value
 * at the centre of each.
 *
 * At the edge of the contact of smooth surfaces the pressure goes to zero as
 * the square root of the distance from it: constant pressures and linear ones
 * alike are only first order there. Its square z = p^2 is smooth up to the
 * edge, and the values of z at the centres of the cells in contact are the
 * unknowns here. On each cell
 *
 *   p(y) = sqrt(max(0, z(y))),
 *
 * z(y) a polynomial of degree two in the tangent plane, least squares over
 * the centres in contact within some four cells, through the own value of a
 * cell in contact. The cells out of the contact next to one in it continue
 * that polynomial, so that the edge, where z = 0, crosses the cells. With
 * too few centres around for degree two the polynomial is linear or constant.
 *
 * A pressure is held by its samples: each cell, flat, is divided in
 * subdivisions^2 parts, with a constant pressure on each.
 *
 * Not for pressures that are singular at the edge, as under a flat punch.
 */
class PressureReconstruction
{
public:
  /// On these cells of the mesh of the collocation. The near integrals are
  /// split over its processes.
  PressureReconstruction(const Triangulation<2, 3>       &triangulation,
                         const KelvinCollocation         &kelvin,
                         const std::vector<unsigned int> &cells,
                         const unsigned int               subdivisions);

  unsigned int
  n_cells() const
  {
    return centres.size();
  }

  /// The parts of a cell; the samples of cell j are at j n_parts() + part.
  unsigned int
  n_parts() const
  {
    return parts;
  }

  /// The centres of the parts and their areas, which add up to the area of the
  /// cell.
  Point<3>
  point(const unsigned int cell, const unsigned int part) const
  {
    const Point<2> &y = part_centres[cell * parts + part];
    return centres[cell] + y[0] * axes[cell][0] + y[1] * axes[cell][1];
  }

  double
  part_area(const unsigned int cell, const unsigned int part) const
  {
    return part_areas[cell * parts + part];
  }

  /// The cells in contact, for the calls that follow.
  void
  set_contact(const std::vector<bool> &active);

  /// The samples of the pressure for the values z at the centres in contact,
  /// the others not used.
  void
  evaluate(const std::vector<double> &z, std::vector<double> &samples) const;

  /// Their derivative at z along dz. Where p is small its derivative to z,
  /// 1 / (2 p), is bounded.
  void
  differentiate(const std::vector<double> &z,
                const std::vector<double> &dz,
                std::vector<double>       &samples) const;

  /// Of a cell, the polynomial of the cells around it at its centre and the
  /// norm of its gradient times the size of the cell; minus infinity and zero
  /// away from the contact.
  std::pair<double, double>
  around(const std::vector<double> &z, const unsigned int cell) const;

  /// The means over the cells and the first moments about their centres, the
  /// integrals of p (y - x_j).
  void
  integrate(const std::vector<double> &samples,
            std::vector<double>       &means,
            std::vector<Tensor<1, 3>> &moments) const;

  /// The integrals of (p - mean) / |x_i - y| over the near cells at the
  /// centres of the cells of this process, less those of the first moments
  /// as dipoles, m . (x_i - x_j) / |x_i - x_j|^3; elsewhere zero.
  void
  near_field(const std::vector<double>       &samples,
             const std::vector<double>       &means,
             const std::vector<Tensor<1, 3>> &moments,
             std::vector<double>             &potential) const;

private:
  /// The polynomial about a cell, in the coordinates of its axes over its
  /// size: 1, x, y, x^2, x y, y^2. coefficients[6 k + c] is that of the value
  /// at cells[k] in the coefficient c.
  struct Fit
  {
    std::vector<unsigned int> cells;
    std::vector<double>       coefficients;
  };

  std::array<double, 6>
  polynomial(const Fit &fit, const std::vector<double> &z) const;

  const unsigned int parts;

  std::vector<Point<3>>                    centres;
  std::vector<Tensor<1, 3>>                normals;
  std::vector<std::array<Tensor<1, 3>, 2>> axes;
  /// The square root of the area.
  std::vector<double> sizes;
  /// In the coordinates of the axes of the cell.
  std::vector<Point<2>> part_centres;
  std::vector<double>   part_areas;
  /// The cells around each, itself included, by their distance.
  std::vector<std::vector<unsigned int>> neighbours;

  std::vector<bool> active;
  /// Empty away from the contact.
  std::vector<Fit> fits;

  /// The near cells of the centres of this process, from first_row on:
  /// near_start[i] to near_start[i + 1], each with its cell and the integrals
  /// of 1 / |x_i - y| over its parts.
  unsigned int              first_row = 0;
  std::vector<std::size_t>  near_start;
  std::vector<unsigned int> near_cells;
  std::vector<double>       near_integrals;
};

#endif
