#ifndef HALF_SPACE_CONTACT_H
#define HALF_SPACE_CONTACT_H

#include <array>
#include <functional>
#include <vector>

/**
 * Frictionless contact of an elastic body with a rigid obstacle, the body
 * taken near the contact as an elastic half-space.
 *
 * The contact plane, tangent to the body at its point closest to the
 * obstacle, carries a square grid of n x n cells of side h centred on that
 * point, each with a uniform pressure p_j. The normal displacement of the
 * surface of a half-space under them is, at the centre of cell i (Love,
 * 1929; Johnson, Contact Mechanics, 3.25),
 *
 *   w_i = sum_j C_ij p_j,   C_ij = 1 / (pi E*) int_cell_j dA / |x_i - xi|,
 *
 * E* = E / (1 - nu^2), the integral of 1/r over a rectangle in closed form.
 * With h_i the gap of the undeformed surfaces at cell i, rigid approach
 * included (negative where they overlap), the gap after the deformation is
 * g = h + C p, and the Signorini conditions
 *
 *   p >= 0,   g >= 0,   p g = 0
 *
 * are the conditions of the minimum of 1/2 p.C p + h.p over p >= 0; C is
 * symmetric positive definite. They are solved by an active set: the
 * pressures of the active cells from C_AA p_A = -h_A, cells with negative
 * pressure dropped and cells with negative gap added, until neither is
 * left. The coefficients depend only on the offset of the cells, so they
 * are computed once for the (2n - 1)^2 offsets.
 */
class HalfSpaceContact
{
public:
  HalfSpaceContact(const unsigned int n,
                   const double       half_width,
                   const double       effective_modulus);

  /// The centre of cell (i, j), index i + n j, in the coordinates of the
  /// contact plane.
  std::array<double, 2>
  centre(const unsigned int index) const;

  unsigned int
  n_cells() const
  {
    return n * n;
  }

  double
  cell_area() const
  {
    return h * h;
  }

  struct Solution
  {
    std::vector<double> pressure;
    /// g = h + C p
    std::vector<double> gap;
    /// sum of p_j h^2
    double force = 0;
    /// area of the cells with positive pressure
    double contact_area = 0;
    /// largest pressure
    double       peak_pressure = 0;
    unsigned int active_cells  = 0;
    unsigned int iterations    = 0;
    bool         converged     = false;
  };

  /// The contact pressures for the undeformed gaps h at the cell centres.
  Solution
  solve(const std::vector<double> &h) const;

  /// The integral of 1 / sqrt(x^2 + y^2) over [x1, x2] x [y1, y2].
  static double
  rectangle_integral(const double x1,
                     const double x2,
                     const double y1,
                     const double y2);

private:
  /// C between cells whose offset is (di, dj), at (di + n - 1) + (2n - 1)
  /// (dj + n - 1).
  double
  coefficient(const unsigned int i, const unsigned int j) const;

  const unsigned int  n;
  const double        half_width;
  const double        h;
  const double        modulus;
  std::vector<double> by_offset;
};

/**
 * The Signorini conditions p >= 0, g = gap0 + C p >= 0, p g = 0 for any
 * compliance C (coefficient(i, j): the gap change at i under a unit pressure
 * on j), by the active set of HalfSpaceContact::solve(). A symmetric C is
 * factorised by Cholesky, any other by LU (a collocation compliance is close
 * to symmetric but not exactly). The force and the contact area sum the
 * pressures and the areas of the cells. The iteration starts from the cells
 * of start, by default those with a negative gap0.
 */
HalfSpaceContact::Solution
solve_signorini(
  const std::function<double(unsigned int, unsigned int)> &coefficient,
  const std::vector<double>                               &gap0,
  const std::vector<double>                               &area,
  const bool                                               symmetric,
  const std::vector<bool>                                 &start = {});

/**
 * The same without the matrix: product(y, x) gives y = C x, and the active
 * pressures come from GMRES, preconditioned by the diagonal of C, to a
 * relative residual tolerance, starting from the given pressures and the
 * cells where they are positive. With a product over several processes the
 * call is collective.
 */
HalfSpaceContact::Solution
solve_signorini(
  const std::function<void(std::vector<double> &, const std::vector<double> &)>
                            &product,
  const std::vector<double> &diagonal,
  const std::vector<double> &gap0,
  const std::vector<double> &area,
  const std::vector<double> &initial_pressure,
  const double               tolerance);

#endif
