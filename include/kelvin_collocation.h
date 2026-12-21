#ifndef KELVIN_COLLOCATION_H
#define KELVIN_COLLOCATION_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>

#include <vector>

using namespace dealii;

/**
 * Linear elastostatics of a homogeneous isotropic body by the boundary
 * element method: Somigliana's identity at the boundary,
 *
 *   c_ij u_j(x) + p.v. int T_ij(x, y) u_j(y) dy = int U_ij(x, y) t_j(y) dy,
 *
 * with Kelvin's fundamental solution (r = y - x, r_,i = r_i / r, n the
 * outward normal at y, mu the shear modulus, nu Poisson's ratio)
 *
 *   U_ij = [(3 - 4 nu) delta_ij + r_,i r_,j] / (16 pi mu (1 - nu) r),
 *   T_ij = -[dr/dn ((1 - 2 nu) delta_ij + 3 r_,i r_,j)
 *            - (1 - 2 nu) (r_,i n_j - r_,j n_i)] / (8 pi (1 - nu) r^2),
 *
 * (Brebbia and Dominguez, Boundary Elements, 1992, ch. 6; the report on the
 * screened distance, section 7).
 *
 * The displacement u and the traction t = sigma n are constant on each cell
 * and the identity is collocated at the cell centres, so locally refined
 * meshes need no constraints. A rigid translation (u constant, t = 0)
 * solves the problem exactly, so the diagonal blocks of H, which hold the
 * free term c_ij and the principal value, are minus the sum of the other
 * blocks of their rows. The weakly singular U on a cell's own centre is
 * integrated by Duffy rules on the four triangles with apex there; near
 * cells by subdivided Gauss rules, far ones by low-order Gauss rules, the
 * order chosen by the distance in cell diameters.
 *
 * Each cell has either its displacement (Dirichlet) or its traction
 * prescribed. The matrix of the unknowns, H on the traction cells and -G on
 * the Dirichlet ones, is factorised once by LU, then any number of loads is
 * solved. The matrices are dense: 3 n_cells squared entries, three times.
 */
class KelvinCollocation
{
public:
  /// Geometry of the cells from the mapping; the normals are oriented out
  /// of the closed surface.
  KelvinCollocation(const Triangulation<2, 3> &triangulation,
                    const Mapping<2, 3>       &mapping,
                    const double               young_modulus,
                    const double               poisson_ratio);

  unsigned int
  n_cells() const
  {
    return centres.size();
  }

  const Point<3> &
  centre(const unsigned int i) const
  {
    return centres[i];
  }

  const Tensor<1, 3> &
  normal(const unsigned int i) const
  {
    return normals[i];
  }

  double
  area(const unsigned int i) const
  {
    return areas[i];
  }

  /// Whether the displacement of the cell is prescribed (factorize()).
  bool
  is_dirichlet(const unsigned int i) const
  {
    return dirichlet[i];
  }

  /// The surface gradient of a function at the centre of a cell from its
  /// values at the centres: sum_k weights[k] (f(cells[k]) - f(cell)),
  /// least squares in the tangent plane over the cells around it.
  struct GradientStencil
  {
    std::vector<unsigned int> cells;
    std::vector<Tensor<1, 3>> weights;
  };
  std::vector<GradientStencil>
  gradient_stencils() const;

  /// Assemble H and G, rows in parallel threads.
  ///
  /// With linear_displacements the displacement under T varies linearly on
  /// each cell, u_j + grad u_j . (y - x_j), the surface gradient by least
  /// squares from the centres of the surrounding cells; the unknowns stay
  /// the values at the centres. The terms of T with 1 - 2 nu couple the
  /// normal displacement to the tangential one with a kernel 1/r^2, for
  /// which constant displacements are only first order in the cell size:
  /// they dominate the error of a contact (none at nu = 1/2).
  void
  assemble(const bool linear_displacements = false);

  /// Factorise for the cells whose displacement is prescribed (the others
  /// have their traction prescribed).
  void
  factorize(const std::vector<bool> &dirichlet);

  /// For prescribed values by cell, the displacement on the Dirichlet cells
  /// and the traction on the others, the complementary unknowns: the
  /// traction on the Dirichlet cells, the displacement on the others.
  std::vector<Tensor<1, 3>>
  solve(const std::vector<Tensor<1, 3>> &prescribed) const;

  /// The displacements of the traction cells listed in targets under a unit
  /// traction direction on each of the cells listed in sources (all other
  /// data zero): result[s][k] is the displacement of targets[k] for
  /// sources[s]. One solve with many right-hand sides.
  std::vector<std::vector<Tensor<1, 3>>>
  responses(const std::vector<unsigned int> &sources,
            const std::vector<Tensor<1, 3>> &directions,
            const std::vector<unsigned int> &targets) const;

private:
  double mu, nu;

  std::vector<Point<3>>     centres;
  std::vector<Tensor<1, 3>> normals;
  std::vector<double>       areas;
  std::vector<double>       diameters;

  /// Quadrature points, normals and weights of each cell for the far, the
  /// middle and the near rules, and the Duffy rule about its own centre.
  struct Rule
  {
    std::vector<Point<3>>     points;
    std::vector<Tensor<1, 3>> normals;
    std::vector<double>       weights;
  };
  std::vector<std::array<Rule, 4>> rules;

  FullMatrix<double>       H, G;
  std::vector<bool>        dirichlet;
  LAPACKFullMatrix<double> system;
};

#endif
