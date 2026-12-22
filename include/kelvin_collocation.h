#ifndef KELVIN_COLLOCATION_H
#define KELVIN_COLLOCATION_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

#include <array>
#include <memory>
#include <vector>

#include "laplace_fmm.h"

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
 * With exterior the body is the unbounded medium around the surface, a
 * cavity: the normals point into the cavity, and as u decays at infinity a
 * translation is no solution of the identity any more, whose rows of H sum
 * to one instead of zero. Nothing needs to be held.
 *
 * Each cell has either its displacement (Dirichlet) or its traction
 * prescribed. The matrix of the unknowns, H on the traction cells and -G on
 * the Dirichlet ones, is factorised once by LU, then any number of loads is
 * solved. The matrices are dense: 3 n_cells squared entries, three times.
 *
 * For large meshes assemble_multipole() replaces them by the fast multipole
 * method, and the LU by GCR. With d = y - x, V[q, m] the Laplace potential
 * of the charges q and the dipoles m, sum q / r - m . d / r^3, and
 * S = (n u^T + u n^T) / 2, both layers have the same form,
 *
 *   int U t = cu [(3 - 4 nu) V_i + d_i V_4 - x_j d_i V_j],
 *     V_j = V[t_j, 0],       V_4 = V[y . t, 0],
 *   int T u = ct [(3 - 4 nu) V_i + d_i V_4 - x_j d_i V_j],
 *     V_j = V[0, S_j],       V_4 = V[(1 - 2 nu) n . u, S y],
 *
 * cu, ct the factors of U and T above, d_i the derivatives in x: G t - H u
 * takes four potentials with their gradients in one evaluation. All cells
 * enter with the far quadrature rule; the difference of the near ones is
 * a sparse matrix, so that the operator is the dense one up to the
 * truncation of the expansions.
 *
 * Every process holds the mesh and the vectors by cell, and all calls that
 * assemble, factorise or solve are collective. The rows, the near
 * corrections, the blocks of the preconditioner and the loads of
 * responses() are dealt out to the processes, by compact groups of cells;
 * the multipole method splits its own work. Of the dense matrices every
 * process holds its rows; their LU is on process 0 alone, for small meshes.
 */
class KelvinCollocation
{
public:
  /// Geometry of the cells from the mapping; the normals are oriented out
  /// of the body, the region in the closed surface or, exterior, the rest of
  /// the space. The triangulation and the mapping must live as
  /// long as the object.
  KelvinCollocation(const Triangulation<2, 3> &triangulation,
                    const Mapping<2, 3>       &mapping,
                    const double               young_modulus,
                    const double               poisson_ratio,
                    const MPI_Comm             comm     = MPI_COMM_WORLD,
                    const bool                 exterior = false);

  bool
  is_exterior() const
  {
    return exterior;
  }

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

  MPI_Comm
  communicator() const
  {
    return comm;
  }

  /// c of the normal displacement c int p / |x - y| dy of a half-space of
  /// the material under a pressure p, (1 - nu^2) / (pi E).
  double
  half_space_compliance() const
  {
    return (1 - nu) / (2 * numbers::PI * mu);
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

  struct MultipoleData
  {
    /// Of the expansions of LaplaceFMM. With 10 their truncation changes the
    /// peak pressure of a sphere on a block by 5e-4, with 13 by some 1e-5.
    unsigned int order               = 13;
    double       theta               = 0.5;
    unsigned int max_points_per_leaf = 100;
    /// Reduction of the residual by the iterations.
    double tolerance = 1e-8;
    /// The largest number of directions kept from one solution for the next
    /// ones, 48 bytes each per cell.
    unsigned int recycled = 200;
  };

  /// In place of assemble(), for large meshes: memory and time of an
  /// application proportional to the number of cells. The same class then
  /// solves by iterations; responses() takes one solve per source.
  void
  assemble_multipole(const bool           linear_displacements,
                     const MultipoleData &data);

  /// Whether assemble_multipole() was used.
  bool
  is_multipole() const
  {
    return fmm != nullptr;
  }

  /// G t - H u for displacements and tractions by cell.
  std::vector<Tensor<1, 3>>
  residual(const std::vector<Tensor<1, 3>> &u,
           const std::vector<Tensor<1, 3>> &t) const;

  /// The iterations of the last solve() with the multipole method.
  unsigned int
  last_iterations() const
  {
    return iterations;
  }

  /// Factorise for the cells whose displacement is prescribed (the others
  /// have their traction prescribed).
  void
  factorize(const std::vector<bool> &dirichlet);

  /// For prescribed values by cell, the displacement on the Dirichlet cells
  /// and the traction on the others, the complementary unknowns: the
  /// traction on the Dirichlet cells, the displacement on the others.
  std::vector<Tensor<1, 3>>
  solve(const std::vector<Tensor<1, 3>> &prescribed) const;

  /// The same from an initial guess of the unknowns and up to a tolerance,
  /// 0 for that of MultipoleData; only the multipole method uses them.
  std::vector<Tensor<1, 3>>
  solve(const std::vector<Tensor<1, 3>> &prescribed,
        const std::vector<Tensor<1, 3>> &guess,
        const double                     tolerance = 0) const;

  /// The displacements of the traction cells listed in targets under a unit
  /// traction direction on each of the cells listed in sources (all other
  /// data zero): result[s][k] is the displacement of targets[k] for
  /// sources[s]. One solve with many right-hand sides.
  std::vector<std::vector<Tensor<1, 3>>>
  responses(const std::vector<unsigned int> &sources,
            const std::vector<Tensor<1, 3>> &directions,
            const std::vector<unsigned int> &targets) const;

private:
  /// The largest number of cells of a block of the preconditioner.
  static constexpr unsigned int block_size = 48;

  const Triangulation<2, 3> &triangulation;
  const Mapping<2, 3>       &mapping;
  const MPI_Comm             comm;
  double                     mu, nu;
  const bool                 exterior;
  /// Whether the normals of the mapping point into the body.
  bool inward = false;

  std::vector<Triangulation<2, 3>::active_cell_iterator> cells;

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

  /// The integrals over cell j from the centre of cell i with one of its
  /// rules: h of T, g of U, moment of T (y - x_j).
  struct PairIntegrals
  {
    Tensor<2, 3>                h, g;
    std::array<Tensor<2, 3>, 3> moment;
  };
  PairIntegrals
  integrate(const unsigned int i,
            const unsigned int j,
            const unsigned int rule) const;

  /// The rule for cell j from the centre of cell i, 0 for a far one.
  unsigned int
  rule_of(const unsigned int i, const unsigned int j) const;

  /// Compute the rules 1 to 3 of the cells near to those of the given rows,
  /// some 30 kB per cell; returns these cells.
  std::vector<unsigned int>
  compute_near_rules(const std::vector<unsigned int> &rows);

  /// Free the rules 1 to 3 of these cells.
  void
  clear_near_rules(const std::vector<unsigned int> &cells);

  /// Call add_H(j, block) and add_G(j, block) for the near corrections of
  /// the cell my_rows[row].
  template <typename AddH, typename AddG>
  void
  for_near_blocks(const unsigned int row,
                  const AddH        &add_H,
                  const AddG        &add_G) const;

  /// Deal the cells out in compact blocks (blocks, my_blocks, my_rows).
  void
  distribute_cells();

  /// Sum a field by cell over the processes.
  void
  sum(std::vector<Tensor<1, 3>> &values) const;

  /// The inverses of the diagonal blocks of the multipole system.
  void
  build_preconditioner();

  void
  precondition(Vector<double> &dst, const Vector<double> &src) const;

  /// The multipole method: the quadrature points of the far rule, four per
  /// cell, then the centres, the targets.
  std::unique_ptr<LaplaceFMM>  fmm;
  MultipoleData                multipole;
  Point<3>                     origin;
  std::vector<GradientStencil> stencils;
  /// The near corrections of the rows of this process, by groups of
  /// near_rows consecutive ones of my_rows: from start[r] to start[r + 1] the
  /// columns of row r and their blocks, nine numbers for H and, symmetric,
  /// six for G. In single precision: they correct the multipole method,
  /// whose truncation is larger. The diagonal of H is apart.
  struct NearBlocks
  {
    std::vector<unsigned int>         start_H, start_G, columns_H, columns_G;
    std::vector<std::array<float, 9>> H;
    std::vector<std::array<float, 6>> G;
  };
  static constexpr unsigned int near_rows = 256;
  std::vector<NearBlocks>       near;
  std::vector<Tensor<2, 3>> diagonal_H;
  /// Compact blocks of cells, all of them, the range of this process and the
  /// cells in it; the inverses are those of this process.
  std::vector<std::vector<unsigned int>> blocks;
  std::pair<unsigned int, unsigned int>  my_blocks;
  std::vector<unsigned int>              my_rows;
  std::vector<LAPACKFullMatrix<double>>  block_inverses;
  mutable unsigned int                   iterations = 0;
  /// Of the last solutions, directions of the unknowns and their images by the
  /// matrix, orthonormal; the rows of this process, three for each cell.
  mutable std::vector<std::vector<double>> krylov_directions, krylov_images;

  /// The rows of the cells of a process, three for each.
  std::vector<unsigned int>
  rows_of(const unsigned int process) const;

  /// The rows of my_rows, in their order.
  FullMatrix<double>       H, G;
  std::vector<bool>        dirichlet;
  /// On process 0.
  LAPACKFullMatrix<double> system;
};

#endif
