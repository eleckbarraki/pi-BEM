#ifndef TWO_BODY_CONTACT_H
#define TWO_BODY_CONTACT_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/full_matrix.h>

#include <memory>
#include <utility>
#include <vector>

#include "half_space_contact.h"
#include "kelvin_collocation.h"
#include "obstacle_distance.h"

using namespace dealii;

/**
 * Frictionless contact of two elastic bodies in small displacements, on any
 * two surface meshes, which need not match.
 *
 * Body A carries the pressures p, constant on its cells. With h_i the gap
 * between the undeformed bodies at the centre x_i of cell i of A, n_i the
 * normal there, from B to A, and t the rigid approach of A, the linearised
 * gap is
 *
 *   g_i = h_i + n_i . (t + u_A(x_i)) - n_i . (Pi u_B)_i,
 *   p_i >= 0, g_i >= 0, p_i g_i = 0.
 *
 * W_il is the area of cell i of A whose closest points lie on cell l of B:
 * the load p_i W_il n_i goes to cell l with the opposite sign, which keeps
 * the total force. (Pi u_B)_i is the mean over cell i of u_B, linear on
 * each cell of B: sum_l P_il u_B,l / |A_i|, P_il being W_il plus the terms
 * of the gradients (KelvinCollocation::gradient_stencils). So the contact is
 * the one-body problem of solve_signorini with the compliance C_A + C_B,
 *
 *   (C_B)_ij = sum_lm (P_il / |A_i|) n_i . R_lm n_j (W_jm / |B_m|),
 *
 * R_lm the displacement of cell l of B under a unit traction on cell m.
 * With u_B constant on its cells (P = W) the pressures would make up its
 * jumps, an error of some percent that refinement does not reduce. The
 * integrals run over the intersections of the cells, so that a uniform
 * pressure loads B uniformly: Gauss points on the whole cell of A share
 * the load unevenly between the cells of B, with the same effect (the
 * patch test, tests/two_body_patch).
 *
 * The gap and the normals come from an ObstacleDistance on the mesh of B:
 * either the screened field, h = d_kappa / a with a the boundary slope at
 * the closest point and n its normalised gradient, or the closest point of
 * the mesh itself. The field is smooth across the edges of the cells, the
 * closest point is exact where B is smooth. At the sharp edges of B the
 * flux of the field is singular and the gap from it wrong by tens of
 * percent on the first cells: there the closest point takes its place.
 *
 * With a body whose KelvinCollocation uses the multipole method, or with
 * AdditionalData::iterative, C = C_A + C_B is not formed: a product with
 * the pressures is a solution of each body. With C_0 the compliance of two
 * half-spaces on the same cells and with the same transfer, which contains
 * the local, stiff part of C, the pressures are the limit of
 *
 *   p_(k+1) = the contact with C_0 and the gaps h + n . t + (C - C_0) p_k,
 *
 * a few steps, since C - C_0 is smooth. C_0 is not formed either: point
 * loads by the multipole method, with a sparse matrix for the near cells.
 * Memory and time then grow in proportion to the cells.
 *
 * The search of the candidates, the transfer, the compliances and the
 * solutions of the bodies are split over the processes of the
 * KelvinCollocation of A, and the calls are collective; every process has
 * all the results.
 *
 * Two rules for the accuracy. The pressures belong on the more compliant
 * body: on a much stiffer one they oscillate. And B must be at least as
 * fine as A in the contact, or the pressures of the smaller cells of A
 * oscillate on those of B (largest_cell_ratio()).
 */
class TwoBodyContact
{
public:
  /// A body: its KelvinCollocation, factorised, and the mesh and mapping
  /// that built it.
  struct Body
  {
    const Triangulation<2, 3> &triangulation;
    const Mapping<2, 3>       &mapping;
    const KelvinCollocation   &kelvin;
  };

  struct AdditionalData
  {
    /// The gap and the normals from the screened field, or from the closest
    /// point of the mesh of B.
    bool screened_gap = true;
    /// The layers of cells of B along its sharp edges where the closest
    /// point replaces the screened field.
    unsigned int edge_layers = 2;
    /// Gauss points in each direction of a cell of A for its part beyond
    /// the edges of B, whose load goes to the closest cell.
    unsigned int transfer_points = 16;
    /// Solve by iterations without C_A and C_B; always with multipoles.
    bool iterative = false;
    /// Of the iterations, the relative change of the pressures.
    double tolerance = 1e-6;
  };

  /// The contact between the cells of A with a prescribed traction whose
  /// gap is below band and B, whose mesh distance_to_B was built on. The
  /// band must exceed the approaches to solve for; the compliances grow
  /// with its square. Collective, for the evaluation of distance_to_B.
  TwoBodyContact(const Body             &A,
                 const Body             &B,
                 const ObstacleDistance &distance_to_B,
                 const double            band,
                 const AdditionalData   &data);

  struct Solution : public HalfSpaceContact::Solution
  {
    /// The force of B on A, sum_i p_i |A_i| n_i.
    Tensor<1, 3> resultant;
  };

  /// The contact after the rigid approach of A, the translation of its
  /// prescribed part, B held on its own.
  Solution
  solve(const Tensor<1, 3> &approach) const;

  /// The candidate cells of A, as indices of its KelvinCollocation; the
  /// pressures and the gaps of a Solution, and the arrays below, follow
  /// them.
  const std::vector<unsigned int> &
  candidates() const
  {
    return cells_A;
  }

  /// The cells of B that take part: those with a load or in the stencil of
  /// one.
  const std::vector<unsigned int> &
  opposite_cells() const
  {
    return cells_B;
  }

  /// The undeformed gaps h and the normals n.
  const std::vector<double> &
  gaps() const
  {
    return h;
  }

  const std::vector<Tensor<1, 3>> &
  normals() const
  {
    return n;
  }

  const std::vector<double> &
  areas() const
  {
    return area;
  }

  /// C_A and C_B, empty if the contact is solved by iterations.
  const FullMatrix<double> &
  compliance_A() const
  {
    return C_A;
  }

  const FullMatrix<double> &
  compliance_B() const
  {
    return C_B;
  }

  /// The largest ratio of the diameter of a cell of B to that of a
  /// candidate of A that loads it: at most about one for pressures free of
  /// oscillations.
  double
  largest_cell_ratio() const
  {
    return cell_ratio;
  }

private:
  void
  find_candidates(const Body             &A,
                  const Body             &B,
                  const ObstacleDistance &distance_to_B,
                  const AdditionalData   &data);

  void
  assemble_transfer(const Body             &A,
                    const Body             &B,
                    const ObstacleDistance &distance_to_B,
                    const unsigned int      transfer_points);

  void
  assemble_compliances(const Body &A, const Body &B);

  /// The sparse part of C_0 and its multipole method.
  void
  assemble_half_space_compliance(const Body &A, const Body &B);

  /// The product with C_0.
  void
  apply_half_space_compliance(std::vector<double>       &gap,
                              const std::vector<double> &pressure) const;

  Solution
  solve_iteratively(const std::vector<double> &gap0) const;

  /// Rows of a sparse matrix from the candidates of A to the cells of B.
  using Rows = std::vector<std::vector<std::pair<unsigned int, double>>>;

  const KelvinCollocation  &kelvin_A, &kelvin_B;
  const MPI_Comm            comm;
  const double              tolerance;
  const double              band;
  std::vector<unsigned int> cells_A, cells_B;
  std::vector<double>       h, area;
  std::vector<Tensor<1, 3>> n;
  double                    cell_ratio = 0;
  Rows                      W, P;
  bool                      iterative;
  FullMatrix<double>        C_A, C_B;

  /// C_0: the loads p_j times these, at the centres of the cells, through
  /// their potential, the differences of the near cells in the rows of this
  /// process, and the diagonal.
  std::unique_ptr<LaplaceFMM> fmm;
  std::vector<double>         point_loads, diagonal;
  Rows                        near_rows;
};

#endif
