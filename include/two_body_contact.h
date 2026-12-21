#ifndef TWO_BODY_CONTACT_H
#define TWO_BODY_CONTACT_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/full_matrix.h>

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
 * jumps, an error of some percent that refinement does not reduce; too few
 * points for W load B unevenly, with the same effect.
 *
 * The gap and the normals come from an ObstacleDistance on the mesh of B:
 * either the screened field, h = d_kappa / a with a the boundary slope at
 * the closest point and n its normalised gradient, or the closest point of
 * the mesh itself. The field is smooth across the edges of the cells and of
 * B, the closest point is exact where B is smooth.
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
    /// Gauss points in each direction of a cell of A for W and P.
    unsigned int transfer_points = 16;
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

  /// C_A and C_B.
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
                  const ObstacleDistance &distance_to_B,
                  const bool              screened_gap);

  void
  assemble_transfer(const Body             &A,
                    const Body             &B,
                    const ObstacleDistance &distance_to_B,
                    const unsigned int      transfer_points);

  void
  assemble_compliances(const Body &A, const Body &B);

  const double              band;
  std::vector<unsigned int> cells_A, cells_B;
  std::vector<double>       h, area;
  std::vector<Tensor<1, 3>> n;
  double                    cell_ratio = 0;
  FullMatrix<double>        W, P, C_A, C_B;
};

#endif
