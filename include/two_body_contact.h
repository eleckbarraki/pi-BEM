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

#include "deformed_surface.h"
#include "half_space_contact.h"
#include "kelvin_collocation.h"
#include "obstacle_distance.h"
#include "pressure_reconstruction.h"
#include "screened_gap.h"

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
 * The gap and the normals come from the screened field around B
 * (ScreenedGap), which is computed here, and so do the candidates: the cells
 * of A whose gap is below the band. With kappa = 0 they come from the closest
 * points of the mesh of B instead, exact but a search: a reference for the
 * field. The transfer between the two meshes is geometrical in both cases.
 *
 * B may be the medium around a cavity that holds A (KelvinCollocation,
 * exterior): the field is then that inside the cavity.
 *
 * With a body whose KelvinCollocation uses the multipole method, or with
 * AdditionalData::iterative, C = C_A + C_B is not formed: a product with
 * the pressures is a solution of each body. C_0 is the compliance of two
 * half-spaces on the same cells and with the same transfer, which contains
 * the local, stiff part of C; C - C_0 is smooth and needs few directions.
 * Each step solves the contact with
 *
 *   C_k = C_0 + sum_j e_j (q_j, .),  e_j = (C - C_0) q_j,
 *
 * q_j orthonormal, equal to C on the pressures met so far, and adds as q_k
 * the part of its pressures outside of their span, until there is none. The
 * directions serve the next approaches too. C_0 is not formed either: point
 * loads by the multipole method, with a sparse matrix for the near cells.
 * Memory and time then grow in proportion to the cells.
 *
 * With AdditionalData::reconstruct_pressures the pressures vary within the
 * cells, as the square root of polynomials (PressureReconstruction), for
 * smooth surfaces in contact: constant ones are first order at the edge of the
 * contact. The bodies still see the means of the pressures over the cells,
 * pbar; what the variation adds is local, and that of two half-spaces,
 *
 *   g = h + n . t + C pbar + K p - C_0 pbar,
 *
 * K p the displacements of two half-spaces at the centres under the varying
 * pressures. It also takes the errors of the transfer to B out of the near
 * part of C, the loads constant on the cells of B and the mean of u_B over a
 * cell of A. The conditions are g = 0 at the centres in contact, by Newton's
 * method for the squares of the pressures there. The pressures are then so
 * accurate that the linearisation shows: about surfaces a gap h apart the
 * curvature of B is that at the distance h, an error of some h / R.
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
    /// The surface moved by the displacements about which the contact is
    /// linearised, or null for the undeformed one (DeformedContact).
    const DeformedSurface *deformed = nullptr;
  };

  struct AdditionalData
  {
    /// The field for the gap.
    ScreenedGap::AdditionalData field;
    /// Gauss points in each direction of a cell of A for its part beyond
    /// the edges of B, whose load goes to the closest cell.
    unsigned int transfer_points = 16;
    /// Solve by iterations without C_A and C_B; always with multipoles.
    bool iterative = false;
    /// Of the iterations, the part of the pressures whose displacements are
    /// not computed yet, relative; the truncation of the expansions of
    /// KelvinCollocation changes them by some 1e-4.
    double tolerance = 1e-5;
    /// Pressures that vary within the cells, not for those that are
    /// singular at the edge of the contact: A and B smooth there.
    bool reconstruct_pressures = false;
    /// The parts of a cell for them, in each direction.
    unsigned int pressure_subdivisions = 8;
  };

  /// The contact between the cells of A with a prescribed traction whose
  /// gap is below band and B, with the screening kappa of the field, or 0 for
  /// the closest points. The band must exceed the approaches to solve for;
  /// the compliances grow with its square. Collective.
  TwoBodyContact(const Body           &A,
                 const Body           &B,
                 const double          kappa,
                 const double          band,
                 const AdditionalData &data);

  struct Solution : public HalfSpaceContact::Solution
  {
    /// The force of B on A, sum_i p_i |A_i| n_i.
    Tensor<1, 3> resultant;
    /// With reconstruct_pressures, whose pressure above is the mean over
    /// each cell: the pressure at its centre, and on its parts (samples()).
    /// Empty where the pressures stay constant, in a contact of fewer than
    /// nine cells.
    std::vector<double> centre_pressure, sample_pressure;
  };

  /// The contact after the rigid approach of A, the translation of its
  /// prescribed part, B held on its own. By iterations, each solution starts
  /// from what the last ones learnt: a sequence of approaches costs little
  /// more than one.
  Solution
  solve(const Tensor<1, 3> &approach) const;

  /// The pressure of a solution over the cells, a small part of a cell
  /// each.
  struct Sample
  {
    Point<3>     point;
    double       area;
    unsigned int candidate;
    double       pressure;
  };

  /// Only with reconstruct_pressures, but also of the solution of another
  /// contact with the same candidates and constant pressures.
  std::vector<Sample>
  samples(const Solution &solution) const;

  /// The variation of the pressures in the cells, null if they are constant.
  const PressureReconstruction *
  reconstruction() const
  {
    return varying.get();
  }

  /// Of a body, by cell of its KelvinCollocation: the displacements and the
  /// tractions, on the held cells those that hold it.
  struct Fields
  {
    std::vector<Tensor<1, 3>> displacement, traction;
  };

  /// The fields of A and of B in a solution of solve(approach). Collective,
  /// one solution of each body.
  std::pair<Fields, Fields>
  fields(const Solution &solution, const Tensor<1, 3> &approach) const;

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

  /// The undeformed gaps h and the normals n; about deformed surfaces, the
  /// linearised gaps at zero displacements.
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

  /// The screened field around B, null with kappa = 0.
  const ScreenedGap *
  field() const
  {
    return screened_gap.get();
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

  /// Whether the contact is solved by iterations, and their tolerance.
  bool
  is_iterative() const
  {
    return iterative;
  }

  double
  iteration_tolerance() const
  {
    return tolerance;
  }

  /// The displacements u_A - Pi u_B of the candidates of A relative to B
  /// under these tractions on them, all components, no approach: one
  /// solution of each body, to a relative accuracy. Collective.
  std::vector<Tensor<1, 3>>
  relative_displacements(const std::vector<Tensor<1, 3>> &tractions,
                         const double                     accuracy) const;

  /// The matrix of relative_displacements(), component a of candidate i in
  /// row 3 i + a, for bodies with matrices. Collective.
  FullMatrix<double>
  relative_compliance() const;

  /// C_0 as a matrix, by iterations only. Collective.
  FullMatrix<double>
  half_space_matrix() const;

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
                  const double            kappa,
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

  /// The product with C_0, and with dipoles at the centres of the cells if
  /// given.
  void
  apply_half_space_compliance(
    std::vector<double>             &gap,
    const std::vector<double>       &pressure,
    const std::vector<Tensor<1, 3>> &dipoles = {}) const;

  Solution
  solve_iteratively(const std::vector<double> &gap0) const;

  /// The part of the pressures where C_k is not C, relative; if larger than
  /// the tolerance it becomes a direction.
  double
  learn(const std::vector<double> &pressure) const;

  /// The product with C_k - C_0.
  void
  add_corrections(std::vector<double>       &gap,
                  const std::vector<double> &pressure) const;

  /// From the solution with constant pressures, that with varying ones; a
  /// contact of fewer than nine cells stays as it is.
  void
  vary_pressures(const std::vector<double> &gap0, Solution &solution) const;

  /// The gaps of the pressures of these samples but for gap0, with C_k in
  /// place of C if iterative; the means of the samples.
  void
  apply_to_samples(std::vector<double>       &gap,
                   std::vector<double>       &means,
                   const std::vector<double> &samples) const;

  /// Rows of a sparse matrix from the candidates of A to the cells of B.
  using Rows = std::vector<std::vector<std::pair<unsigned int, double>>>;

  const KelvinCollocation  &kelvin_A, &kelvin_B;
  const MPI_Comm            comm;
  const double              tolerance;
  const double              band;
  std::unique_ptr<ScreenedGap> screened_gap;
  std::vector<unsigned int> cells_A, cells_B;
  std::vector<double>       h, area;
  std::vector<Tensor<1, 3>> n;
  double                    cell_ratio = 0;
  Rows                      W, P;
  bool                      iterative;
  FullMatrix<double>        C_A, C_B;

  /// Of the solutions by iterations, the last pressures, the directions q_j
  /// and the corrections e_j = (C - C_0) q_j.
  mutable std::vector<double>              last_pressure;
  mutable std::vector<std::vector<double>> directions, corrections;

  /// C_0: the loads p_j times these, at the centres of the cells, through
  /// their potential, the differences of the near cells in the rows of this
  /// process, and the diagonal.
  std::unique_ptr<LaplaceFMM> fmm;
  std::vector<double>         point_loads, diagonal;
  Rows                        near_rows;

  /// The varying pressures, two half-spaces under a unit one, and what their
  /// uniform part adds to C_0 on the near cells, in the rows of this process.
  std::unique_ptr<PressureReconstruction> varying;
  double                                  half_spaces = 0;
  Rows                                    uniform_rows;
};

/**
 * The contact with the gap of the deformed bodies. The elasticity stays that
 * of small strains, on the undeformed meshes, with the pressures per area of
 * the undeformed A; the gap, the normals and the transfer between the
 * meshes are those of the surfaces moved by the displacements. Each step
 * moves them by the last ones (DeformedSurface), computes the screened field
 * around the deformed B, and solves the contact linearised about them,
 *
 *   g = g_k + n_k . (u_A - u_A,k) - n_k . Pi_k (u_B - u_B,k),
 *
 * a TwoBodyContact again. At a fixed point the conditions of contact hold
 * for the gap of the deformed surfaces. The steps after the first two, which
 * also turn the directions of the pressures, gain a factor of 4 to 10 each,
 * more where B is much stiffer than A.
 *
 * A should not reach over a sharp edge of B: a cell with its centre beyond
 * the edge has no face of B before it, and the steps may not settle.
 *
 * One object follows a sequence of approaches: each starts from the surfaces
 * of the last.
 */
class DeformedContact
{
public:
  /// As TwoBodyContact, whose first linearisation this is. The bodies must
  /// outlive it. Collective, as all here.
  DeformedContact(const TwoBodyContact::Body           &A,
                  const TwoBodyContact::Body           &B,
                  const double                          kappa,
                  const double                          band,
                  const TwoBodyContact::AdditionalData &data);

  /// The present linearisation.
  const TwoBodyContact &
  linearised() const
  {
    return *contact;
  }

  /// Linearise about the surfaces deformed by a solution of linearised().
  void
  update(const TwoBodyContact::Solution &solution,
         const Tensor<1, 3>             &approach);

  /// Up to this many updates, until the pressures change by less than
  /// tolerance in the L2 norm, relative; the changes, if wanted. The solution
  /// is one of linearised().
  TwoBodyContact::Solution
  solve(const Tensor<1, 3>  &approach,
        const unsigned int   steps,
        const double         tolerance,
        std::vector<double> *changes = nullptr);

private:
  /// By cell of A, whatever the candidates.
  std::vector<double>
  pressures(const TwoBodyContact::Solution &solution) const;

  const TwoBodyContact::Body           A, B;
  const double                         kappa, band;
  const TwoBodyContact::AdditionalData data;
  std::unique_ptr<TwoBodyContact>      contact;
};

#endif
