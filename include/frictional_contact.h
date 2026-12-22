#ifndef FRICTIONAL_CONTACT_H
#define FRICTIONAL_CONTACT_H

#include <deal.II/base/tensor.h>

#include <deal.II/lac/full_matrix.h>

#include <vector>

#include "two_body_contact.h"

using namespace dealii;

/**
 * Coulomb friction between the two bodies of a TwoBodyContact, load step by
 * load step.
 *
 * Cell i of A carries the traction p_i n_i + t_i, t_i in the tangent plane.
 * With w = t + u_A - Pi u_B the displacement of A relative to B at its
 * centre, a the approach of A, the gap is g = h + n . w and the slip s the
 * tangential part of w. Over a step, with ds the change of s,
 *
 *   p >= 0, g >= 0, p g = 0,
 *   |t| <= mu p,  ds = 0 if |t| < mu p,  ds = -c t with c >= 0 otherwise.
 *
 * Both laws are one equation each, with any r > 0 and p* = max(0, p - r g):
 *
 *   p = p*,   t = t* min(1, mu p* / |t*|),  t* = t - r ds,
 *
 * solved for both together by Newton's method on their pieces (Alart and
 * Curnier). A cell carries friction from the step after the one in which it
 * comes into touch, so that the first step from two bodies apart has none:
 * where friction during the approach counts, as for different materials,
 * the load steps have to be small.
 *
 * w is linear in the tractions, w = D (p n + t). For bodies with matrices D
 * is formed. With the multipole method it is D_k = D_0 + sum_j e_j (q_j, .)
 * as in TwoBodyContact, D_0 the potential of a half-space for each component
 * and e_j = (D - D_0) q_j one solution of each body, on the tractions met so
 * far; the directions serve the next steps too. D_0 takes the memory of a
 * matrix between the candidate cells.
 */
class FrictionalContact
{
public:
  /// The contact must outlive this. Collective, as all here.
  FrictionalContact(const TwoBodyContact &contact, const double friction);

  struct Solution
  {
    /// By candidate cell: the pressure, the tangential traction on A, the
    /// slip of A over B in this step.
    std::vector<double>       pressure;
    std::vector<Tensor<1, 3>> tangential, slip;
    /// Whether the cell touches and does not slip in this step.
    std::vector<bool> sticks;
    /// The force of B on A.
    Tensor<1, 3> resultant;
    double       contact_area = 0, stick_area = 0;
    /// The iterations of Newton and the solutions of the two bodies.
    unsigned int iterations = 0, solutions = 0;
  };

  /// The next load step: A moved on to this approach, from the state of the
  /// last one, at first two bodies apart without slip.
  Solution
  advance(const Tensor<1, 3> &approach);

private:
  /// The displacements of the candidates under tractions, by D_k.
  std::vector<Tensor<1, 3>>
  product(const std::vector<Tensor<1, 3>> &tractions) const;

  /// The tractions for D_k; the iterations.
  unsigned int
  newton(const Tensor<1, 3> &approach, std::vector<Tensor<1, 3>> &tractions);

  const TwoBodyContact &contact;
  const double          friction;
  /// D, or D_0 without the factor of the components.
  FullMatrix<double>                     matrix;
  std::vector<std::vector<Tensor<1, 3>>> directions, corrections;
  std::vector<double>                    scale;
  /// The state at the end of the last step.
  std::vector<Tensor<1, 3>> tractions, displacements;
  std::vector<bool>         touched;
};

#endif
