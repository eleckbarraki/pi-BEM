#ifndef gap_model_h
#define gap_model_h

#include <cmath>
#include <limits>

/// The flux of the screened problem with phi = 1 on two surfaces at distance
/// g apart, at the closest point of one of them, and its inverse: the gap
/// from the flux.
///
/// Only the curvature of the surface where the flux is computed enters the
/// model: cell_curv = k1 + k2, the sum of its principal curvatures. It
/// is positive when the surface is convex towards the gap (a sphere seen
/// from outside: cell_curv = 2 / R), negative when concave (from inside:
/// cell_curv = -2 / R), and 0 for a plane. The other surface is taken as a
/// plane, so that no information about it is needed: the model is local to
/// the cell.
///
/// With z across the gap, r along it and h(r) the local gap, h(0) = g, the
/// other surface flat at z = 0 and this one at z = h(r), the solution is to
/// first order in the curvature
///   phi = phi0 + phi1,  phi0 = cosh(kappa (z - h/2)) / cosh(kappa h/2),
/// the solution between parallel walls at the local gap, and phi1 the
/// response to its lateral Laplacian:
///   phi1'' - kappa^2 phi1 = -Delta_r phi0,  phi1 = 0 on both surfaces,
/// with, at r = 0, Delta_r phi0 = d(phi0)/dh Delta_r h
/// = -cell_curv kappa sinh(kappa z) / (2 cosh^2(kappa g/2)). Then
///
///   dphi_dn = kappa tanh(kappa g/2)
///           + cell_curv (cosh(kappa g) - kappa g / sinh(kappa g))
///             / (4 cosh^2(kappa g/2)).
///
/// Between two planes it is the exact kappa tanh(kappa g/2); far from the
/// other surface it tends to kappa + cell_curv / 2, exact for a sphere (kappa +
/// 1/R). For kappa g small, the relative correction is cell_curv g / 3.
///
/// The model is exact to first order when the other surface is a plane. When
/// the other surface is curved too, its curvature k_other would add the
/// term k_other (kappa g coth(kappa g) - 1) / (4 cosh^2(kappa g/2)), about
/// k_other g / 6 relative for kappa g small: it is left out, because it
/// would need the facing cell of the other body.
namespace GapModel
{
  /// dphi_dn at the closest point of a surface with the given curvature
  /// (k1 + k2), at the distance g from another surface taken as a plane.
  inline double
  flux(const double g, const double kappa, const double cell_curv)
  {
    const double x = kappa * g;
    const double c = std::cosh(0.5 * x);
    // Near x = 0 the bracketed term is a difference of nearly equal
    // numbers: its series, x^2 / 2 + x^2 / 6.
    const double own =
      x < 1e-4 ? 2. / 3. * x * x : std::cosh(x) - x / std::sinh(x);
    return kappa * std::tanh(0.5 * x) + cell_curv * own / (4. * c * c);
  }

  /// The flux far from any other surface, the limit of flux() as g grows.
  inline double
  isolated_flux(const double kappa, const double cell_curv)
  {
    return kappa + 0.5 * cell_curv;
  }

  /// The gap g at which flux() takes the value given: 0 for a flux <= 0,
  /// infinity for a flux at or above isolated_flux(), in which case no other
  /// surface is near. flux() grows with g from 0 for the curvatures of a
  /// first order model (|cell_curv| g small), so a bisection on [0, g_max] finds
  /// it; g_max is where the flux is within 1e-12 of its limit.
  inline double
  gap(const double value, const double kappa, const double cell_curv)
  {
    if (!(value > 0))
      return 0.;
    if (value >= isolated_flux(kappa, cell_curv))
      return std::numeric_limits<double>::infinity();
    double lo = 0., hi = 30. / kappa;
    if (value >= flux(hi, kappa, cell_curv))
      return std::numeric_limits<double>::infinity();
    for (unsigned int i = 0; i < 200 && hi - lo > 1e-15 * hi; ++i)
      {
        const double mid = 0.5 * (lo + hi);
        if (flux(mid, kappa, cell_curv) < value)
          lo = mid;
        else
          hi = mid;
      }
    return 0.5 * (lo + hi);
  }
} // namespace GapModel

#endif
