#ifndef gap_model_h
#define gap_model_h

#include <cmath>
#include <limits>

/// The flux of the screened problem with phi = 1 on two surfaces at distance
/// g apart, at their closest points, and its inverse: the gap from the flux.
///
/// The surfaces enter through k = k1 + k2, the sum of the principal
/// curvatures at the closest point, positive when the surface is convex
/// towards the gap (a sphere seen from outside: k = 2 / R), negative when
/// concave (from inside: k = -2 / R), 0 for a plane. With z across the gap,
/// r along it and h(r) the local gap, h(0) = g, the solution is to first
/// order in the curvatures
///   phi = phi0 + phi1,  phi0 = cosh(kappa (z - h/2)) / cosh(kappa h/2),
/// the solution between parallel walls at the local gap, and phi1 the
/// response to its lateral Laplacian:
///   phi1'' - kappa^2 phi1 = -Delta_r phi0,  phi1 = 0 on both surfaces.
/// With the other surface flat (z = 0) and this one at z = h(r), at r = 0
/// Delta_r phi0 = d(phi0)/dh Delta_r h = -k_own kappa sinh(kappa z) /
/// (2 cosh^2(kappa g/2)); the curvature of the other surface enters by
/// symmetry, the first order being linear in the two curvatures. Then
///
///   dphi_dn = kappa tanh(kappa g/2)
///           + [k_own (cosh(kappa g) - kappa g / sinh(kappa g))
///              + k_other (kappa g coth(kappa g) - 1)] / (4 cosh^2(kappa g/2)).
///
/// Between two planes it is the exact kappa tanh(kappa g/2); far from the
/// other surface it tends to kappa + k_own / 2, exact for a sphere (kappa +
/// 1/R); for kappa g small, a plane facing a sphere of radius R has the
/// relative correction g / (3 R). On sphere_block (R = 1, kappa = 12, g from
/// 0.005 to 0.02) the gap recovered on the plane is within 5e-5 of the exact
/// one, against g / 3 for the parallel walls.
namespace GapModel
{
  /// dphi_dn at the closest point of a surface (curvature k_own) at the
  /// distance g from another (curvature k_other).
  inline double
  flux(const double g,
       const double kappa,
       const double k_own,
       const double k_other)
  {
    const double x = kappa * g;
    const double c = std::cosh(0.5 * x);
    // Near x = 0 the bracketed terms are differences of nearly equal
    // numbers: their series, x^2 / 2 + x^2 / 6 and x^2 / 3.
    double own, other;
    if (x < 1e-4)
      {
        own   = 2. / 3. * x * x;
        other = x * x / 3.;
      }
    else
      {
        own   = std::cosh(x) - x / std::sinh(x);
        other = x / std::tanh(x) - 1.;
      }
    return kappa * std::tanh(0.5 * x) +
           (k_own * own + k_other * other) / (4. * c * c);
  }

  /// The flux far from any other surface, the limit of flux() as g grows.
  inline double
  isolated_flux(const double kappa, const double k_own)
  {
    return kappa + 0.5 * k_own;
  }

  /// The gap g at which flux() takes the value given: 0 for a flux <= 0,
  /// infinity for a flux at or above isolated_flux(), in which case no other
  /// surface is near. flux() grows with g from 0 for the curvatures of a
  /// first order model (|k| g small), so a bisection on [0, g_max] finds it;
  /// g_max is where the flux is within 1e-12 of its limit.
  inline double
  gap(const double value,
      const double kappa,
      const double k_own,
      const double k_other)
  {
    if (!(value > 0))
      return 0.;
    if (value >= isolated_flux(kappa, k_own))
      return std::numeric_limits<double>::infinity();
    double lo = 0., hi = 30. / kappa;
    if (value >= flux(hi, kappa, k_own, k_other))
      return std::numeric_limits<double>::infinity();
    for (unsigned int i = 0; i < 200 && hi - lo > 1e-15 * hi; ++i)
      {
        const double mid = 0.5 * (lo + hi);
        if (flux(mid, kappa, k_own, k_other) < value)
          lo = mid;
        else
          hi = mid;
      }
    return 0.5 * (lo + hi);
  }
} // namespace GapModel

#endif
