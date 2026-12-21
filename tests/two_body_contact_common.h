// The bodies, Hertz's solution and the output shared by the tests of
// TwoBodyContact.

#ifndef TWO_BODY_CONTACT_COMMON_H
#define TWO_BODY_CONTACT_COMMON_H

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

#include <cmath>
#include <limits>
#include <memory>

#include "kelvin_collocation.h"
#include "obstacle_distance.h"
#include "screened_dirichlet_flux.h"
#include "tests.h"
#include "two_body_contact.h"

struct Material
{
  // The radius at the contact, infinite for a flat face.
  double radius, young, poisson;
};


struct Hertz
{
  Hertz(const Material &a, const Material &b)
    : radius(1. / (1. / a.radius + 1. / b.radius))
    , modulus(1. / ((1 - a.poisson * a.poisson) / a.young +
                    (1 - b.poisson * b.poisson) / b.young))
  {}
  double
  force(const double indentation) const
  {
    return 4. / 3. * modulus * std::sqrt(radius) * std::pow(indentation, 1.5);
  }
  double
  contact_radius(const double force) const
  {
    return std::cbrt(3 * force * radius / (4 * modulus));
  }
  double
  peak(const double force) const
  {
    const double a = contact_radius(force);
    return 3 * force / (2 * numbers::PI * a * a);
  }
  const double radius, modulus;
};


// A body refined about its contact point, held on the side away from it.
struct Body
{
  Body(const Material &material, const Point<3> &pole)
    : material(material)
    , pole(pole)
    , mapping(2)
  {}

  // Every level refines at least the cells closer than zone to the contact
  // point, so the whole contact is resolved alike.
  void
  refine(const unsigned int levels, const double first, const double zone)
  {
    for (unsigned int level = 0; level < levels; ++level)
      {
        for (const auto &cell : tria.active_cell_iterators())
          if (cell->center().distance(pole) <
              std::max(first * std::pow(0.6, level), zone))
            cell->set_refine_flag();
        tria.execute_coarsening_and_refinement();
      }
  }

  // Hold the cells whose centre is farther than depth from the contact
  // point along the axis of the contact.
  void
  assemble(const Tensor<1, 3> &axis, const double depth)
  {
    kelvin = std::make_unique<KelvinCollocation>(tria,
                                                 mapping,
                                                 material.young,
                                                 material.poisson);
    std::vector<bool> held(kelvin->n_cells());
    for (unsigned int i = 0; i < held.size(); ++i)
      held[i] = std::abs((kelvin->centre(i) - pole) * axis) > depth;
    kelvin->assemble(true);
    kelvin->factorize(held);
  }

  TwoBodyContact::Body
  view() const
  {
    return {tria, mapping, *kelvin};
  }

  const Material                     material;
  const Point<3>                     pole;
  Triangulation<2, 3>                tria;
  const MappingQ<2, 3>               mapping;
  std::unique_ptr<KelvinCollocation> kelvin;
};


// A sphere whose centre lies from the contact point along direction, its
// mesh tilted about the first two axes.
inline std::unique_ptr<Body>
make_sphere(const Material     &material,
            const Point<3>     &pole,
            const Tensor<1, 3> &direction,
            const unsigned int  levels,
            const double        tilt)
{
  auto           body   = std::make_unique<Body>(material, pole);
  const Point<3> centre = pole + material.radius * direction;
  auto          &tria   = body->tria;
  GridGenerator::hyper_sphere(tria, Point<3>(), material.radius);
  if (tilt != 0)
    {
      GridTools::rotate(Tensor<1, 3>({1., 0., 0.}), tilt, tria);
      GridTools::rotate(Tensor<1, 3>({0., 0., 1.}), tilt, tria);
    }
  GridTools::shift(centre, tria);
  tria.set_all_manifold_ids(0);
  tria.set_manifold(0, SphericalManifold<2, 3>(centre));
  tria.refine_global(2);
  body->refine(levels, 0.35 * material.radius, 0.1);
  body->assemble(direction, 1.5 * material.radius);
  return body;
}


// The distance to B. With computed_flux the screened field outside of it;
// without, only its closest points.
struct Distance
{
  Distance(const Body &B, const double kappa, const bool computed_flux)
    : fe(1)
    , dof_handler(B.tria)
  {
    dof_handler.distribute_dofs(fe);
    Vector<double> trace(dof_handler.n_dofs()), flux(dof_handler.n_dofs());
    trace = 1;
    if (computed_flux)
      flux = screened_dirichlet_flux(B.mapping,
                                     dof_handler,
                                     Functions::ConstantFunction<3>(1.),
                                     kappa,
                                     true);
    ObstacleDistance::AdditionalData data;
    data.exterior = true;
    distance      = std::make_unique<ObstacleDistance>(
      B.mapping, dof_handler, 2, trace, flux, kappa, MPI_COMM_WORLD, data);
  }

  const FE_DGQ<2, 3>                fe;
  DoFHandler<2, 3>                  dof_handler;
  std::unique_ptr<ObstacleDistance> distance;
};


// The solution against Hertz's: the force at the indentation, the contact
// radius and the pressures at the force, r the distance of the candidate
// cells from the axis of the contact.
inline void
print(const std::string              &label,
      const TwoBodyContact           &contact,
      const TwoBodyContact::Solution &s,
      const Hertz                    &hertz,
      const double                    indentation,
      const std::vector<double>      &r)
{
  const double a = std::sqrt(s.contact_area / numbers::PI);
  const double exact_radius = hertz.contact_radius(s.force),
               peak         = hertz.peak(s.force);
  double error = 0, norm = 0;
  for (unsigned int i = 0; i < r.size(); ++i)
    {
      const double x = r[i] / exact_radius;
      const double p = peak * std::sqrt(std::max(0., 1 - x * x));
      error += contact.areas()[i] * std::pow(s.pressure[i] - p, 2);
      norm += contact.areas()[i] * p * p;
    }
  deallog << "  " << label << ", indentation " << indentation << ": force "
          << s.force << " (Hertz ratio " << s.force / hertz.force(indentation)
          << "), radius " << a << " (ratio " << a / exact_radius
          << "), peak pressure " << s.peak_pressure << " (ratio "
          << s.peak_pressure / peak << "), L2 error of the pressure "
          << std::sqrt(error / norm) << ", " << s.active_cells << " cells"
          << std::endl;
}

#endif
