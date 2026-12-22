// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by the pi-BEM authors.
//
// This file is part of the pi-BEM library.
//
// The pi-BEM is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License version 2.1 as published by the Free Software Foundation.
// The full text of the license can be found in the file LICENSE at
// the top level of the pi-BEM distribution.
//
// ---------------------------------------------------------------------

// Contact of two elastic spheres (TwoBodyContact, each a KelvinCollocation

// Contact right at a sharp edge: a rigid circular punch with a flat face
// (body B, nearly rigid) against the flat face of an elastic body A.
//
// The contact is the face of the punch whatever the force, and the pressure
// is singular at its edge. On a half-space (Boussinesq; Johnson, Contact
// Mechanics, 3.4)
//
//   p(r) = P / (2 pi a sqrt(a^2 - r^2)),   P = 2 E* a delta,
//
// and the part of P within r is 1 - sqrt(1 - r^2 / a^2). A is a cylinder of
// radius and height 5 a, whose finite size changes the stiffness much more
// than the distribution. The meshes of the two bodies follow the circle of
// the edge; the gap of the cells inside must be that of the plane up to the
// edge itself, and those outside, before which there is only the edge, must
// not touch. The gap comes from the closest point and from the screened
// field.
//
// By hand: <global refinements> <refinements at the edge>. With 3 and 3
// (3264 cells) the largest errors on the screened field are 8e-4 of the
// approach for the gap and 0.003 for the normal at the edge.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_values.h>

#include "two_body_contact_common.h"

namespace
{
  const double       a = 0.2, reference = 0.002;
  const Tensor<1, 3> up({0., 0., 1.});


  // The surface of the solid cylinder about the third axis from bottom to
  // top, with a line of cells along each of the radii.
  void
  make_cylinder(Triangulation<2, 3>       &tria,
                const std::vector<double> &radii,
                const double               bottom,
                const double               top)
  {
    Triangulation<2> section;
    GridGenerator::hyper_ball(section, Point<2>(), radii[0]);
    for (unsigned int i = 1; i < radii.size(); ++i)
      {
        Triangulation<2> ring, disc;
        GridGenerator::hyper_shell(
          ring, Point<2>(), radii[i - 1], radii[i], 4);
        GridTools::rotate(numbers::PI / 4, ring);
        disc.copy_triangulation(section);
        section.clear();
        GridGenerator::merge_triangulations(disc, ring, section, 1e-8);
      }
    section.reset_all_manifolds();
    Triangulation<3> volume;
    GridGenerator::extrude_triangulation(section, 2, top - bottom, volume);
    GridTools::shift(bottom * up, volume);
    GridGenerator::extract_boundary_mesh(volume, tria);
    tria.set_all_manifold_ids(numbers::flat_manifold_id);
    const auto radius = [](const Point<3> &x) {
      return std::hypot(x[0], x[1]);
    };
    // The rings and the sides, and the lines along the circles; within the
    // smallest circle the cells are flat.
    for (const auto &cell : tria.active_cell_iterators())
      {
        double smallest = 1e10;
        for (const unsigned int v : cell->vertex_indices())
          smallest = std::min(smallest, radius(cell->vertex(v)));
        if (smallest > (1 - 1e-6) * radii[0])
          cell->set_all_manifold_ids(1);
      }
    for (const auto &cell : tria.active_cell_iterators())
      for (const unsigned int l : cell->line_indices())
        {
          const auto   line = cell->line(l);
          const double r0   = radius(line->vertex(0)),
                       r1   = radius(line->vertex(1));
          if (std::abs(r0 - r1) < 1e-8 && r0 > (1 - 1e-6) * radii[0])
            line->set_manifold_id(1);
        }
    tria.set_manifold(1, CylindricalManifold<2, 3>(2));
  }


  // Refine globally, then the cells that touch the edge of the punch.
  void
  refine(Triangulation<2, 3> &tria,
         const unsigned int   global,
         const unsigned int   edge,
         const double         face)
  {
    tria.refine_global(global);
    for (unsigned int level = 0; level < edge; ++level)
      {
        for (const auto &cell : tria.active_cell_iterators())
          for (const unsigned int v : cell->vertex_indices())
            {
              const Point<3> &x = cell->vertex(v);
              if (std::abs(std::hypot(x[0], x[1]) - a) < 1e-3 * a &&
                  std::abs(x[2] - face) < 1e-8)
                cell->set_refine_flag();
            }
        tria.execute_coarsening_and_refinement();
      }
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 8);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  const unsigned int global = argc > 1 ? std::atoi(argv[1]) : 2;
  const unsigned int edge   = argc > 2 ? std::atoi(argv[2]) : 3;

  Body A({std::numeric_limits<double>::infinity(), 1., 0.3},
         Point<3>(0., 0., reference));
  make_cylinder(A.tria, {a, 2.2 * a, 5 * a}, reference, reference + 5 * a);
  refine(A.tria, global, edge, reference);
  A.assemble(up, 4.99 * a);
  Body B({std::numeric_limits<double>::infinity(), 1e8, 0.3}, Point<3>());
  make_cylinder(B.tria, {a}, -2 * a, 0.);
  refine(B.tria, global, edge, 0.);
  B.assemble(up, 1.99 * a);

  // The exact pressures under a unit force, their means by cell, and the
  // cells that touch the edge.
  std::vector<double> exact(A.kelvin->n_cells(), 0.);
  std::vector<bool>   at_edge(A.kelvin->n_cells(), false);
  {
    const FE_DGQ<2, 3> fe(0);
    FEValues<2, 3>     values(A.mapping,
                          fe,
                          QIterated<2>(QGauss<1>(4), 32),
                          update_quadrature_points | update_JxW_values);
    for (const auto &cell : A.tria.active_cell_iterators())
      {
        const unsigned int i = cell->active_cell_index();
        const Point<3>    &x = A.kelvin->centre(i);
        if (std::abs(x[2] - reference) > 1e-8 || std::hypot(x[0], x[1]) > a)
          continue;
        for (const unsigned int v : cell->vertex_indices())
          at_edge[i] = at_edge[i] || std::hypot(cell->vertex(v)[0],
                                                cell->vertex(v)[1]) >
                                       (1 - 1e-6) * a;
        values.reinit(cell);
        for (const unsigned int q : values.quadrature_point_indices())
          {
            const Point<3> &y = values.quadrature_point(q);
            const double    s = a * a - y[0] * y[0] - y[1] * y[1];
            if (s > 0)
              exact[i] += values.JxW(q) /
                          (2 * numbers::PI * a * std::sqrt(s)) /
                          A.kelvin->area(i);
          }
      }
  }

  const double delta = 0.001, modulus = 1. / (1 - 0.3 * 0.3);
  for (const bool screened : {false, true})
    {
      const TwoBodyContact contact(A.view(),
                                   B.view(),
                                   screened ? 40. : 0.,
                                   reference + 1.2 * delta,
                                   TwoBodyContact::AdditionalData());
      const auto           &cells = contact.candidates();
      deallog << (screened ? "Screened field" : "Closest point") << std::endl;
      if (!screened)
        deallog << "  A " << A.kelvin->n_cells() << " cells, B "
                << B.kelvin->n_cells() << ", largest ratio of the cells "
                << contact.largest_cell_ratio() << std::endl;
      const auto s = contact.solve(-(reference + delta) * up);
      double     gap = 0, gap_edge = 0, normal = 0;
      double     error = 0, error_edge = 0, outside = 0;
      unsigned int inside = 0, n_inside = 0;
      for (const double e : exact)
        n_inside += e > 0;
      double centre = 0, closest = 1e10;
      for (unsigned int k = 0; k < cells.size(); ++k)
        {
          const unsigned int i = cells[k];
          const double       p = s.pressure[k], area = contact.areas()[k];
          if (exact[i] == 0)
            {
              outside += p * area;
              continue;
            }
          inside += p > 0;
          (at_edge[i] ? gap_edge : gap) =
            std::max(at_edge[i] ? gap_edge : gap,
                     std::abs(contact.gaps()[k] - reference));
          normal = std::max(normal, (contact.normals()[k] - up).norm());
          (at_edge[i] ? error_edge : error) +=
            area * std::abs(p / s.force - exact[i]);
          const Point<3> &x = A.kelvin->centre(i);
          if (std::hypot(x[0], x[1]) < closest)
            {
              closest = std::hypot(x[0], x[1]);
              centre  = p / s.force / exact[i];
            }
        }
      deallog << "  largest error of the gap over the approach, inside "
              << (gap < 1e-10 * delta ? 0. : gap / delta) << ", at the edge "
              << (gap_edge < 1e-10 * delta ? 0. : gap_edge / delta)
              << ", of the normal " << (normal < 1e-10 ? 0. : normal)
              << std::endl
              << "  all the cells inside touch "
              << (inside == n_inside) << ", part of the force outside "
              << outside / s.force << std::endl
              << "  force over that on a half-space "
              << s.force / (2 * modulus * a * delta) << std::endl
              << "  pressure at the centre over the exact one " << centre
              << ", L1 error over the force: cells inside " << error
              << ", at the edge " << error_edge << std::endl;
    }
}
