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

// The gap from the screened field (ScreenedGap) over a mesh graded by nine
// levels, as in small contacts, by the multipole method.
//
// The pressures of a contact answer to an error of the gap the more, the
// smaller the cells: at an indentation of 4e-4 one of 2e-7 at single points
// is seen. Checks the largest error over the smallest cells of a block, at
// a height of 0.05. It comes from the truncation of the expansions of the
// field, 7e-8 at order 12, and from the flux on the small cells, which weigh
// little in the residual of its iterations.

#include "screened_gap.h"
#include "two_body_contact_common.h"


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 2);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  const double     zone = 0.04, height = 0.05, radius = 0.6 * zone;
  Body             block({1., 1., 0.3}, Point<3>());
  Triangulation<3> volume;
  GridGenerator::hyper_rectangle(volume, {-1., -1., -2.}, {1., 1., 0.});
  GridGenerator::extract_boundary_mesh(volume, block.tria);
  block.tria.refine_global(2);
  block.refine(9, 0.6, zone);

  std::vector<Point<3>> points;
  const int             n = 12;
  for (int i = -n; i <= n; ++i)
    for (int j = -n; j <= n; ++j)
      {
        const double x = radius * (i + 0.213) / n, y = radius * (j - 0.117) / n;
        if (std::hypot(x, y) < radius)
          points.push_back(Point<3>(x, y, height));
      }
  const ScreenedGap field(block.tria, 2, 40., points, 2 * height);
  double            error = 0, normal = 0;
  for (const auto &gap : field.evaluate(points))
    {
      error  = std::max(error, std::abs(gap.distance - height));
      normal = std::max(normal,
                        (gap.normal - Tensor<1, 3>({0., 0., 1.})).norm());
    }
  if (argc > 1)
    deallog << "errors " << error << ' ' << normal << std::endl;
  deallog << points.size() << " points over a block of " << field.n_cells()
          << " cells: errors of the gap below 1e-8 " << (error < 1e-8)
          << ", of the normal below 1e-6 " << (normal < 1e-6) << std::endl;
}
