#ifndef DEFORMED_SURFACE_H
#define DEFORMED_SURFACE_H

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q_cache.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <array>
#include <vector>

#include "kelvin_collocation.h"

using namespace dealii;

/**
 * The surface of a body moved by the displacements of its
 * KelvinCollocation, which are known at the centres of the cells.
 *
 * Between the centres they are a continuous field of degree two on the mesh.
 * Around each cell a quadratic function in its tangent plane, equal to the
 * displacement at its centre, fits those of the cells around it, none beyond
 * a sharp edge; a node takes the mean of the fits of its cells, a hanging one
 * what the larger cell beside it says, so that the surface has no cracks. A
 * linear function would leave the curvature of the displacements out, of the
 * order of that of the surface itself in a contact, and the gap would change
 * from the middle of a cell to its corners.
 *
 * The moved surface is a copy of the triangulation with its vertices moved,
 * and a MappingQCache for the points between them: the mapping of the
 * undeformed surface plus the displacements. Its cells have the numbers of
 * the undeformed ones.
 */
class DeformedSurface
{
public:
  /// The displacements by cell of kelvin, built on the triangulation with a
  /// mapping of the degree mapping_degree on its manifolds. Collective.
  DeformedSurface(const Triangulation<2, 3>       &reference,
                  const unsigned int               mapping_degree,
                  const KelvinCollocation         &kelvin,
                  const std::vector<Tensor<1, 3>> &displacements);

  const Triangulation<2, 3> &
  triangulation() const
  {
    return moved;
  }

  const MappingQCache<2, 3> &
  mapping() const
  {
    return moved_mapping;
  }

  /// At the centre of a cell, as given.
  const Tensor<1, 3> &
  displacement(const unsigned int cell) const
  {
    return at_centres[cell];
  }

  /// Of the point with the unit coordinates xi of the active cell.
  Tensor<1, 3>
  displacement(const unsigned int cell, const Point<2> &xi) const;

  /// Move another mesh, a copy of the undeformed triangulation or a
  /// refinement of one, and set its mapping, of the same degree.
  void
  move(Triangulation<2, 3> &mesh, MappingQCache<2, 3> &mapping) const;

private:
  const Triangulation<2, 3>           &reference;
  const std::vector<Tensor<1, 3>>      at_centres;
  const FE_Q<2, 3>                     fe;
  DoFHandler<2, 3>                     dof_handler;
  /// The nodes of each active cell, and their displacements.
  std::vector<std::vector<types::global_dof_index>> nodes;
  std::vector<Tensor<1, 3>>                         at_nodes;
  Triangulation<2, 3>                               moved;
  MappingQCache<2, 3>                               moved_mapping;
};

#endif
