#ifndef closest_point_on_cell_h
#define closest_point_on_cell_h

#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe.h>
#include <deal.II/fe/mapping.h>

using namespace dealii;

// The point of a surface cell closest to an external point: its reference
// coordinates (get_closest_reference_point()) and its distance
// (min_distance), by a coarse search followed by a projected Gauss-Newton
// iteration on the reference cell. Implemented in 3D; in 2D the
// constructor does nothing.
template <int dim>
class ClosestPointOnCell
{
public:
  ClosestPointOnCell(
    const typename DoFHandler<dim - 1, dim>::active_cell_iterator &in_cell,
    const FiniteElement<dim - 1, dim>                             &in_fe,
    const Mapping<dim - 1, dim>                                   &in_mapping,
    const Point<dim> &in_external_point);

  Point<dim - 1>
  find_closest_reference_cell_point(const Point<dim> &external_point);

  double min_distance;

  Point<dim - 1>
  get_closest_reference_point() const
  {
    return eta;
  }


private:
  const typename DoFHandler<dim - 1, dim>::active_cell_iterator &cell;
  const FiniteElement<dim - 1, dim>                             &fe;
  const Mapping<dim - 1, dim>                                   &mapping;

  Point<dim - 1> eta;
};

#endif
