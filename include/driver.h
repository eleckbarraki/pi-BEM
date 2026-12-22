// ---------------------------------------------------------------------
//
// Copyright (C) 2014 - 2020 by the pi-BEM authors.
//
// This file is part of the pi-BEM library.
//
// The pi-BEM is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License version 2.1 as published by the Free Software Foundation.
// The full text of the license can be found in the file LICENSE at
// the top level of the pi-BEM distribution.
//
// Authors: Nicola Giuliani, Andrea Mola, Luca Heltai

#ifndef driver_h
#define driver_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/convergence_table.h>
#include <deal.II/base/observer_pointer.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/quadrature_selector.h>
#include <deal.II/base/utilities.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
//
// #include <deal.II/lac/trilinos_vector.h>
// #include <deal.II/lac/trilinos_vector.h>
// #include <deal.II/lac/trilinos_sparse_matrix.h>
// #include <deal.II/lac/trilinos_solver.h>
// #include <deal.II/lac/trilinos_precondition.h>
//
// #include <deal.II/lac/petsc_vector.h>
// #include <deal.II/lac/petsc_parallel_vector.h>
// #include <deal.II/lac/petsc_parallel_sparse_matrix.h>
// #include <deal.II/lac/petsc_solver.h>
// #include <deal.II/lac/petsc_precondition.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>
// #include<deal.II/grid/tria_boundary_lib.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/fe/mapping_q1_eulerian.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <string>

#include "bem_fma.h"
#include "bem_problem.h"
#include "boundary_conditions.h"
#include "computational_domain.h"
#include "obstacle_distance.h"
using namespace dealii;

/**
 * This class is in charge of organising the overall BEM simulation. It has
 * interfaces with all the other classes in order to have a complete simulation.
 */
template <int dim>
class Driver : public ParameterAcceptor
{
public:
  /// Create the simulation with n_components real storage components. The
  /// Driver parameter subsection can grow this count; complex potentials are
  /// identified by their real component index in Complex components.
  Driver(unsigned int n_components = 1);

  ~Driver();

  /// method to declare the parameters
  /// to be read from the parameters file

  virtual void
  declare_parameters(ParameterHandler &prm) override;

  /// method to parse the needed parameters
  /// from the parameters file

  virtual void
  parse_parameters(ParameterHandler &prm) override;

  /// Read/refine the domain, solve real components and consecutive complex
  /// pairs, then compute errors and output each component. Invoke collectively.
  void
  run();

  /// Solve every component on the current mesh (real ones alone, complex
  /// ones with their imaginary part), the operators assembled for the first.
  /// Invoke collectively after BEMProblem::reinit().
  void
  solve_components();

  /// Compute the errors of every component and write its results, the file
  /// names ending with suffix. Invoke collectively after a solve.
  void
  output_components(const std::string &suffix);

  /// The rigid motion sweep: the cells of moving_material_ids are translated
  /// along motion_direction to each of motion_displacements in turn,
  /// measured from the position in the grid file, and the problem is solved
  /// at each position on the same mesh. The results of position k end with
  /// _pos<k>; <Output file name>_rigid_motion.txt lists, by position, the
  /// displacement, the gap between the moving body and the others with its
  /// closest point, the errors of component 0 against the exact solution
  /// and the steps of the linear solver.
  void
  rigid_motion_sweep();

  /// The distance from a body to a rigid obstacle through the screened
  /// equation (Driver<dim>/Obstacle distance): the cells of
  /// body_material_ids are kept apart (ComputationalDomain::body_material_ids),
  /// the screened problem with phi = 1 is solved once on the rest, the
  /// obstacle, and d_kappa = -log(phi) / kappa (ObstacleDistance) is
  /// evaluated at the vertices of the body, refined body_refinement_level
  /// times, at each position of the Rigid motion (only the grid position
  /// without displacements). It is compared with the exact distance to the
  /// obstacle mesh. Written: <Output file name>_obstacle_distance.txt, a
  /// line per position; _obstacle_distance_pos<k>.csv and .vtu, the values
  /// at the vertices; _obstacle_probe.txt, d_kappa against the distance on
  /// a line from the obstacle towards a spherical body. 3d only.
  void
  obstacle_distance_study();

  /// Frictionless contact of the spherical body of the obstacle distance
  /// study with the obstacle (Driver<dim>/Contact, Elastic model = half-space),
  /// the body an elastic half-space near the contact (HalfSpaceContact). From
  /// the last position of the study, the body is pressed along the obstacle
  /// normal until the undeformed surfaces overlap by each of the indentations;
  /// the undeformed gap at the cells of the contact grid is the exact distance
  /// to the obstacle mesh or d_kappa, plus the rigid approach (the gap of
  /// the linearised kinematics, g0 + n.v). Both are compared with Hertz:
  /// <Output file name>_contact.txt by indentation, and
  /// _contact_pressure.csv, the pressures at the largest indentation.
  /// The radius of Hertz's formulas: the body sphere's, combined with that
  /// of a spherical obstacle, 1/R* = 1/R1 -+ 1/R2, minus when the body is
  /// inside it (conformal contact).
  double
  hertz_radius() const;

  void
  half_space_contact_study(const ObstacleDistance &distance);

  /// The error of d_kappa and of its gradient against the order of the
  /// Duffy rules near the points (Obstacle distance/Near quadrature
  /// study): points above the obstacle where the spherical body may touch
  /// it, at distances from 1e-4 to 3e-2 along the normal, evaluated with
  /// each order and compared with the highest one, with the time per point;
  /// <Output file name>_near_quadrature.txt.
  void
  near_quadrature_study(const Mapping<2, 3>    &mapping,
                        const DoFHandler<2, 3> &dof_handler,
                        const unsigned int      geometry_degree,
                        const Vector<double>   &trace,
                        const Vector<double>   &flux,
                        const double            kappa);

  /// The same contact with the finite sphere (Driver<dim>/Contact, Elastic
  /// model = kelvin): the body, refined about its contact point, by
  /// Kelvin's boundary elements (KelvinCollocation), a cap on the far side
  /// moved rigidly towards the obstacle and the rest free of traction. The
  /// elastic solution is first checked on a uniform uniaxial strain. The
  /// compliance of the cells near the contact, their normal displacements
  /// under unit pressures, comes from one factorisation; the Signorini
  /// conditions are then solved with the exact and the screened gaps.
  /// Since the approach of a finite body is not Hertz's, the contact radius,
  /// the peak pressure and the profile are compared with Hertz at the
  /// computed force: <Output file name>_kelvin_contact.txt and
  /// _kelvin_contact_pressure.csv.
  void
  kelvin_contact_study(const ObstacleDistance &distance);

  /// The contact of the body with an elastic obstacle (Driver<dim>/Contact,
  /// Elastic model = two-body), both finite, of any shape and by Kelvin's
  /// boundary elements (TwoBodyContact). The gap comes from the screened
  /// field outside of the obstacle, computed for it on the mesh refined for
  /// the contact; the distance to the mesh of the obstacle serves only to
  /// choose the cells to refine. A cap on the far side of the body moves
  /// along the Direction of the Rigid motion until the undeformed surfaces
  /// overlap by each of the indentations at the point of the smallest gap,
  /// the far side of the obstacle is held. Written: <Output file
  /// name>_two_body_contact.txt, a line for each separate contact at each
  /// indentation, with Hertz at its force for a spherical body, and
  /// _two_body_pressure.csv, the pressures on the cells that may touch.
  /// 3d only.
  void
  two_body_contact_study();

protected:
  ConditionalOStream pcout;

  MPI_Comm mpi_communicator;

  ComputationalDomain<dim> computational_domain;

  BEMProblem<dim> bem_problem;

  BoundaryConditions<dim> boundary_conditions;

  ParameterHandler prm;

  bool                   global_refinement;
  std::set<unsigned int> complex_problems;

  /// build the mesh, report its cost and stop before allocating the matrix
  bool         mesh_only;
  unsigned int initial_level = 0;

  /// rigid motion sweep (rigid_motion_sweep()): off without displacements
  std::set<types::material_id> moving_material_ids;
  Tensor<1, dim>               motion_direction;
  std::vector<double>          motion_displacements;

  /// obstacle distance study (obstacle_distance_study()): off without
  /// body material ids
  std::set<types::material_id> body_material_ids;
  unsigned int                 body_refinement_level = 3;
  double                       contact_band          = 0.5;
  unsigned int                 probe_points          = 25;
  /// 0: adaptive
  unsigned int                 near_quadrature_order = 0;
  std::vector<unsigned int>    near_quadrature_study_orders;
  std::string                  distance_evaluation   = "direct";
  unsigned int                 distance_fmm_order    = 10;

  /// half-space contact (half_space_contact_study()): off without
  /// indentations
  std::vector<double> contact_indentations;
  double              young_modulus             = 1;
  double              poisson_ratio             = 0.3;
  unsigned int        contact_grid_cells        = 64;
  double              contact_grid_half_width   = 0;
  std::string         elastic_model             = "half-space";
  double              obstacle_young_modulus    = 1;
  double              obstacle_poisson_ratio    = 0.3;
  double              obstacle_cap_height       = 0.5;
  unsigned int        contact_refinement_levels = 4;
  double              contact_refinement_radius = 0.3;
  double              cap_height                = 0.5;
  bool                linear_displacements      = true;
  bool                write_contact_fields      = false;
  bool                reconstruct_pressures     = false;
  unsigned int        linearisation_iterations  = 0;
  double              linearisation_tolerance   = 1e-10;
  bool                linearisation_analysis    = false;
  bool                selective_extrapolation   = true;
  bool                hessian_and_ray_gaps      = false;

  /// the errors of component 0 from the last output_components()
  typename BoundaryConditions<dim>::ErrorSummary errors_of_component_0;

  const unsigned int n_mpi_processes;
  const unsigned int this_mpi_process;
  unsigned int       n_components;
};

#endif
