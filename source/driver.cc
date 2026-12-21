#include "../include/driver.h"

#include <deal.II/base/timer.h>

#include <deal.II/lac/lapack_full_matrix.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/numerics/data_out.h>

#include <sys/time.h>

#include <array>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>

#include "../include/half_space_contact.h"
#include "../include/gap_model.h"
#include "../include/kelvin_collocation.h"
#include "../include/obstacle_distance.h"
#include "Teuchos_TimeMonitor.hpp"

using Teuchos::RCP;
using Teuchos::Time;
using Teuchos::TimeMonitor;

RCP<Time> TotalTime  = Teuchos::TimeMonitor::getNewTimer("Total Time");
RCP<Time> MeshTime   = Teuchos::TimeMonitor::getNewTimer("Mesh Time");
RCP<Time> OutputTime = Teuchos::TimeMonitor::getNewTimer("Output Time");
RCP<Time> SolveTime  = Teuchos::TimeMonitor::getNewTimer("Solve Time");

using namespace std;

template <int dim>
Driver<dim>::Driver(unsigned int n_components)
  : pcout(std::cout)
  , mpi_communicator(MPI_COMM_WORLD)
  , computational_domain(mpi_communicator)
  , bem_problem(computational_domain, mpi_communicator, n_components)
  , boundary_conditions(computational_domain,
                        bem_problem,
                        mpi_communicator,
                        n_components)
  , prm()
  , n_mpi_processes(Utilities::MPI::n_mpi_processes(mpi_communicator))
  , this_mpi_process(Utilities::MPI::this_mpi_process(mpi_communicator))
  , n_components(n_components)
{
  pcout.set_condition(this_mpi_process == 0);
}

template <int dim>
Driver<dim>::~Driver()
{}

template <int dim>
void
Driver<dim>::declare_parameters(ParameterHandler &prm)
{
  pcout << "Driver::declare_parameters" << std::endl;
  prm.declare_entry("Set Global Refinement", "true", Patterns::Bool());
  prm.declare_entry("Potential components", "1", Patterns::Integer());
  prm.declare_entry(
    "Complex components",
    "",
    Patterns::List(Patterns::Integer(0)),
    "Lists the indices of the real components of complex-valued problems; empty means no complex problem is present");

  // Dry run: build the mesh, report its size and the memory the dense boundary
  // element matrix would need, then stop before allocating anything. Lets a
  // refinement setting be checked without paying for, or running out of memory
  // on, a full solve.
  prm.declare_entry("Mesh only", "false", Patterns::Bool());

  // Without global refinement, the levels of global refinement of the mesh
  // before the first solve; the Number of cycles then counts the adaptive
  // cycles that follow.
  prm.declare_entry("Initial refinement level", "0", Patterns::Integer(0));

  // A body translated rigidly through a list of positions, the problem
  // solved at each on the same mesh: the approach of the sphere to the box
  // in the sphere-box grids. Without displacements the run is the usual one.
  prm.enter_subsection("Rigid motion");
  {
    prm.declare_entry(
      "Moving material ids",
      "1",
      Patterns::List(Patterns::Integer(0)),
      "The material ids of the cells of the body that moves; they must share "
      "no vertex with the other cells.");
    prm.declare_entry("Direction",
                      dim == 3 ? "0,0,-1" : "0,-1",
                      Patterns::List(Patterns::Double(), dim, dim),
                      "The direction of the translation, normalised.");
    prm.declare_entry(
      "Displacements",
      "",
      Patterns::List(Patterns::Double()),
      "The displacements along the direction, from the position of the grid "
      "file, at which the problem is solved, in this order; empty: no sweep, "
      "except with the Contact detection, which then solves at the position "
      "of the grid file.");
    prm.declare_entry(
      "Gap refinement cycles",
      "0",
      Patterns::Integer(0),
      "At each position, up to this many cycles of solving and refining the "
      "cells whose diameter exceeds Gap refinement ratio times the local gap "
      "estimated from dphi_dn (BEMProblem::gap_refinement(); screened kernel, "
      "phi = 1 on every surface); 0: the mesh stays as read. The refined "
      "mesh is kept for the next positions.");
    prm.declare_entry("Gap refinement ratio",
                      "3",
                      Patterns::Double(0.0),
                      "The largest cell diameter, in units of the local gap.");
    prm.declare_entry("Gap refinement minimum size",
                      "0",
                      Patterns::Double(0.0),
                      "Cells this small are not refined.");
    prm.declare_entry(
      "Gap refinement curvature correction",
      "true",
      Patterns::Bool(),
      "true: the local gap from dphi_dn with the first order in the "
      "curvature of the cell, the other surface taken as a plane (GapModel, "
      "gap_model.h; curvature from the divergence of the nodal normals); "
      "false: "
      "between parallel walls, (2 / kappa) artanh(dphi_dn / kappa).");
    prm.declare_entry("Gap refinement material ids",
                      "",
                      Patterns::List(Patterns::Integer(0)),
                      "The material ids of the cells that may be refined; "
                      "empty: all.");
    prm.declare_entry("Gap refinement at every position",
                      "true",
                      Patterns::Bool(),
                      "true: the gap refinement is done at every position "
                      "of the Displacements; false: only at the first one, "
                      "and the next positions are solved once on that "
                      "mesh.");
  }
  prm.leave_subsection();

  // The distance from a body to a rigid obstacle through the screened
  // equation, the body kept out of the boundary element problem.
  prm.enter_subsection("Obstacle distance");
  {
    prm.declare_entry(
      "Body material ids",
      "",
      Patterns::List(Patterns::Integer(0)),
      "The material ids of the body whose distance to the rest, the "
      "obstacle, is computed; empty: no study. The screened problem with phi "
      "= 1 is solved on the obstacle alone (Kernel type = screened), and "
      "the body moves through the Displacements of the Rigid motion.");
    prm.declare_entry("Body refinement level",
                      "3",
                      Patterns::Integer(0),
                      "Global refinements of the body, whose vertices are "
                      "the points where the distance is evaluated.");
    prm.declare_entry("Contact band",
                      "0.5",
                      Patterns::Double(0),
                      "The errors of the distance are reported for the "
                      "points closer to the obstacle than this.");
    prm.declare_entry("Evaluation",
                      "direct",
                      Patterns::Selection("direct|fmm"),
                      "How phi is integrated at the points: every cell "
                      "directly, or the far field by the fast multipole "
                      "method (the cells within two diameters directly).");
    prm.declare_entry("FMM order",
                      "10",
                      Patterns::Integer(1),
                      "Truncation order of the multipole expansions of the "
                      "fmm evaluation.");
    prm.declare_entry(
      "Near quadrature order",
      "adaptive",
      Patterns::Anything(),
      "Gauss points in each direction of the Duffy rules on the panels near "
      "a point. adaptive: by panel, from the ratio of its distance from the "
      "point to its diameter, 48 points below 0.1 down to 24 from 0.3: the "
      "accuracy of 48 everywhere (d_kappa within about 1e-12 and its "
      "gradient within 1e-9 from heights of a few hundredths of the cells "
      "up), at 0.6 of its cost "
      "(SurfacePotentialEvaluator::near_quadrature_order); a "
      "number: that order on every panel.");
    prm.declare_entry(
      "Near quadrature study",
      "",
      Patterns::List(Patterns::Anything()),
      "Orders of the Duffy rules to compare (numbers, or adaptive), the "
      "highest the reference: "
      "d_kappa and its gradient at points above the obstacle where the "
      "body may touch it, at distances from 1e-4 to 3e-2, with the time "
      "per point (<Output file name>_near_quadrature.txt), before the "
      "contact study, which is then skipped. Empty: no study.");
    prm.declare_entry("Probe points",
                      "25",
                      Patterns::Integer(0),
                      "Points on the line from the obstacle towards the "
                      "centre of a spherical body, at distances from 1e-4 to "
                      "1, geometrically spaced; zero: no probe.");
  }
  prm.leave_subsection();

  // Contact of the moving body of the rigid motion sweep with an elastic
  // body: the gap from dphi_dn, the pressure by the Signorini conditions.
  prm.enter_subsection("Contact detection");
  {
    prm.declare_entry(
      "Deformable material ids",
      "",
      Patterns::List(Patterns::Integer(0)),
      "The material ids of the elastic body that the moving body of the "
      "Rigid motion touches. Empty: no contact detection. The contact is "
      "computed after the last position of the Rigid motion, from "
      "dphi_dn reaching zero on the cells of both bodies (phi = 1 on every "
      "surface, Kernel type = screened): the contact cells are flagged in "
      "the same way on both. For the pressure the moving body is rigid and "
      "this one is an elastic half-space normal to the motion, with the "
      "Young modulus and the Poisson ratio of the Contact subsection.");
    prm.declare_entry(
      "Indentations",
      "",
      Patterns::List(Patterns::Double(0)),
      "Imposed indentations: for each one, the moving body is pushed along "
      "the Direction of the Rigid motion by the first estimated gap "
      "(estimated from dphi_dn at the last position of the Rigid motion, or "
      "at the position of the grid file without Displacements) plus this "
      "indentation.");
    prm.declare_entry(
      "Gap estimate",
      "linear_extrapolation",
      Patterns::Selection(
        "linear_extrapolation|1d_approximation|curvature_correction"),
      "How the distance at which every cell touches the other body is "
      "obtained from dphi_dn. linear_extrapolation: a second solve with the "
      "moving body moved back by 0.1 / kappa, and the line through the two "
      "values of dphi_dn extrapolated to zero (the distance along the "
      "motion). 1d_approximation: the gap of the one-dimensional solution "
      "between parallel walls, g = (2 / kappa) artanh(dphi_dn / kappa), from "
      "one solve (GapModel, gap_model.h). curvature_correction: the same with "
      "the correction for the curvature of the cell, the other surface taken "
      "as a plane (GapModel, gap_model.h). The two "
      "formulas give the gap normal to the surfaces. Cells farther than "
      "1 / kappa are taken never to touch.");
    prm.declare_entry("Forces",
                      "",
                      Patterns::List(Patterns::Double(0)),
                      "Imposed forces on the moving body: for each one, the "
                      "approach that gives this contact force is found by "
                      "bisection. These cases follow the Indentations.");
    prm.declare_entry(
      "Deformed configuration",
      "false",
      Patterns::Bool(),
      "false: the estimated gaps of all the cells come from the one solve "
      "at the last position of the Rigid motion, before any contact. true: "
      "for each case, (1) with Deformed refinement = previous_gaps, the "
      "mesh is refined towards the gaps of the last solve; (2) the pressure "
      "from the "
      "estimated gaps as they are displaces the deformable surface "
      "(Boussinesq), the moving body is placed at the approach less the "
      "Deformed safety gap, and the problem is solved again: every cell gets "
      "a new estimated gap from its gap there, less the safety gap and the "
      "displacement of the surface under it, plus the approach; (3) the "
      "Signorini problem with these estimated gaps. With Deformed "
      "refinement = current_gaps, (2) and (3) are done on the mesh of the "
      "previous case, the mesh is refined towards the gaps of this solve, "
      "and (2) and (3) are done again on the refined mesh.");
    prm.declare_entry(
      "Deformed scheme",
      "predictor",
      Patterns::Selection("predictor|continuation"),
      "With Deformed configuration, which displacement deforms the body for "
      "the solve of a case. predictor: that of the pressure of a Signorini "
      "problem with the estimated gaps as they are, at the approach of the "
      "case; then the Signorini problem again with the new gaps. "
      "continuation: that of the final pressure of the previous case (none "
      "for the first case, and carried to the new vertices of a "
      "refinement); then one Signorini problem with the new gaps, whose "
      "displacement deforms the body in the next case. With continuation "
      "the moving body is still placed at the approach of the case less the "
      "Deformed safety gap, so the safety gap must be larger than the step "
      "between two cases, or the surfaces touch.");
    prm.declare_entry(
      "Deformed safety gap",
      "0.005",
      Patterns::Double(0),
      "In the solve on the deformed configuration the moving body is "
      "placed this much short of the approach, so that the two surfaces "
      "stay apart also where they are in contact (touching surfaces make "
      "the near-singular integrals and the linear solve fail); the gaps "
      "estimated there are reduced by it.");
    prm.declare_entry(
      "Displacement smoothing iterations",
      "1",
      Patterns::Integer(0),
      "With Deformed configuration, the displacements of the vertices of "
      "the deformable surface are regularized before the surface is "
      "deformed (regularize_displacements in contact_detection_study()): "
      "this many iterations in which every vertex takes the mean of its own "
      "displacement and of the mean of its neighbours along the edges; 0: no "
      "smoothing. One iteration is enough to remove the pressure peaks "
      "that the steps of the unsmoothed displacement cause at the edge of "
      "the contact. The hanging vertices always take the linear interpolation "
      "between the two ends of their edge, and the estimated gaps use the "
      "displacement of the surface as it is deformed.");
    prm.declare_entry(
      "Deformed refinement",
      "none",
      Patterns::Selection("none|previous_gaps|current_gaps"),
      "With Deformed configuration, how the mesh is refined in each case, "
      "towards the gaps estimated by a solve (Gap refinement ratio, minimum "
      "size and material ids of the Rigid motion). none: the mesh stays as "
      "the Rigid motion left it. previous_gaps: at the start of each case, "
      "towards the gaps of the last solve, that is of the previous case "
      "(or of the Rigid motion for the first case), then one solve. "
      "current_gaps: one solve at the approach of the case on the mesh of "
      "the previous case, the refinement towards the gaps of this solve, "
      "and a second solve on the refined mesh.");
  }
  prm.leave_subsection();

  // Frictionless contact of the spherical body with the obstacle, against
  // Hertz: the body an elastic half-space near the contact, or the finite
  // elastic sphere by Kelvin's boundary elements.
  prm.enter_subsection("Contact");
  {
    prm.declare_entry(
      "Indentations",
      "",
      Patterns::List(Patterns::Double(0)),
      "Overlaps of the undeformed surfaces at which the contact is solved, "
      "after the obstacle distance study; empty: no contact. Needs a "
      "spherical body.");
    prm.declare_entry("Young modulus", "1", Patterns::Double(0));
    prm.declare_entry("Poisson ratio", "0.3", Patterns::Double(-1, 0.5));
    prm.declare_entry("Grid cells per side",
                      "64",
                      Patterns::Integer(1),
                      "Cells of uniform pressure along each side of the "
                      "square contact grid.");
    prm.declare_entry("Grid half width",
                      "0",
                      Patterns::Double(0),
                      "Half the side of the contact grid; zero: 1.25 times "
                      "the Hertz contact radius of the largest indentation.");
    prm.declare_entry(
      "Elastic model",
      "half-space",
      Patterns::Selection("half-space|kelvin|bem"),
      "half-space: the body an elastic half-space on a grid of the contact "
      "plane (HalfSpaceContact); kelvin: the finite body by Kelvin's "
      "boundary elements on its own mesh (KelvinCollocation), loaded by a "
      "cap of prescribed displacement on the side away from the obstacle. "
      "In the contact detection: half-space, the Boussinesq compliance of "
      "the deformable surface normal to the motion; kelvin, the deformable "
      "body by Kelvin's boundary elements on its cells of the mesh, clamped "
      "on the face away from the contact, with the pressure along the "
      "gradient of phi of each cell. bem (contact detection only): as "
      "kelvin, but by the elastic problem of BEMProblem, Somigliana's "
      "identity on the nodes of the mesh with the finite element and the "
      "quadrature rules of the scalar problem, so that the displacement of "
      "every vertex comes from the solution.");
    prm.declare_entry("Contact refinement levels",
                      "4",
                      Patterns::Integer(0),
                      "kelvin: local refinements of the body about its "
                      "contact point, after the Body refinement level.");
    prm.declare_entry("Contact refinement radius",
                      "0.3",
                      Patterns::Double(0),
                      "kelvin: cells closer than this to the contact point "
                      "are refined at the first local level, the radius "
                      "shrinking by 0.6 at each next one.");
    prm.declare_entry("Cap height",
                      "0.5",
                      Patterns::Double(-1, 1),
                      "kelvin: cells farther from the centre than this "
                      "fraction of the radius, on the side away from the "
                      "obstacle, have their displacement prescribed: the "
                      "rigid approach towards the obstacle.");
    prm.declare_entry(
      "Write fields",
      "false",
      Patterns::Bool(),
      "kelvin: write the cells of the body (<Output file name>_kelvin_mesh"
      ".csv) and, for every indentation, the displacement of every cell with "
      "the exact gap and the pressures of all the variants "
      "(_kelvin_state_<k>.csv), for visualisation.");
    prm.declare_entry(
      "Linearisation iterations",
      "0",
      Patterns::Integer(0),
      "kelvin: after the one-step study, iterate the consistent "
      "linearisation of every gap variant at most this many times: move the "
      "candidate cells by the computed displacement, evaluate the gap and "
      "its normal there, solve the linearised contact again "
      "(<Output file name>_kelvin_iterations.txt). Zero: one step only. "
      "Needs one process.");
    prm.declare_entry("Linearisation tolerance",
                      "1e-10",
                      Patterns::Double(0),
                      "kelvin: the iteration stops when the largest change of "
                      "a candidate displacement is below this fraction of "
                      "the largest indentation.");
    prm.declare_entry(
      "Linearisation extrapolation",
      "selective",
      Patterns::Selection("selective|always"),
      "kelvin: the gap of the iteration at a position is extrapolated along "
      "the normal from three points outside, at 1, 2 and 3 times half the "
      "largest indentation, so that positions slightly across the obstacle "
      "are handled. always: at every position; selective: only at the "
      "positions closer to the obstacle than ten times the last change of "
      "the displacements, and at least a tenth of that half, or on the "
      "wrong side of their normal; the others, of cells that stay "
      "inactive, are measured where they are, which leaves the contact "
      "unchanged.");
    prm.declare_entry(
      "Linearisation analysis",
      "false",
      Patterns::Bool(),
      "kelvin: at each converged state of the iteration, the spectral radius "
      "of the linearised iteration from the model and from central "
      "differences of the gap and of its normal (the \"# rates\" lines of "
      "_kelvin_iterations.txt). It evaluates the gap at 18 points per active "
      "cell, about as much as the iteration itself, so it is off by "
      "default; false: only the observed ratio of the corrections.");
  }
  prm.leave_subsection();
}

template <int dim>
void
Driver<dim>::parse_parameters(ParameterHandler &prm)
{
  global_refinement = prm.get_bool("Set Global Refinement");
  mesh_only         = prm.get_bool("Mesh only");
  initial_level     = prm.get_integer("Initial refinement level");
  n_components      = prm.get_integer("Potential components");

  prm.enter_subsection("Rigid motion");
  {
    moving_material_ids.clear();
    for (const auto &id :
         Utilities::split_string_list(prm.get("Moving material ids")))
      moving_material_ids.insert(Utilities::string_to_int(id));
    const std::vector<double> direction = Utilities::string_to_double(
      Utilities::split_string_list(prm.get("Direction")));
    for (unsigned int d = 0; d < dim; ++d)
      motion_direction[d] = direction[d];
    motion_displacements = Utilities::string_to_double(
      Utilities::split_string_list(prm.get("Displacements")));
    gap_refinement_cycles  = prm.get_integer("Gap refinement cycles");
    gap_refinement_ratio   = prm.get_double("Gap refinement ratio");
    gap_refinement_minimum = prm.get_double("Gap refinement minimum size");
    gap_refinement_curvature =
      prm.get_bool("Gap refinement curvature correction");
    gap_refinement_material_ids.clear();
    for (const auto &id :
         Utilities::split_string_list(prm.get("Gap refinement material ids")))
      gap_refinement_material_ids.insert(Utilities::string_to_int(id));
    gap_refinement_every_position =
      prm.get_bool("Gap refinement at every position");
  }
  prm.leave_subsection();

  prm.enter_subsection("Obstacle distance");
  {
    body_material_ids.clear();
    for (const auto &id :
         Utilities::split_string_list(prm.get("Body material ids")))
      body_material_ids.insert(Utilities::string_to_int(id));
    body_refinement_level = prm.get_integer("Body refinement level");
    contact_band          = prm.get_double("Contact band");
    probe_points          = prm.get_integer("Probe points");
    // An order, or 0 for adaptive.
    const auto order_of = [](const std::string &text) {
      if (text == "adaptive")
        return 0U;
      const int order = Utilities::string_to_int(text);
      AssertThrow(order >= 2,
                  ExcMessage("A Near quadrature order is adaptive or at "
                             "least 2."));
      return static_cast<unsigned int>(order);
    };
    near_quadrature_order = order_of(prm.get("Near quadrature order"));
    near_quadrature_study_orders.clear();
    for (const auto &order :
         Utilities::split_string_list(prm.get("Near quadrature study")))
      near_quadrature_study_orders.push_back(order_of(order));
    distance_evaluation   = prm.get("Evaluation");
    distance_fmm_order    = prm.get_integer("FMM order");
  }
  prm.leave_subsection();

  prm.enter_subsection("Contact detection");
  {
    contact_deformable_material_ids.clear();
    for (const auto &id :
         Utilities::split_string_list(prm.get("Deformable material ids")))
      contact_deformable_material_ids.insert(Utilities::string_to_int(id));
    contact_detection_indentations = Utilities::string_to_double(
      Utilities::split_string_list(prm.get("Indentations")));
    contact_forces = Utilities::string_to_double(
      Utilities::split_string_list(prm.get("Forces")));
    contact_gap_estimate        = prm.get("Gap estimate");
    contact_deformed            = prm.get_bool("Deformed configuration");
    contact_deformed_safety_gap   = prm.get_double("Deformed safety gap");
    contact_displacement_smoothing =
      prm.get_integer("Displacement smoothing iterations");
    contact_deformed_refinement = prm.get("Deformed refinement");
    contact_deformed_scheme     = prm.get("Deformed scheme");
  }
  prm.leave_subsection();

  prm.enter_subsection("Contact");
  {
    contact_indentations = Utilities::string_to_double(
      Utilities::split_string_list(prm.get("Indentations")));
    young_modulus             = prm.get_double("Young modulus");
    poisson_ratio             = prm.get_double("Poisson ratio");
    contact_grid_cells        = prm.get_integer("Grid cells per side");
    contact_grid_half_width   = prm.get_double("Grid half width");
    elastic_model             = prm.get("Elastic model");
    contact_refinement_levels = prm.get_integer("Contact refinement levels");
    contact_refinement_radius = prm.get_double("Contact refinement radius");
    cap_height                = prm.get_double("Cap height");
    write_contact_fields      = prm.get_bool("Write fields");
    linearisation_iterations  = prm.get_integer("Linearisation iterations");
    linearisation_tolerance   = prm.get_double("Linearisation tolerance");
    linearisation_analysis    = prm.get_bool("Linearisation analysis");
    selective_extrapolation =
      prm.get("Linearisation extrapolation") == "selective";
  }
  prm.leave_subsection();

  // what's the order of parse_parameter calls?
  boundary_conditions.set_n_phi_components(n_components);
  bem_problem.set_n_phi_components(n_components);

  complex_problems.clear();
  std::vector<std::string> complex_problems_list =
    Utilities::split_string_list(prm.get("Complex components"));
  if (complex_problems_list.size())
    {
      for (unsigned int i = 0; i < complex_problems_list.size(); ++i)
        {
          std::istringstream key_reader(complex_problems_list[i]);
          types::manifold_id id;
          key_reader >> id;
          if (id)
            {
              Assert(
                complex_problems.count(id) == 0 &&
                  complex_problems.count(id - 1) == 0,
                ExcMessage(
                  "Found soperposition of real and imaginary components of complex problems"));
            }
          complex_problems.insert(id);
        }
    }

  for (auto i : complex_problems)
    {
      pcout << "Found complex problem " << i << ", " << (i + 1) << std::endl;
    }
}

template <int dim>
void
Driver<dim>::run()
{
  {
    Teuchos::TimeMonitor LocalTimer(*TotalTime);
    unsigned int         local_refinement_cycles = 0;
    {
      Teuchos::TimeMonitor LocalTimer(*MeshTime);
      // computational_domain.create_initial_mesh();
      computational_domain.body_material_ids = body_material_ids;
      computational_domain.read_domain();
      if (global_refinement)
        {
          computational_domain.refine_and_resize(computational_domain.n_cycles);
          // computational_domain.conditional_refine_and_resize(computational_domain.n_cycles);
        }
      else
        {
          // computational_domain.conditional_refine_and_resize(computational_domain.n_cycles);
          // local_refinement_cycles = 0;
          //  refine_and_resize() applies pre_global_refinements itself.  The
          //  following cycles are driven by the adaptive estimator below.
          computational_domain.refine_and_resize(initial_level);
          local_refinement_cycles = computational_domain.n_cycles;
        }

      computational_domain.update_triangulation();
    }

    if (mesh_only)
      {
        // The dense matrix costs about 18 bytes per entry once the Trilinos
        // column indices and container overhead are counted alongside the
        // doubles; that constant was measured on this build, not assumed.
        const types::global_dof_index cells =
          computational_domain.tria.n_active_cells();
        for (const unsigned int degree : {0u, 1u, 2u})
          {
            const types::global_dof_index dofs =
              cells * (degree + 1) * (degree + 1);
            computational_domain.pcout
              << "Mesh only: FE_DGQ(" << degree << ") would give " << dofs
              << " dofs, dense matrix about "
              << 18.0 * double(dofs) * double(dofs) / 1e9 << " GB" << std::endl;
          }
        return;
      }

    if (!body_material_ids.empty())
      obstacle_distance_study();
    else if (!motion_displacements.empty() ||
             !contact_deformable_material_ids.empty())
      {
        // Without Displacements the sweep has the one position of the grid
        // file.
        rigid_motion_sweep();
        if (!contact_deformable_material_ids.empty())
          contact_detection_study();
      }
    else
      {
        // Adaptive refinement keeps the near-field blocks of the pairs of cells
        // it does not refine.
        bem_problem.reuse_near_field = !global_refinement;
        for (unsigned int i = 0; i <= local_refinement_cycles; ++i)
          {
            {
              Teuchos::TimeMonitor LocalTimer(*SolveTime);
              bem_problem.reinit();
              MPI_Barrier(MPI_COMM_WORLD);
              solve_components();
            }

            if (!global_refinement && i < local_refinement_cycles)
              {
                // Compute error estimator and local refinement strategy
                MPI_Barrier(MPI_COMM_WORLD);
                bem_problem.adaptive_refinement(boundary_conditions.get_phi());
                computational_domain.update_triangulation(true);
                // PIBEM_KEEP_MESHES: the mesh of every adaptive cycle, as
                // mesh_cycle_<i>.inp.
                if (std::getenv("PIBEM_KEEP_MESHES") != nullptr &&
                    Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
                  {
                    std::ofstream out("mesh_cycle_" + std::to_string(i + 1) +
                                      ".inp");
                    GridOut().write_ucd(computational_domain.tria, out);
                  }
              }
          }

        output_components("");
      }

    /* sample output using the norm vectors
    if (boundary_conditions.n_phi_components() > 1)
      {
        const auto phi_comp_normed =
          Vector<double>(boundary_conditions.get_phi_components_norm());
        const auto dphi_dn =
          Vector<double>(boundary_conditions.get_dphi_dn_components_norm());

        if (!this_mpi_process)
          {
            // do something with it
            DataOut<dim - 1, DoFHandler<dim - 1, dim>> dataout_scalar;

            dataout_scalar.attach_dof_handler(bem_problem.dh);

            dataout_scalar.add_data_vector(
              phi_comp_normed,
              "phi",
              DataOut<dim - 1, DoFHandler<dim - 1, dim>>::type_dof_data);

            dataout_scalar.add_data_vector(
              dphi_dn,
              "dphi_dn",
              DataOut<dim - 1, DoFHandler<dim - 1, dim>>::type_dof_data);

            //dataout_scalar.add_data_vector(
            //  alpha,
            //  "alpha",
            //  DataOut<dim - 1, DoFHandler<dim - 1, dim>>::type_dof_data);

            dataout_scalar.build_patches(
              *bem_problem.mapping,
              bem_problem.mapping_degree,
              DataOut<dim - 1, DoFHandler<dim - 1, dim>>::curved_inner_cells);

            std::ofstream file_scalar("result_scalar_components_norm.vtu");

            dataout_scalar.write_vtu(file_scalar);
          }
        }
    */
    // }
  }
  // Write a summary of all timers
  Teuchos::TimeMonitor::summarize();
}

template <int dim>
void
Driver<dim>::solve_components()
{
  for (unsigned int i = 0; i < boundary_conditions.n_phi_components(); ++i)
    {
      boundary_conditions.set_current_phi_component(i);
      if (!complex_problems.count(i))
        {
          pcout << "solving for component " << i << std::endl;
          // this is a purely real problem
          boundary_conditions.solve_problem(i == 0);
        }
      else
        {
          pcout << "solving for components " << i << " real and " << i + 1
                << " imaginary" << std::endl;
          // this is a complex-valued problem
          boundary_conditions.solve_complex_problem(i == 0);

          ++i;
        }
      MPI_Barrier(MPI_COMM_WORLD);
    }

  boundary_conditions.set_current_phi_component(0);
}

template <int dim>
void
Driver<dim>::output_components(const std::string &suffix)
{
  for (unsigned int i = 0; i < boundary_conditions.n_phi_components(); ++i)
    {
      pcout << "output component " << i << std::endl;

      std::string filename = boundary_conditions.output_file_name;
      if (i)
        {
          filename += "_" + Utilities::int_to_string(i);
        }
      filename += suffix;

      boundary_conditions.set_current_phi_component(i);
      if (!complex_problems.count(i))
        {
          pcout << "error for component " << i << std::endl;
          boundary_conditions.compute_errors(false, true);
          boundary_conditions.output_results(filename);
        }
      else
        {
          pcout << "error for components " << i << " real and " << i + 1
                << " imaginary" << std::endl;
          boundary_conditions.compute_errors(true, true);
          boundary_conditions.output_results(filename);
        }
      if (i == 0)
        errors_of_component_0 = boundary_conditions.last_errors;
      if (complex_problems.count(i))
        {
          ++i;
          filename = boundary_conditions.output_file_name + "_" +
                     Utilities::int_to_string(i) + suffix;
          boundary_conditions.set_current_phi_component(i);
          boundary_conditions.compute_errors(true, false);
          boundary_conditions.output_results(filename);
        }
    }
  boundary_conditions.set_current_phi_component(0);
}

template <int dim>
void
Driver<dim>::rigid_motion_sweep()
{
  AssertThrow(global_refinement,
              ExcMessage("The rigid motion sweep needs Set Global Refinement "
                         "= true: the mesh stays fixed while the body moves."));
  AssertThrow(!moving_material_ids.empty(),
              ExcMessage("Rigid motion: Displacements or a Contact "
                         "detection are given, but no Moving material ids."));
  AssertThrow(motion_direction.norm() > 0,
              ExcMessage("Rigid motion: the Direction is zero."));
  const Tensor<1, dim> direction = motion_direction / motion_direction.norm();

  // One line per position: displacement, gap, the errors of component 0
  // against the exact solution and the steps of its linear solve.
  std::ofstream table;
  if (this_mpi_process == 0)
    {
      table.open(boundary_conditions.output_file_name + "_rigid_motion.txt");
      table << "# position displacement gap closest_x closest_y"
            << (dim == 3 ? " closest_z" : "")
            << " phi_nodes_linf phi_l2 dphi_dn_nodes_linf dphi_dn_l2 "
               "dphi_dn_relative_l2 solver_steps\n";
      table << std::setprecision(10);
    }

  // Without Displacements the problem is solved at the position of the grid
  // file only.
  const std::vector<double> displacements = motion_displacements.empty() ?
                                              std::vector<double>{0.} :
                                              motion_displacements;
  double displacement = 0;
  for (unsigned int k = 0; k < displacements.size(); ++k)
    {
      // The displacements are measured from the position of the grid file,
      // so the steps do not accumulate rounding.
      const double step = displacements[k] - displacement;
      if (step != 0)
        {
          computational_domain.translate_cells(moving_material_ids,
                                               step * direction);
          bem_problem.geometry_changed();
          displacement = displacements[k];
        }
      const auto [gap, closest] =
        computational_domain.gap_between(moving_material_ids);
      pcout << "====================================" << std::endl
            << "Rigid motion: position " << k << ", displacement "
            << displacement << ", gap " << gap << " at " << closest << std::endl
            << "====================================" << std::endl;
      AssertThrow(gap > 0,
                  ExcMessage("Rigid motion: the moving body touches or "
                             "penetrates the others at displacement " +
                             std::to_string(displacement) + "."));

      // Solve; with gap refinement, refine towards the gap and solve again
      // until no cell is refined or the cycles run out.
      for (unsigned int cycle = 0;; ++cycle)
        {
          {
            Teuchos::TimeMonitor LocalTimer(*SolveTime);
            bem_problem.reinit();
            MPI_Barrier(MPI_COMM_WORLD);
            solve_components();
          }
          if (cycle == gap_refinement_cycles ||
              (k > 0 && !gap_refinement_every_position))
            break;
          pcout << "  gap refinement cycle " << cycle + 1 << " of "
                << gap_refinement_cycles << std::endl;
          if (bem_problem.gap_refinement(boundary_conditions.get_dphi_dn(0),
                                         gap_refinement_material_ids,
                                         gap_refinement_ratio,
                                         gap_refinement_minimum,
                                         gap_refinement_curvature) == 0)
            break;
          computational_domain.update_triangulation(true);
          bem_problem.geometry_changed();
        }
      const unsigned int steps = bem_problem.last_solver_steps;

      output_components("_pos" + Utilities::int_to_string(k, 2));

      const auto &errors = errors_of_component_0;
      if (this_mpi_process == 0)
        {
          table << k << ' ' << displacement << ' ' << gap;
          for (unsigned int d = 0; d < dim; ++d)
            table << ' ' << closest[d];
          if (errors.valid)
            table << ' ' << errors.phi_nodes_linf << ' ' << errors.phi_l2 << ' '
                  << errors.dphi_dn_nodes_linf << ' ' << errors.dphi_dn_l2
                  << ' ' << errors.dphi_dn_relative_l2;
          else
            table << " nan nan nan nan nan";
          table << ' ' << steps << std::endl;
        }
    }
}

template <int dim>
void
Driver<dim>::contact_detection_study()
{
  if constexpr (dim != 3)
    AssertThrow(false, ExcMessage("The contact detection is 3d only."));
  else
    {
      AssertThrow(!contact_detection_indentations.empty() ||
                    !contact_forces.empty(),
                  ExcMessage("Contact detection: give Indentations or "
                             "Forces."));
      AssertThrow(young_modulus > 0 && poisson_ratio < 0.5,
                  ExcMessage("Contact detection: the Young modulus must be "
                             "positive and the Poisson ratio below 0.5."));
      const std::string &name = boundary_conditions.output_file_name;
      auto              &tria = computational_domain.tria;
      constexpr double   infinity = std::numeric_limits<double>::infinity();
      const auto        &rigid      = moving_material_ids;
      const auto        &deformable = contact_deformable_material_ids;
      std::set<types::material_id> both(rigid);
      both.insert(deformable.begin(), deformable.end());

      // The normal of the deformable surface points against the motion of
      // the rigid body. The two tangents are its coordinates, in which the
      // half-space model works.
      const Tensor<1, 3> direction = motion_direction / motion_direction.norm();
      const Tensor<1, 3> normal    = -direction;
      Tensor<1, 3>       first;
      first[std::abs(normal[0]) < 0.9 ? 0 : 1] = 1;
      first -= (first * normal) * normal;
      first /= first.norm();
      const Tensor<1, 3> second = cross_product_3d(normal, first);

      // 1. dphi_dn at the centre of every cell at the last position, and
      //    the estimated gap of every cell (the further approach at which
      //    the cell touches the other body) by one of three estimates:
      //    - linear_extrapolation: a second solve on the same mesh with the
      //      rigid body moved back by the probe step; the line through the
      //      two values of dphi_dn gives the approach at which dphi_dn
      //      reaches zero. The step is a tenth of the screening length
      //      1 / kappa: dphi_dn = kappa tanh(kappa g / 2) is then close to
      //      linear between the two positions, and the difference of the
      //      two values is still large against the errors of the solution.
      //      This is the distance along the motion.
      //    - 1d_approximation: the gap of the one-dimensional solution
      //      between parallel walls, g = (2 / kappa) artanh(dphi_dn / kappa),
      //      from the one solve.
      //    - curvature_correction: g from GapModel with the curvature of the
      //      cell, the other surface taken as a plane
      //      (BEMProblem::estimate_cell_gaps()).
      //    The two formulas give the gap normal to the surfaces, which is
      //    taken as the distance along the motion.
      const double contact_probe_step = 0.1 / bem_problem.screened_kappa;
      const bool   extrapolate        = contact_gap_estimate == "linear_extrapolation";
      // dphi_dn at the cell centres and the estimated gap of every active
      // cell, from the solution of the configuration as it is now; with the
      // linear extrapolation, after a second solve with the rigid body moved
      // back by the probe step. Indexed by active_cell_index().
      // With the Kelvin model, also the direction of the gradient of phi at
      // every cell, along which the contact pressure acts: phi = 1 on the
      // surface, so the gradient is normal to it, grad phi = dphi_dn n, and
      // its direction is that of the mean of the nodal normals of the cell
      // in the configuration of the solve (oriented later, into the
      // deformable body).
      // Elastic model = bem: also the estimated gap and the direction of the
      // gradient of phi at every vertex of the deformable body, from the
      // nodal dphi_dn and normals, indexed by vertex index (infinity and zero
      // elsewhere).
      struct Estimate
      {
        std::vector<double>       flux, flux_back, estimated_gap;
        std::vector<Tensor<1, 3>> push;
        std::vector<double>       vertex_gap;
        std::vector<Tensor<1, 3>> vertex_push;
      };
      // The Signorini problem is on the vertices of the deformable body with
      // the half-space and the bem models (with the Kelvin model it is on
      // the cells): the estimate then also gives the estimated gap of every
      // vertex.
      const bool signorini_on_vertices = elastic_model != "kelvin";
      const auto cell_normals = [&]() {
        const Vector<double> normals(bem_problem.vector_normals_solution);
        const auto          &fe = bem_problem.gradient_dh.get_fe();
        std::vector<Tensor<1, 3>>            result(tria.n_active_cells());
        std::vector<types::global_dof_index> dofs(fe.n_dofs_per_cell());
        for (const auto &cell : bem_problem.gradient_dh.active_cell_iterators())
          {
            cell->get_dof_indices(dofs);
            Tensor<1, 3> n;
            for (unsigned int i = 0; i < dofs.size(); ++i)
              n[fe.system_to_component_index(i).first] += normals[dofs[i]];
            if (n.norm() > 0)
              n /= n.norm();
            result[cell->active_cell_index()] = n;
          }
        return result;
      };
      const auto estimate_gaps = [&]() {
        Estimate estimate;
        if (elastic_model != "half-space")
          estimate.push = cell_normals();
        estimate.flux =
          bem_problem.cell_centre_values(boundary_conditions.get_dphi_dn(0));
        estimate.flux_back.assign(estimate.flux.size(),
                                  std::numeric_limits<double>::quiet_NaN());
        estimate.estimated_gap.assign(estimate.flux.size(), infinity);
        if (extrapolate)
          {
            pcout << "\n  Contact detection: the rigid body moves back by "
                  << contact_probe_step
                  << " for a second solve on the same mesh" << std::endl;
            computational_domain.translate_cells(rigid,
                                                 -contact_probe_step *
                                                   direction);
            bem_problem.geometry_changed();
            {
              Teuchos::TimeMonitor LocalTimer(*SolveTime);
              bem_problem.reinit();
              MPI_Barrier(MPI_COMM_WORLD);
              solve_components();
            }
            estimate.flux_back = bem_problem.cell_centre_values(
              boundary_conditions.get_dphi_dn(0));
            computational_domain.translate_cells(rigid,
                                                 contact_probe_step *
                                                   direction);
            bem_problem.geometry_changed();
            for (unsigned int i = 0; i < estimate.flux.size(); ++i)
              if (estimate.flux_back[i] > estimate.flux[i])
                estimate.estimated_gap[i] = estimate.flux[i] * contact_probe_step /
                                    (estimate.flux_back[i] - estimate.flux[i]);
          }
        else
          {
            const auto gaps = bem_problem.estimate_cell_gaps(
              boundary_conditions.get_dphi_dn(0),
              both,
              contact_gap_estimate == "curvature_correction");
            for (unsigned int i = 0; i < gaps.size(); ++i)
              estimate.estimated_gap[i] = gaps[i].gap;
            if (signorini_on_vertices)
              {
                // The gap of every vertex of the deformable body from its
                // dphi_dn, with the curvature correction the mean curvature
                // of the cells about it, weighted by their areas.
                const Vector<double> flux(boundary_conditions.get_dphi_dn(0));
                const Vector<double> normals(
                  bem_problem.vector_normals_solution);
                const double kappa = bem_problem.screened_kappa;
                std::vector<double> value(tria.n_vertices(), 0.),
                  curvature(tria.n_vertices(), 0.),
                  weight(tria.n_vertices(), 0.);
                std::vector<char> on_body(tria.n_vertices(), 0);
                estimate.vertex_gap.assign(tria.n_vertices(), infinity);
                estimate.vertex_push.assign(tria.n_vertices(), Tensor<1, 3>());
                for (const auto &cell : bem_problem.dh.active_cell_iterators())
                  if (deformable.count(cell->material_id()))
                    for (const unsigned int v : cell->vertex_indices())
                      {
                        const unsigned int index = cell->vertex_index(v);
                        on_body[index]           = 1;
                        value[index] = flux(cell->vertex_dof_index(v, 0));
                        curvature[index] +=
                          cell->measure() *
                          gaps[cell->active_cell_index()].cell_curv;
                        weight[index] += cell->measure();
                      }
                for (const auto &cell :
                     bem_problem.gradient_dh.active_cell_iterators())
                  if (deformable.count(cell->material_id()))
                    for (const unsigned int v : cell->vertex_indices())
                      for (unsigned int d = 0; d < 3; ++d)
                        estimate.vertex_push[cell->vertex_index(v)][d] =
                          normals(cell->vertex_dof_index(v, d));
                for (unsigned int index = 0; index < tria.n_vertices();
                     ++index)
                  if (on_body[index])
                    {
                      const double cell_curv =
                        contact_gap_estimate == "curvature_correction" ?
                          curvature[index] / weight[index] :
                          0.;
                      const double gap =
                        GapModel::gap(value[index], kappa, cell_curv);
                      estimate.vertex_gap[index] =
                        gap > 1 / kappa ? infinity : gap;
                      Tensor<1, 3> &push = estimate.vertex_push[index];
                      if (push.norm() > 0)
                        push /= push.norm();
                    }
              }
          }
        AssertThrow(!signorini_on_vertices || !extrapolate,
                    ExcMessage("Elastic model = half-space or bem needs Gap estimate = "
                               "1d_approximation or curvature_correction."));
        // Beyond the screening length 1 / kappa dphi_dn is close to kappa
        // and hardly changes: the extrapolated line is not reliable there
        // (and far cells, where the change is at the level of the errors of
        // the solution, get arbitrary values). Such cells are taken never to
        // touch, with every estimate.
        for (double &gap : estimate.estimated_gap)
          if (gap > 1 / bem_problem.screened_kappa)
            gap = infinity;
        return estimate;
      };

      // 2. The cells of both bodies, described in the same way. With the
      //    linear extrapolation, a cell whose dphi_dn does not decrease as
      //    the body approaches never touches.
      struct ContactCell
      {
        unsigned int index;  // active cell index
        CellId       id;     // to find the cell after a refinement
        bool         is_deformable;
        Point<3>     centre;
        double       flux, flux_back;  // dphi_dn here and moved back
        double       estimated_gap;    // approach at which dphi_dn = 0
        double       area;
        double       projected_area;  // on the plane normal to the motion
        // The bounding rectangle and the centre in the coordinates of the
        // deformable surface, for its compliance.
        double x1, x2, y1, y2, x, y;
        bool   normal_to_motion;
        // Kelvin model: the unit direction along which a pressure on the
        // cell pushes the deformable body (from the gradient of phi).
        Tensor<1, 3> push;
      };
      // The cells of the mesh as it is now, which must be the undeformed
      // configuration, with the estimated gaps of the estimate.
      const auto build_cells = [&](const Estimate &estimate) {
        std::vector<ContactCell> result;
        for (const auto &cell : tria.active_cell_iterators())
          {
            if (both.count(cell->material_id()) == 0)
              continue;
            ContactCell c;
            c.index         = cell->active_cell_index();
            c.id            = cell->id();
            c.is_deformable = deformable.count(cell->material_id()) > 0;
            c.centre        = cell->center();
            c.flux          = estimate.flux[c.index];
            c.flux_back     = estimate.flux_back[c.index];
            c.estimated_gap         = estimate.estimated_gap[c.index];
            if (!estimate.push.empty())
              c.push = estimate.push[c.index];
            c.area          = cell->measure();
            // Half the cross product of the diagonals is the vector area of
            // a flat quadrilateral.
            c.projected_area =
              std::abs(cross_product_3d(cell->vertex(3) - cell->vertex(0),
                                        cell->vertex(2) - cell->vertex(1)) *
                       direction) /
              2;
            c.x1 = c.y1 = infinity;
            c.x2 = c.y2        = -infinity;
            c.normal_to_motion = true;
            for (const unsigned int v : cell->vertex_indices())
              {
                const Tensor<1, 3> r = cell->vertex(v) - Point<3>();
                c.x1                 = std::min(c.x1, r * first);
                c.x2                 = std::max(c.x2, r * first);
                c.y1                 = std::min(c.y1, r * second);
                c.y2                 = std::max(c.y2, r * second);
                c.normal_to_motion =
                  c.normal_to_motion &&
                  std::abs((cell->vertex(v) - c.centre) * normal) <
                    1e-8 * cell->diameter();
              }
            c.x = (c.centre - Point<3>()) * first;
            c.y = (c.centre - Point<3>()) * second;
            result.push_back(c);
          }
        return result;
      };
      const Estimate           initial_estimate = estimate_gaps();
      std::vector<ContactCell> cells            = build_cells(initial_estimate);

      // The first contact: the smallest estimated gap, over both bodies.
      double       first_contact = infinity;
      unsigned int first_cell  = 0;
      for (unsigned int i = 0; i < cells.size(); ++i)
        if (cells[i].estimated_gap < first_contact)
          {
            first_contact = cells[i].estimated_gap;
            first_cell  = i;
          }
      // Elastic model = half-space or bem: the Signorini problem is on the
      // vertices, so the first contact is the smallest estimated gap of the
      // vertices of the deformable body, if smaller.
      if (signorini_on_vertices)
        for (const double gap : initial_estimate.vertex_gap)
          first_contact = std::min(first_contact, gap);
      AssertThrow(std::isfinite(first_contact),
                  ExcMessage("Contact detection: dphi_dn decreases nowhere "
                             "as the bodies approach."));

      // The rigid body as a sphere, from the vertices of its cells, and the
      // deformable surface as the plane through its cell that touches first:
      // the exact estimated gaps that the detection is compared with.
      // The least-squares fit of |x|^2 = 2 c . x + (R^2 - |c|^2) is linear in
      // c and in the last term, and does not depend on how the vertices are
      // distributed.
      Point<3> body_centre;
      double   body_radius = 0;
      {
        FullMatrix<double> normal_matrix(4, 4);
        Vector<double>     right_hand_side(4), solution(4);
        std::vector<char>  seen(tria.n_vertices(), 0);
        for (const auto &cell : tria.cell_iterators())
          if (rigid.count(cell->material_id()))
            for (const unsigned int v : cell->vertex_indices())
              if (!seen[cell->vertex_index(v)])
                {
                  seen[cell->vertex_index(v)] = 1;
                  const Point<3>               &x = cell->vertex(v);
                  const std::array<double, 4> row{
                    {2 * x[0], 2 * x[1], 2 * x[2], 1.}};
                  for (unsigned int i = 0; i < 4; ++i)
                    {
                      for (unsigned int j = 0; j < 4; ++j)
                        normal_matrix(i, j) += row[i] * row[j];
                      right_hand_side(i) += row[i] * x.norm_square();
                    }
                }
        normal_matrix.gauss_jordan();
        normal_matrix.vmult(solution, right_hand_side);
        body_centre = Point<3>(solution(0), solution(1), solution(2));
        body_radius =
          std::sqrt(solution(3) + (body_centre - Point<3>()).norm_square());
      }
      double level = 0, level_gap = infinity;
      for (const auto &c : cells)
        if (c.is_deformable && c.normal_to_motion && c.estimated_gap < level_gap)
          {
            level_gap = c.estimated_gap;
            level       = (c.centre - Point<3>()) * normal;
          }
      AssertThrow(level_gap < infinity,
                  ExcMessage("Contact detection: no cell of the deformable "
                             "body normal to the motion comes closer."));
      // The exact estimated gap of a cell, along the motion: from a
      // deformable cell the distance to the sphere, from a rigid cell the
      // distance to the plane.
      const auto exact_gap = [&](const ContactCell &c) {
        if (!c.is_deformable)
          return (c.centre - Point<3>()) * normal - level;
        const Tensor<1, 3> r       = body_centre - c.centre;
        const double       along   = r * normal;
        const double       lateral = (r - along * normal).norm_square();
        return lateral < body_radius * body_radius ?
                 along - std::sqrt(body_radius * body_radius - lateral) :
                 infinity;
      };

      // Hertz: a rigid sphere of radius R on an elastic half-space, pushed
      // by the indentation d beyond the first contact:
      // F = 4/3 E* sqrt(R) d^(3/2), a = sqrt(R d), p0 = 3 F / (2 pi a^2).
      // R is the radius of the fitted sphere.
      const double modulus = young_modulus / (1 - poisson_ratio * poisson_ratio);
      const double hertz_R = body_radius;
      const auto   hertz_indentation = [&](const double force) {
        return std::pow(3 * force / (4 * modulus * std::sqrt(hertz_R)), 2. / 3);
      };

      unsigned int n_rigid = 0;
      for (const auto &c : cells)
        n_rigid += !c.is_deformable;
      pcout << "\n==================== Contact detection ===================="
            << "\n  " << cells.size() << " cells: " << n_rigid
            << " of the rigid body, " << cells.size() - n_rigid
            << " of the deformable one"
            << "\n  gap estimate: " << contact_gap_estimate
            << "\n  first contact at the approach " << first_contact << ", at "
            << cells[first_cell].centre << " (on the "
            << (cells[first_cell].is_deformable ? "deformable" : "rigid")
            << " body, dphi_dn " << cells[first_cell].flux << " here and "
            << cells[first_cell].flux_back << " moved back); exact "
            << exact_gap(cells[first_cell])
            << "\n  the vertices of the rigid body fit a sphere of radius "
            << body_radius << " centred at " << body_centre
            << "\n  effective modulus E / (1 - nu^2) = " << modulus
            << std::endl;

      // 3'. The Kelvin model (Elastic model = kelvin): the deformable body as
      //     a finite elastic body, by Kelvin's boundary elements on its own
      //     cells of the mesh (KelvinCollocation), built on the undeformed
      //     mesh and again after every refinement. Its cells whose outward
      //     normal points along the motion, the face away from the contact,
      //     are clamped (zero displacement); the others are free of traction
      //     except for the contact pressure.
      const bool                         use_kelvin = elastic_model == "kelvin";
      // Elastic model = bem: the elastic problem of BEMProblem, on the nodes
      // of the deformable body, set up on the undeformed mesh and again
      // after every refinement. Its nodes whose outward normal points along
      // the motion are clamped.
      const bool use_elastic_bem = elastic_model == "bem";
      // Either finite body model.
      const bool use_body = use_kelvin || use_elastic_bem;
      const MappingQ<2, 3>               kelvin_mapping(1);
      std::unique_ptr<KelvinCollocation> kelvin;
      // The Kelvin cell of every active cell, -1 for the cells of the rigid
      // body.
      std::vector<int> kelvin_index;
      // Whether each Kelvin cell is clamped.
      std::vector<bool> kelvin_clamped;
      const auto       build_kelvin = [&]() {
        if (use_elastic_bem)
          {
            Teuchos::TimeMonitor LocalTimer(*SolveTime);
            bem_problem.setup_elastic_problem(deformable,
                                              young_modulus,
                                              poisson_ratio);
            bem_problem.assemble_elastic_system();
            const auto       &nodes = bem_problem.elastic_nodes;
            std::vector<bool> clamped(nodes.size());
            unsigned int      n_clamped = 0;
            for (unsigned int n = 0; n < nodes.size(); ++n)
              {
                clamped[n] = nodes[n].normal * direction > 0.5;
                n_clamped += clamped[n];
              }
            bem_problem.factorize_elastic_system(clamped);
            pcout << "  Elastic BEM of the deformable body: " << nodes.size()
                  << " nodes, " << n_clamped << " clamped" << std::endl;
            return;
          }
        if (!use_kelvin)
          return;
        Teuchos::TimeMonitor LocalTimer(*SolveTime);
        kelvin = std::make_unique<KelvinCollocation>(
          tria, kelvin_mapping, young_modulus, poisson_ratio, deformable);
        kelvin_index.assign(tria.n_active_cells(), -1);
        int k = 0;
        for (const auto &cell : tria.active_cell_iterators())
          if (deformable.count(cell->material_id()))
            kelvin_index[cell->active_cell_index()] = k++;
        kelvin->assemble();
        std::vector<bool> clamped(kelvin->n_cells());
        unsigned int      n_clamped = 0;
        for (unsigned int i = 0; i < kelvin->n_cells(); ++i)
          {
            clamped[i] = kelvin->normal(i) * direction > 0.5;
            n_clamped += clamped[i];
          }
        kelvin->factorize(clamped);
        kelvin_clamped = clamped;
        pcout << "  Kelvin model of the deformable body: "
              << kelvin->n_cells() << " cells, " << n_clamped << " clamped"
              << std::endl;
      };
      // The direction of every deformable cell into the body: that of the
      // gradient of phi from the last solve, turned into the body (against
      // the outward normal of its undeformed cell); where no solve gave it
      // yet, as after a refinement, minus the outward normal.
      const auto orient_push = [&](std::vector<ContactCell> &all) {
        if (!use_body)
          return;
        for (auto &c : all)
          if (c.is_deformable)
            {
              const Tensor<1, 3> outward =
                use_kelvin ? kelvin->normal(kelvin_index[c.index]) :
                             bem_problem.elastic_cell_normal(c.index);
              if (c.push.norm() == 0)
                c.push = -outward;
              else if (c.push * outward > 0)
                c.push = -c.push;
            }
      };
      build_kelvin();
      orient_push(cells);
      // Elastic model = bem: the estimated gap and the direction of the
      // pressure of every vertex of the deformable body, for the Signorini
      // problem on its nodes. The direction is turned into the body, against
      // the outward normal of the node of the vertex; where no solve gave it
      // yet, as at the new vertices of a refinement, it is minus that normal.
      std::vector<double>       vertex_gap;
      std::vector<Tensor<1, 3>> vertex_push;
      const auto                orient_vertex_push = [&]() {
        vertex_push.resize(tria.n_vertices());
        for (unsigned int v = 0; v < tria.n_vertices(); ++v)
          {
            const unsigned int n = bem_problem.elastic_vertex_node[v];
            if (n == numbers::invalid_unsigned_int)
              continue;
            const Tensor<1, 3> &outward = bem_problem.elastic_nodes[n].normal;
            if (vertex_push[v].norm() == 0)
              vertex_push[v] = -outward;
            else if (vertex_push[v] * outward > 0)
              vertex_push[v] = -vertex_push[v];
          }
      };
      if (signorini_on_vertices)
        vertex_gap = initial_estimate.vertex_gap;
      if (use_elastic_bem)
        {
          vertex_push = initial_estimate.vertex_push;
          orient_vertex_push();
        }
      if (use_body)
        {
          // The check of the orientation: on the deformable cells normal to
          // the motion, the push should be the direction of the motion.
          double       mean = 0;
          unsigned int n    = 0;
          for (const auto &c : cells)
            if (c.is_deformable && c.normal_to_motion &&
                c.estimated_gap < infinity)
              {
                mean += c.push * direction;
                ++n;
              }
          pcout << "  mean of push . direction on the deformable cells near "
                   "the contact: "
                << (n > 0 ? mean / n : 0.) << " (1 expected)" << std::endl;
        }

      // 3. The Boussinesq compliance of the deformable body: the
      //    displacement into it at (x, y) under a unit pressure on cell j is
      //    the integral of 1 / r over the cell divided by pi E*.
      const auto compliance =
        [&](const double x, const double y, const ContactCell &j) {
          return HalfSpaceContact::rectangle_integral(j.x1 - x,
                                                      j.x2 - x,
                                                      j.y1 - y,
                                                      j.y2 - y) /
                 (numbers::PI * modulus);
        };
      struct Contact
      {
        // Positions in cells of the flagged deformable cells, the unknowns
        // of the Signorini problem; the pressure of every cell of cells.
        std::vector<unsigned int>  candidates;
        std::vector<double>        pressure;
        HalfSpaceContact::Solution solution;
        unsigned int               flagged_rigid = 0, flagged_deformable = 0;
        unsigned int               tilted        = 0;
        // Kelvin model: the displacement of every Kelvin cell under the
        // pressure.
        std::vector<Tensor<1, 3>> cell_u;
        // Elastic model = bem: the displacement of every elastic node.
        std::vector<Tensor<1, 3>> node_u;
        // Elastic model = half-space: the pressure as uniform pressures on
        // the quarters of the cells of the deformable surface (x1, x2, y1,
        // y2, pressure), the bilinear pressure between the vertices taken
        // at the centre of each quarter.
        std::vector<std::array<double, 5>> quarters;
      };
      // Elastic model = bem: the Signorini problem on the nodes of the
      // deformable body. The candidates are the nodes (not hanging, not
      // clamped) whose vertex has an estimated gap below the approach; the
      // gap of each is taken along its push, its area is the integral of its
      // shape function projected on the plane normal to the motion, and the
      // compliance is push_a . u_a under a unit nodal traction along push_b
      // at b. The pressure of a cell is then the mean of the pressures of its
      // vertices (that of a hanging vertex interpolated from its edge), and
      // the cells with a positive pressure are the candidates of the
      // contact, for the reaction on the rigid body and the pressure field.
      const auto solve_contact_on_nodes = [&](Contact     &contact,
                                              const double approach) {
        const auto &nodes = bem_problem.elastic_nodes;
        std::vector<unsigned int> on_nodes, at_vertices;
        for (unsigned int v = 0; v < tria.n_vertices(); ++v)
          {
            const unsigned int n = bem_problem.elastic_vertex_node[v];
            if (n != numbers::invalid_unsigned_int &&
                nodes[n].constraints.empty() &&
                !bem_problem.elastic_dirichlet[n] && vertex_gap[v] < approach)
              {
                on_nodes.push_back(n);
                at_vertices.push_back(v);
              }
          }
        const unsigned int        m     = on_nodes.size();
        const std::vector<double> areas = bem_problem.elastic_node_areas(direction);
        std::vector<double>       gap0(m), area(m);
        std::vector<Tensor<1, 3>> pushes(m);
        for (unsigned int a = 0; a < m; ++a)
          {
            pushes[a] = vertex_push[at_vertices[a]];
            gap0[a]   = (vertex_gap[at_vertices[a]] - approach) *
                      (pushes[a] * direction);
            area[a] = areas[on_nodes[a]];
          }
        std::vector<Tensor<1, 3>> load(nodes.size());
        if (m > 0)
          {
            const auto response =
              bem_problem.elastic_node_responses(on_nodes, pushes, on_nodes);
            FullMatrix<double> matrix(m, m);
            for (unsigned int a = 0; a < m; ++a)
              for (unsigned int b = 0; b < m; ++b)
                matrix(a, b) = pushes[a] * response[b][a];
            contact.solution = solve_signorini(
              [&](const unsigned int a, const unsigned int b) {
                return matrix(a, b);
              },
              gap0,
              area,
              false);
            for (unsigned int a = 0; a < m; ++a)
              load[on_nodes[a]] = contact.solution.pressure[a] * pushes[a];
            unsigned int peak = 0;
            for (unsigned int a = 0; a < m; ++a)
              if (contact.solution.pressure[a] > contact.solution.pressure[peak])
                peak = a;
            pcout << "      nodal Signorini: " << m << " candidates, largest "
                     "pressure "
                  << contact.solution.pressure[peak] << " at "
                  << tria.get_vertices()[at_vertices[peak]] << " (gap "
                  << vertex_gap[at_vertices[peak]] << ", push "
                  << pushes[peak] << ", area " << area[peak] << ")"
                  << std::endl;
          }
        else
          contact.solution.converged = true;
        std::vector<Tensor<1, 3>> traction;
        bem_problem.solve_elastic_system(load, contact.node_u, traction);

        // The pressure of every node, of every vertex and of every cell.
        std::vector<double> node_pressure(nodes.size(), 0.);
        for (unsigned int a = 0; a < m; ++a)
          node_pressure[on_nodes[a]] = contact.solution.pressure[a];
        for (unsigned int n = 0; n < nodes.size(); ++n)
          for (const auto &[master, weight] : nodes[n].constraints)
            node_pressure[n] += weight * node_pressure[master];
        for (unsigned int i = 0; i < cells.size(); ++i)
          if (cells[i].is_deformable)
            {
              const auto cell = tria.create_cell_iterator(cells[i].id);
              double     sum  = 0;
              for (const unsigned int v : cell->vertex_indices())
                sum += node_pressure
                  [bem_problem.elastic_vertex_node[cell->vertex_index(v)]];
              contact.pressure[i] = sum / cell->n_vertices();
              if (contact.pressure[i] > 0)
                contact.candidates.push_back(i);
            }
      };
      // Elastic model = half-space: the Signorini problem on the vertices of
      // the deformable surface (its cells normal to the motion), with the
      // Boussinesq compliance. The unknowns are the pressures of the
      // vertices, not hanging, whose estimated gap is below the approach. The
      // pressure of a cell is the mean of the pressures of its vertices (a
      // hanging vertex takes the mean of the two ends of its edge), uniform
      // on the rectangle of the cell. In the compliance the pressure is
      // instead bilinear between the vertices of the cell: each cell is cut
      // into four quarters, each with the uniform pressure of the bilinear
      // field at its centre (a pressure that alternates in sign from one
      // vertex to the next has a zero mean on every cell, but not on the
      // quarters). So the compliance of a vertex a to the pressure of a
      // vertex b is the displacement at a under the quarters about b, each
      // weighted by the share of b in its pressure; the area of b is the sum
      // of the areas of these quarters, weighted in the same way, so that the
      // force is the sum of the pressures of the vertices times their
      // areas. The pressure acts along the motion, and the gap is the
      // estimated gap of the vertex less the approach. The cells with a
      // positive pressure are then the candidates of the contact, for the
      // reaction on the rigid body and the pressure field.
      const auto solve_contact_on_vertices = [&](Contact     &contact,
                                                 const double approach) {
        // The two ends of the edge of every hanging vertex.
        std::map<unsigned int, std::array<unsigned int, 2>> hanging;
        for (const auto &cell : tria.active_cell_iterators())
          if (deformable.count(cell->material_id()))
            for (const unsigned int f : cell->face_indices())
              if (cell->face(f)->has_children())
                hanging[cell->face(f)->child(0)->vertex_index(1)] = {
                  {cell->face(f)->vertex_index(0),
                   cell->face(f)->vertex_index(1)}};
        // Adds the weights of the vertices, not hanging, that give the
        // pressure of the vertex v, times w.
        const std::function<void(unsigned int,
                                 double,
                                 std::map<unsigned int, double> &)>
          add_weights = [&](const unsigned int              v,
                            const double                    w,
                            std::map<unsigned int, double> &weights) {
            const auto found = hanging.find(v);
            if (found == hanging.end())
              weights[v] += w;
            else
              for (const unsigned int end : found->second)
                add_weights(end, w / 2, weights);
          };
        // The cells of the deformable surface, with the weight of every
        // vertex in their pressure; their quarters (x1, x2, y1, y2) and the
        // weight of every vertex in the pressure of each, the bilinear shape
        // function of the vertex at the centre of the quarter.
        std::vector<unsigned int>                   surface;
        std::vector<std::map<unsigned int, double>> weights;
        std::vector<std::array<double, 4>>          quarters;
        std::vector<std::map<unsigned int, double>> quarter_weights;
        for (unsigned int i = 0; i < cells.size(); ++i)
          if (cells[i].is_deformable && cells[i].normal_to_motion)
            {
              const auto cell = tria.create_cell_iterator(cells[i].id);
              const ContactCell &c = cells[i];
              std::map<unsigned int, double> w;
              for (const unsigned int v : cell->vertex_indices())
                add_weights(cell->vertex_index(v), 1. / cell->n_vertices(), w);
              const double xm = (c.x1 + c.x2) / 2, ym = (c.y1 + c.y2) / 2;
              for (const auto &[qx1, qx2] :
                   {std::make_pair(c.x1, xm), std::make_pair(xm, c.x2)})
                for (const auto &[qy1, qy2] :
                     {std::make_pair(c.y1, ym), std::make_pair(ym, c.y2)})
                  {
                    const double xc = (qx1 + qx2) / 2, yc = (qy1 + qy2) / 2;
                    std::map<unsigned int, double> qw;
                    for (const unsigned int v : cell->vertex_indices())
                      {
                        const Tensor<1, 3> r = cell->vertex(v) - Point<3>();
                        const double shape =
                          std::max(0., 1 - std::abs(r * first - xc) /
                                             (c.x2 - c.x1)) *
                          std::max(0., 1 - std::abs(r * second - yc) /
                                             (c.y2 - c.y1));
                        add_weights(cell->vertex_index(v), shape, qw);
                      }
                    quarters.push_back({{qx1, qx2, qy1, qy2}});
                    quarter_weights.push_back(std::move(qw));
                  }
              surface.push_back(i);
              weights.push_back(std::move(w));
            }
        // The candidates: the vertices of these cells whose estimated gap is
        // below the approach.
        std::vector<unsigned int>           at_vertices;
        std::map<unsigned int, unsigned int> candidate_of;
        for (const auto &w : weights)
          for (const auto &[v, weight] : w)
            if (v < vertex_gap.size() && vertex_gap[v] < approach &&
                candidate_of.count(v) == 0)
              {
                candidate_of[v] = at_vertices.size();
                at_vertices.push_back(v);
              }
        const unsigned int m = at_vertices.size();
        const auto        &vertices = tria.get_vertices();
        std::vector<double> x(m), y(m), gap0(m), area(m, 0.);
        for (unsigned int a = 0; a < m; ++a)
          {
            x[a]    = (vertices[at_vertices[a]] - Point<3>()) * first;
            y[a]    = (vertices[at_vertices[a]] - Point<3>()) * second;
            gap0[a] = vertex_gap[at_vertices[a]] - approach;
          }
        FullMatrix<double> matrix(m, m);
        for (unsigned int k = 0; k < quarters.size(); ++k)
          {
            std::vector<std::pair<unsigned int, double>> on_quarter;
            for (const auto &[v, weight] : quarter_weights[k])
              if (candidate_of.count(v))
                on_quarter.emplace_back(candidate_of[v], weight);
            if (on_quarter.empty())
              continue;
            const auto &[qx1, qx2, qy1, qy2] = quarters[k];
            for (const auto &[b, weight] : on_quarter)
              area[b] += weight * (qx2 - qx1) * (qy2 - qy1);
            for (unsigned int a = 0; a < m; ++a)
              {
                const double u =
                  HalfSpaceContact::rectangle_integral(qx1 - x[a],
                                                       qx2 - x[a],
                                                       qy1 - y[a],
                                                       qy2 - y[a]) /
                  (numbers::PI * modulus);
                for (const auto &[b, weight] : on_quarter)
                  matrix(a, b) += weight * u;
              }
          }
        if (m > 0)
          {
            contact.solution = solve_signorini(
              [&](const unsigned int a, const unsigned int b) {
                return matrix(a, b);
              },
              gap0,
              area,
              false);
            unsigned int peak = 0;
            for (unsigned int a = 0; a < m; ++a)
              if (contact.solution.pressure[a] > contact.solution.pressure[peak])
                peak = a;
            pcout << "      Signorini on the vertices: " << m
                  << " candidates, largest pressure "
                  << contact.solution.pressure[peak] << " at "
                  << vertices[at_vertices[peak]] << " (gap "
                  << vertex_gap[at_vertices[peak]] << ", area " << area[peak]
                  << ")" << std::endl;
          }
        else
          contact.solution.converged = true;
        // The pressure of every cell of the deformable surface.
        for (unsigned int k = 0; k < surface.size(); ++k)
          {
            double p = 0;
            for (const auto &[v, weight] : weights[k])
              if (candidate_of.count(v))
                p += weight * contact.solution.pressure[candidate_of[v]];
            contact.pressure[surface[k]] = p;
            if (p > 0)
              contact.candidates.push_back(surface[k]);
          }
        // The pressure of every quarter.
        for (unsigned int k = 0; k < quarters.size(); ++k)
          {
            double p = 0;
            for (const auto &[v, weight] : quarter_weights[k])
              if (candidate_of.count(v))
                p += weight * contact.solution.pressure[candidate_of[v]];
            if (p > 0)
              contact.quarters.push_back({{quarters[k][0],
                                           quarters[k][1],
                                           quarters[k][2],
                                           quarters[k][3],
                                           p}});
          }
      };
      // Detection, the same on both bodies: at the approach delta, every
      // cell whose estimated gap is below delta is flagged. The pressure
      // on the flagged deformable cells solves the Signorini conditions,
      // with the gap (estimated gap - delta) along the motion; each flagged rigid
      // cell takes the pressure of the deformable cell under its centre, as
      // the reaction.
      const auto solve_contact = [&](const double approach) {
        Contact contact;
        contact.pressure.assign(cells.size(), 0.);
        for (unsigned int i = 0; i < cells.size(); ++i)
          if (cells[i].estimated_gap < approach)
            {
              if (!cells[i].is_deformable)
                ++contact.flagged_rigid;
              else
                {
                  ++contact.flagged_deformable;
                  if (signorini_on_vertices)
                    continue;
                  if (cells[i].normal_to_motion || use_body)
                    contact.candidates.push_back(i);
                  else
                    ++contact.tilted;
                }
            }
        if (use_elastic_bem)
          solve_contact_on_nodes(contact, approach);
        else if (signorini_on_vertices)
          solve_contact_on_vertices(contact, approach);
        else
          {
            const unsigned int  n = contact.candidates.size();
            std::vector<double> gap0(n), area(n);
            for (unsigned int a = 0; a < n; ++a)
              {
                const ContactCell &c = cells[contact.candidates[a]];
                gap0[a]              = c.estimated_gap - approach;
                area[a]              = (c.x2 - c.x1) * (c.y2 - c.y1);
                // Kelvin: the gap along the push, and the area projected on the
                // plane normal to the motion, so that the force is along the
                // motion.
                if (use_body)
                  {
                    gap0[a] *= c.push * direction;
                    area[a] = c.projected_area;
                  }
              }
            if (n > 0 && use_kelvin)
              {
                // C_ab = push_a . u_a under a unit pressure along push_b on b.
                std::vector<unsigned int> on_body(n);
                std::vector<Tensor<1, 3>> pushes(n);
                for (unsigned int a = 0; a < n; ++a)
                  {
                    on_body[a] = kelvin_index[cells[contact.candidates[a]].index];
                    pushes[a]  = cells[contact.candidates[a]].push;
                  }
                const auto response = kelvin->responses(on_body, pushes, on_body);
                FullMatrix<double> matrix(n, n);
                for (unsigned int a = 0; a < n; ++a)
                  for (unsigned int b = 0; b < n; ++b)
                    matrix(a, b) = pushes[a] * response[b][a];
                contact.solution = solve_signorini(
                  [&](const unsigned int a, const unsigned int b) {
                    return matrix(a, b);
                  },
                  gap0,
                  area,
                  false);
              }
            else if (n > 0)
              contact.solution = solve_signorini(
                [&](const unsigned int a, const unsigned int b) {
                  const ContactCell &i = cells[contact.candidates[a]];
                  return compliance(i.x, i.y, cells[contact.candidates[b]]);
                },
                gap0,
                area,
                false);
            else
              contact.solution.converged = true;
            for (unsigned int a = 0; a < n; ++a)
              contact.pressure[contact.candidates[a]] =
                contact.solution.pressure[a];
            if (use_kelvin)
              {
                std::vector<Tensor<1, 3>> load(kelvin->n_cells());
                for (const unsigned int i : contact.candidates)
                  load[kelvin_index[cells[i].index]] =
                    contact.pressure[i] * cells[i].push;
                contact.cell_u = kelvin->solve(load);
              }
          }
        for (unsigned int i = 0; i < cells.size(); ++i)
          if (!cells[i].is_deformable && cells[i].estimated_gap < approach)
            for (const unsigned int j : contact.candidates)
              if (cells[j].x1 <= cells[i].x && cells[i].x <= cells[j].x2 &&
                  cells[j].y1 <= cells[i].y && cells[i].y <= cells[j].y2)
                {
                  contact.pressure[i] = contact.pressure[j];
                  break;
                }
        return contact;
      };
      // The displacement into the deformable body at (x, y).
      const auto displacement =
        [&](const Contact &contact, const double x, const double y) {
          double u = 0;
          if (!contact.quarters.empty())
            {
              for (const auto &[x1, x2, y1, y2, p] : contact.quarters)
                u += p *
                     HalfSpaceContact::rectangle_integral(x1 - x,
                                                          x2 - x,
                                                          y1 - y,
                                                          y2 - y) /
                     (numbers::PI * modulus);
              return u;
            }
          for (const unsigned int i : contact.candidates)
            if (contact.pressure[i] > 0)
              u += contact.pressure[i] * compliance(x, y, cells[i]);
          return u;
        };

      // The pressure of a case as uniform pressures on the rectangles of the
      // deformable cells in contact: a field in the plane that stays valid
      // when the mesh is refined, which deforms the surface in the
      // iterations on the deformed configuration.
      struct PressurePatch
      {
        double       x1, x2, y1, y2, p;
        Tensor<1, 3> push;  // Kelvin model: the direction of the pressure
      };
      using PressureField = std::vector<PressurePatch>;
      const auto field_of = [&](const Contact &contact) {
        PressureField field;
        // Elastic model = half-space: the quarters of the cells.
        for (const auto &[x1, x2, y1, y2, p] : contact.quarters)
          field.push_back({x1, x2, y1, y2, p, Tensor<1, 3>()});
        if (!contact.quarters.empty())
          return field;
        for (const unsigned int i : contact.candidates)
          if (contact.pressure[i] > 0)
            field.push_back({cells[i].x1,
                             cells[i].x2,
                             cells[i].y1,
                             cells[i].y2,
                             contact.pressure[i],
                             cells[i].push});
        return field;
      };
      // The displacement into the deformable body at (x, y) under the field.
      const auto field_displacement =
        [&](const PressureField &field, const double x, const double y) {
          double u = 0;
          for (const auto &patch : field)
            u += patch.p *
                 HalfSpaceContact::rectangle_integral(patch.x1 - x,
                                                      patch.x2 - x,
                                                      patch.y1 - y,
                                                      patch.y2 - y) /
                 (numbers::PI * modulus);
          return u;
        };
      // Whether (x, y) is under a patch of positive pressure.
      const auto field_in_contact =
        [&](const PressureField &field, const double x, const double y) {
          for (const auto &patch : field)
            if (patch.x1 <= x && x <= patch.x2 && patch.y1 <= y &&
                y <= patch.y2)
              return true;
          return false;
        };

      // The approach that gives a force, by bisection on the cells as they
      // are.
      const auto approach_for_force = [&](const double force) {
        double low  = first_contact;
        double high = first_contact + 2 * hertz_indentation(force);
        while (solve_contact(high).solution.force < force)
          high = first_contact + 2 * (high - first_contact);
        for (unsigned int i = 0; i < 100 && high - low > 1e-12 * (high + low);
             ++i)
          {
            const double middle = (low + high) / 2;
            (solve_contact(middle).solution.force < force ? low : high) =
              middle;
          }
        return (low + high) / 2;
      };

      // 4. The cases: the imposed indentations, each turned into the
      //    approach first_contact + indentation, then the approaches that give
      //    the imposed forces, found by bisection.
      std::vector<std::pair<double, double>> cases;  // approach, target force
      for (const double indentation : contact_detection_indentations)
        cases.emplace_back(first_contact + indentation,
                           std::numeric_limits<double>::quiet_NaN());
      for (const double force : contact_forces)
        cases.emplace_back(approach_for_force(force), force);

      std::ofstream table;
      if (this_mpi_process == 0)
        {
          table.open(name + "_contact_detection.txt");
          table << "# gap estimate " << contact_gap_estimate
                << ", first estimated gap " << first_contact
                << ", probe step " << contact_probe_step << ", Hertz radius "
                << hertz_R << ", E* " << modulus
                << "\n# case approach indentation target_force force "
                   "hertz_force contact_radius hertz_contact_radius "
                   "peak_pressure hertz_peak_pressure flagged_rigid "
                   "flagged_deformable contact_rigid contact_deformable "
                   "force_on_rigid converged max_gap_error_in_contact "
                   "cells\n"
                << std::setprecision(10);
        }
      // The vertices of the undeformed configuration, and which of them
      // move in a case: those of the rigid body, rigidly, and those of the
      // deformable surface normal to the motion, by the displacement of the
      // half-space.
      // Recorded again after every refinement of the iterations on the
      // deformed configuration, with the mesh undeformed.
      std::vector<Point<3>> undeformed;
      std::vector<char>     rigid_vertex, surface_vertex, deformable_vertex;
      const auto            record_undeformed = [&]() {
        undeformed = tria.get_vertices();
        rigid_vertex.assign(tria.n_vertices(), 0);
        surface_vertex.assign(tria.n_vertices(), 0);
        deformable_vertex.assign(tria.n_vertices(), 0);
        for (const auto &cell : tria.cell_iterators())
          for (const unsigned int v : cell->vertex_indices())
            {
              const unsigned int index = cell->vertex_index(v);
              if (deformable.count(cell->material_id()))
                deformable_vertex[index] = 1;
              if (rigid.count(cell->material_id()))
                rigid_vertex[index] = 1;
              else if (deformable.count(cell->material_id()) &&
                       std::abs((cell->vertex(v) - Point<3>()) * normal -
                                level) < 1e-8 * (1 + std::abs(level)))
                surface_vertex[index] = 1;
            }
      };
      record_undeformed();
      // The displacement of every vertex in a case, from the undeformed
      // configuration: the deformable surface displaced by the pressure of
      // the case and, if move_rigid, the rigid body moved by the approach;
      // zero elsewhere.
      // Kelvin model: the displacements of the vertices of the deformable
      // body from those of its cells, constant on each cell: every vertex
      // takes the mean over the active cells around it, weighted by their
      // areas, and every hanging vertex the mean of the two ends of its edge,
      // so that the deformed body has no gaps between cells of different
      // levels.
      const auto vertex_average =
        [&](const std::vector<Tensor<1, 3>> &cell_u) {
          std::vector<Tensor<1, 3>> u(tria.n_vertices());
          std::vector<double>       weight(tria.n_vertices(), 0.);
          for (const auto &cell : tria.active_cell_iterators())
            if (kelvin_index[cell->active_cell_index()] >= 0)
              {
                const double area = cell->measure();
                for (const unsigned int v : cell->vertex_indices())
                  {
                    u[cell->vertex_index(v)] +=
                      area * cell_u[kelvin_index[cell->active_cell_index()]];
                    weight[cell->vertex_index(v)] += area;
                  }
              }
          for (unsigned int v = 0; v < u.size(); ++v)
            if (weight[v] > 0)
              u[v] /= weight[v];
          // The vertices of the clamped face do not move.
          for (const auto &cell : tria.active_cell_iterators())
            {
              const int k = kelvin_index[cell->active_cell_index()];
              if (k >= 0 && kelvin_clamped[k])
                for (const unsigned int v : cell->vertex_indices())
                  u[cell->vertex_index(v)] = Tensor<1, 3>();
            }
          for (const auto &cell : tria.active_cell_iterators())
            if (deformable.count(cell->material_id()))
              for (const unsigned int f : cell->face_indices())
                if (cell->face(f)->has_children())
                  {
                    const auto edge = cell->face(f);
                    u[edge->child(0)->vertex_index(1)] =
                      0.5 * (u[edge->vertex_index(0)] + u[edge->vertex_index(1)]);
                  }
          return u;
        };
      const auto vertex_displacements = [&](const Contact &contact,
                                            const double   approach,
                                            const bool     move_rigid) {
        std::vector<Tensor<1, 3>> u(tria.n_vertices());
        if (use_body)
          {
            u = use_kelvin ? vertex_average(contact.cell_u) :
                             bem_problem.elastic_vertex_values(contact.node_u);
            for (unsigned int index = 0; index < tria.n_vertices(); ++index)
              if (rigid_vertex[index])
                u[index] = move_rigid ? approach * direction : Tensor<1, 3>();
            return u;
          }
        for (unsigned int index = 0; index < tria.n_vertices(); ++index)
          if (rigid_vertex[index] && move_rigid)
            u[index] = approach * direction;
          else if (surface_vertex[index])
            {
              const Point<3> &p = undeformed[index];
              u[index]          = -displacement(contact,
                                       (p - Point<3>()) * first,
                                       (p - Point<3>()) * second) *
                         normal;
            }
        return u;
      };
      // Put the vertices where they are in a case, starting from the
      // undeformed configuration. Returns the largest displacement of the
      // deformable surface.
      const auto place_vertices = [&](const Contact &contact,
                                      const double   approach,
                                      const bool     move_rigid) {
        const std::vector<Tensor<1, 3>> u =
          vertex_displacements(contact, approach, move_rigid);
        double            largest = 0;
        std::vector<char> done(tria.n_vertices(), 0);
        for (const auto &cell : tria.cell_iterators())
          for (const unsigned int v : cell->vertex_indices())
            {
              const unsigned int index = cell->vertex_index(v);
              if (done[index])
                continue;
              done[index]     = 1;
              cell->vertex(v) = undeformed[index] + u[index];
              if (surface_vertex[index])
                largest = std::max(largest, u[index].norm());
            }
        return largest;
      };
      // One file per case, on the undeformed geometry. Cell data, on both
      // bodies: dphi_dn of the undeformed configuration, the estimated distance
      // (the estimated gap: the distance from the other body along the
      // motion, estimated from dphi_dn; -1 where the cell never touches), the pressure and the contact flag
      // of the case (0: estimated gap above the approach; 1: below, a
      // candidate; 2: also p > 0) and the material id. Point data: the
      // displacement of every vertex in the case (the rigid motion of the
      // rigid body, the Boussinesq displacement of the deformable surface),
      // for the Warp By Vector filter of ParaView, and the contact force on
      // every vertex, a quarter of the force p A of each cell in contact
      // around it (on the deformable body along the motion, on the rigid
      // body the reaction). The .pvd file lists them with the approach as
      // time, for an animation in ParaView.
      std::vector<std::pair<double, std::string>> frames;
      const auto write_frame = [&](const unsigned int k,
                                   const Contact     &contact,
                                   const double       approach) {
        if (this_mpi_process != 0)
          return;
        const unsigned int n = tria.n_active_cells();
        Vector<float>      pressure(n), flux(n), estimated_gap(n), flag(n);
        // The material id of every cell, so that ParaView can show one body
        // at a time with a Threshold filter.
        Vector<float> material(n);
        for (const auto &cell : tria.active_cell_iterators())
          material[cell->active_cell_index()] = cell->material_id();
        for (unsigned int i = 0; i < cells.size(); ++i)
          {
            const ContactCell &c = cells[i];
            flux[c.index]        = c.flux;
            estimated_gap[c.index] = std::isfinite(c.estimated_gap) ? c.estimated_gap : -1.f;
            pressure[c.index] = contact.pressure[i];
            flag[c.index] =
              c.estimated_gap < approach ? (contact.pressure[i] > 0 ? 2 : 1) : 0;
          }
        // The point data live on a vector-valued Q1 field, whose degrees of
        // freedom are the vertices.
        const FESystem<2, 3> fe(FE_Q<2, 3>(1), 3);
        DoFHandler<2, 3>     dof_handler(tria);
        dof_handler.distribute_dofs(fe);
        Vector<double> vertex_displacement(dof_handler.n_dofs()),
          vertex_force(dof_handler.n_dofs());
        const std::vector<Tensor<1, 3>> u =
          vertex_displacements(contact, approach, true);
        std::vector<int> position(n, -1);
        for (unsigned int i = 0; i < cells.size(); ++i)
          position[cells[i].index] = i;
        std::vector<char> done(dof_handler.n_dofs(), 0);
        for (const auto &cell : dof_handler.active_cell_iterators())
          {
            const int    i = position[cell->active_cell_index()];
            Tensor<1, 3> force;
            if (i >= 0 && contact.pressure[i] > 0)
              {
                const ContactCell &c = cells[i];
                force = c.is_deformable ?
                          contact.pressure[i] * c.area * direction :
                          contact.pressure[i] * c.projected_area * normal;
              }
            for (const unsigned int v : cell->vertex_indices())
              for (unsigned int d = 0; d < 3; ++d)
                {
                  const types::global_dof_index dof =
                    cell->vertex_dof_index(v, d);
                  vertex_force[dof] += force[d] / cell->n_vertices();
                  if (!done[dof])
                    {
                      done[dof]                = 1;
                      vertex_displacement[dof] = u[cell->vertex_index(v)][d];
                    }
                }
          }
        const std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vector_field(3,
                       DataComponentInterpretation::component_is_part_of_vector);
        DataOut<2, 3> data_out;
        data_out.attach_dof_handler(dof_handler);
        data_out.add_data_vector(vertex_displacement,
                                 std::vector<std::string>(3, "displacement"),
                                 DataOut<2, 3>::type_dof_data,
                                 vector_field);
        data_out.add_data_vector(vertex_force,
                                 std::vector<std::string>(3, "contact_force"),
                                 DataOut<2, 3>::type_dof_data,
                                 vector_field);
        data_out.add_data_vector(flux, "dphi_dn", DataOut<2, 3>::type_cell_data);
        data_out.add_data_vector(estimated_gap,
                                 "estimated_distance",
                                 DataOut<2, 3>::type_cell_data);
        data_out.add_data_vector(pressure,
                                 "pressure",
                                 DataOut<2, 3>::type_cell_data);
        data_out.add_data_vector(flag,
                                 "contact_flag",
                                 DataOut<2, 3>::type_cell_data);
        data_out.add_data_vector(material,
                                 "material_id",
                                 DataOut<2, 3>::type_cell_data);
        data_out.build_patches();
        const std::string file =
          name + "_contact_detection_" + Utilities::int_to_string(k, 2) +
          ".vtu";
        std::ofstream vtu(file);
        data_out.write_vtu(vtu);
        frames.emplace_back(approach, file);
      };

      // Regularize the displacements u (into the deformable body, one per
      // vertex) of the vertices of the deformable surface, which come from a
      // pressure uniform on every cell:
      //  - Displacement smoothing iterations times, every vertex takes the
      //    mean of its own displacement and of the mean of its neighbours
      //    along the edges of the active cells of the surface;
      //  - every hanging vertex takes the linear interpolation between the
      //    two ends of its edge, so that the deformed surface has no steps
      //    at the edges between cells of different levels.
      const auto regularize_displacements = [&](std::vector<double>     &u,
                                                const std::vector<char> &mask) {
        if (contact_displacement_smoothing > 0)
          {
            std::vector<std::set<unsigned int>> neighbours(tria.n_vertices());
            for (const auto &cell : tria.active_cell_iterators())
              if (deformable.count(cell->material_id()))
                for (const unsigned int f : cell->face_indices())
                  {
                    const unsigned int a = cell->face(f)->vertex_index(0);
                    const unsigned int b = cell->face(f)->vertex_index(1);
                    if (mask[a] && mask[b])
                      {
                        neighbours[a].insert(b);
                        neighbours[b].insert(a);
                      }
                  }
            for (unsigned int iteration = 0;
                 iteration < contact_displacement_smoothing;
                 ++iteration)
              {
                const std::vector<double> previous = u;
                for (unsigned int v = 0; v < u.size(); ++v)
                  if (mask[v] && !neighbours[v].empty())
                    {
                      double mean = 0;
                      for (const unsigned int w : neighbours[v])
                        mean += previous[w];
                      mean /= neighbours[v].size();
                      u[v] = 0.5 * (previous[v] + mean);
                    }
              }
          }
        for (const auto &cell : tria.active_cell_iterators())
          if (deformable.count(cell->material_id()))
            for (const unsigned int f : cell->face_indices())
              if (cell->face(f)->has_children())
                {
                  const auto         edge   = cell->face(f);
                  const unsigned int a      = edge->vertex_index(0);
                  const unsigned int b      = edge->vertex_index(1);
                  const unsigned int middle = edge->child(0)->vertex_index(1);
                  if (mask[a] && mask[b] && mask[middle])
                    u[middle] = 0.5 * (u[a] + u[b]);
                }
      };
      // The displacement of every vertex of the deformable surface in the
      // last deformation, after the regularization.
      std::vector<double>       applied_displacement;
      std::vector<Tensor<1, 3>> applied_vector;
      // The deformable surface displaced by the field, or put back.
      // Kelvin model: the whole deformable body displaced by the Kelvin
      // displacement of the field, each component regularized on the
      // deformable surface; applied_displacement is then its component along
      // the motion.
      // Elastic model = bem: the same, with the displacement of every vertex
      // from the nodal solution of the contact deforming_contact, whose
      // pressure is the field, smoothed in the same way.
      const Contact *deforming_contact  = nullptr;
      const auto     deform_body_kelvin = [&](const PressureField *field) {
        if (field != nullptr && use_kelvin)
          {
            std::vector<Tensor<1, 3>> load(kelvin->n_cells());
            for (const auto &cell : tria.active_cell_iterators())
              {
                const int k = kelvin_index[cell->active_cell_index()];
                if (k < 0 || !surface_vertex[cell->vertex_index(0)])
                  continue;
                // The mesh is undeformed here.
                const Point<3> centre = cell->center();
                const double   x      = (centre - Point<3>()) * first;
                const double    y      = (centre - Point<3>()) * second;
                for (const auto &patch : *field)
                  if (patch.x1 <= x && x <= patch.x2 && patch.y1 <= y &&
                      y <= patch.y2)
                    {
                      load[k] = patch.p * patch.push;
                      break;
                    }
              }
            std::vector<Tensor<1, 3>> u = vertex_average(kelvin->solve(load));
            // The smoothing acts on the whole deformable body, except on
            // the clamped face.
            std::vector<char> free_vertex = deformable_vertex;
            for (const auto &cell : tria.active_cell_iterators())
              {
                const int k = kelvin_index[cell->active_cell_index()];
                if (k >= 0 && kelvin_clamped[k])
                  for (const unsigned int v : cell->vertex_indices())
                    free_vertex[cell->vertex_index(v)] = 0;
              }
            for (unsigned int d = 0; d < 3; ++d)
              {
                std::vector<double> component(u.size());
                for (unsigned int v = 0; v < u.size(); ++v)
                  component[v] = u[v][d];
                regularize_displacements(component, free_vertex);
                for (unsigned int v = 0; v < u.size(); ++v)
                  u[v][d] = component[v];
              }
            applied_displacement.assign(tria.n_vertices(), 0.);
            for (unsigned int v = 0; v < u.size(); ++v)
              applied_displacement[v] = u[v] * direction;
            applied_vector = std::move(u);
          }
        if (field != nullptr && use_elastic_bem)
          {
            AssertThrow(deforming_contact != nullptr,
                        ExcMessage("The contact of the pressure field is "
                                   "needed to deform the body."));
            std::vector<Tensor<1, 3>> u =
              bem_problem.elastic_vertex_values(deforming_contact->node_u);
            // The smoothing, as with the Kelvin model, on the whole
            // deformable body except on the clamped face.
            std::vector<char> free_vertex = deformable_vertex;
            for (unsigned int v = 0; v < u.size(); ++v)
              {
                const unsigned int n = bem_problem.elastic_vertex_node[v];
                if (n != numbers::invalid_unsigned_int &&
                    bem_problem.elastic_dirichlet[n])
                  free_vertex[v] = 0;
              }
            for (unsigned int d = 0; d < 3; ++d)
              {
                std::vector<double> component(u.size());
                for (unsigned int v = 0; v < u.size(); ++v)
                  component[v] = u[v][d];
                regularize_displacements(component, free_vertex);
                for (unsigned int v = 0; v < u.size(); ++v)
                  u[v][d] = component[v];
              }
            applied_displacement.assign(tria.n_vertices(), 0.);
            for (unsigned int v = 0; v < tria.n_vertices(); ++v)
              applied_displacement[v] = u[v] * direction;
            applied_vector = std::move(u);
          }
        std::vector<char> done(tria.n_vertices(), 0);
        for (const auto &cell : tria.cell_iterators())
          for (const unsigned int v : cell->vertex_indices())
            {
              const unsigned int index = cell->vertex_index(v);
              if (done[index] || !deformable_vertex[index])
                continue;
              done[index]     = 1;
              cell->vertex(v) = field == nullptr ?
                                  undeformed[index] :
                                  undeformed[index] + applied_vector[index];
            }
      };
      const auto deform_surface = [&](const PressureField *field) {
        if (use_body)
          {
            deform_body_kelvin(field);
            return;
          }
        if (field != nullptr)
          {
            applied_displacement.assign(tria.n_vertices(), 0.);
            for (unsigned int v = 0; v < tria.n_vertices(); ++v)
              if (surface_vertex[v])
                {
                  const Point<3> &p       = undeformed[v];
                  applied_displacement[v] = field_displacement(
                    *field, (p - Point<3>()) * first, (p - Point<3>()) * second);
                }
            regularize_displacements(applied_displacement, surface_vertex);
          }
        std::vector<char> done(tria.n_vertices(), 0);
        for (const auto &cell : tria.cell_iterators())
          for (const unsigned int v : cell->vertex_indices())
            {
              const unsigned int index = cell->vertex_index(v);
              if (done[index] || !surface_vertex[index])
                continue;
              done[index]      = 1;
              const Point<3> &p = undeformed[index];
              cell->vertex(v) =
                field == nullptr ? p :
                                   p - applied_displacement[index] * normal;
            }
      };
      // The displacement of the deformed surface under a cell, as applied:
      // for a cell of the deformable surface (the face of the deformable body
      // that the moving body touches) the mean over its vertices; for any
      // other cell that of the cell of the deformable surface under its
      // centre, and zero if there is none. The other faces of the deformable
      // body normal to the motion, such as its bottom face, do not move.
      const auto applied_displacement_under =
        [&](const std::vector<ContactCell> &all, const ContactCell &c) {
          const auto on_surface = [&](const ContactCell &d) {
            if (!d.is_deformable || !d.normal_to_motion)
              return false;
            const auto cell = tria.create_cell_iterator(d.id);
            return surface_vertex[cell->vertex_index(0)] != 0;
          };
          const auto mean_of = [&](const CellId &id) {
            const auto cell = tria.create_cell_iterator(id);
            double     sum  = 0;
            for (const unsigned int v : cell->vertex_indices())
              sum += applied_displacement[cell->vertex_index(v)];
            return sum / cell->n_vertices();
          };
          if (on_surface(c))
            return mean_of(c.id);
          for (const auto &d : all)
            if (d.x1 <= c.x && c.x <= d.x2 && d.y1 <= c.y && c.y <= d.y2 &&
                on_surface(d))
              return mean_of(d.id);
          return 0.;
        };
      // The estimated gap that a cell had before: its own, or that of the
      // cell it was refined from.
      std::map<CellId, double> estimated_gap_of;
      const auto               previous_estimated_gap = [&](const CellId &id) {
        auto cell = tria.create_cell_iterator(id);
        while (true)
          {
            const auto found = estimated_gap_of.find(cell->id());
            if (found != estimated_gap_of.end())
              return found->second;
            if (cell->level() == 0)
              return infinity;
            cell = cell->parent();
          }
      };
      // The error of the estimated gaps against the exact ones, on the
      // cells that may touch at twice the indentation.
      const auto report_gap_errors = [&](const double approach) {
        double       largest = 0, sum = 0;
        unsigned int near    = 0;
        for (const auto &c : cells)
          if (c.estimated_gap < first_contact + 2 * std::max(approach - first_contact, 0.))
            {
              const double error = c.estimated_gap - exact_gap(c);
              largest            = std::max(largest, std::abs(error));
              sum += error;
              ++near;
            }
        pcout << "      estimated gap - exact on the " << near
              << " cells near the contact: largest " << largest << ", mean "
              << (near > 0 ? sum / near : 0.) << std::endl;
        // Elastic model = half-space or bem: the same on the vertices of the
        // deformable body, the exact gap of a vertex being the distance from
        // its undeformed position to the sphere along the motion.
        if (signorini_on_vertices)
          {
            std::vector<std::pair<double, unsigned int>> errors;
            for (unsigned int v = 0; v < tria.n_vertices(); ++v)
              if (v < vertex_gap.size() &&
                  vertex_gap[v] <
                    first_contact + 2 * std::max(approach - first_contact, 0.))
                {
                  const Tensor<1, 3> r       = body_centre - undeformed[v];
                  const double       along   = r * normal;
                  const double       lateral = (r - along * normal).norm_square();
                  const double       exact =
                    along - std::sqrt(body_radius * body_radius - lateral);
                  errors.emplace_back(vertex_gap[v] - exact, v);
                }
            std::sort(errors.begin(), errors.end());
            pcout << "      estimated gap - exact on the " << errors.size()
                  << " vertices near the contact:";
            for (unsigned int k = 0; k < std::min<std::size_t>(5, errors.size());
                 ++k)
              pcout << " " << errors[k].first << " at "
                    << undeformed[errors[k].second] << ";";
            if (!errors.empty())
              pcout << " largest " << errors.back().first << " at "
                    << undeformed[errors.back().second];
            pcout << std::endl;
          }
      };
      // The gap estimated at every cell by the last solve, for the
      // refinement at the next approach: first that of the solve at the last
      // position of the Rigid motion.
      std::map<CellId, double> gap_of;
      for (const auto &c : cells)
        gap_of[c.id] = c.estimated_gap;
      // 1. With Deformed refinement (previous_gaps or current_gaps), refine
      //    the cells larger than Gap
      //    refinement ratio times the gap of the last solve (and than the
      //    minimum size), on the undeformed mesh. The new cells keep the
      //    estimated gaps of the cells they come from until the next
      //    solve. Returns the number of cells marked.
      const auto refine_by_last_gaps = [&]() {
        if (contact_deformed_refinement == "none")
          return 0u;
        unsigned int marked = 0;
        for (const auto &cell : tria.active_cell_iterators())
          {
            if (!gap_refinement_material_ids.empty() &&
                gap_refinement_material_ids.count(cell->material_id()) == 0)
              continue;
            const auto found = gap_of.find(cell->id());
            if (found == gap_of.end() || !std::isfinite(found->second))
              continue;
            const double diameter = cell->diameter();
            if (diameter > gap_refinement_ratio * found->second &&
                diameter > gap_refinement_minimum)
              {
                cell->set_refine_flag();
                ++marked;
              }
          }
        if (marked == 0)
          return marked;
        estimated_gap_of.clear();
        for (const auto &c : cells)
          estimated_gap_of[c.id] = c.estimated_gap;
        bem_problem.refine_marked_cells();
        computational_domain.update_triangulation(true);
        bem_problem.geometry_changed();
        record_undeformed();
        Estimate inherited;
        inherited.flux.assign(tria.n_active_cells(), 0.);
        inherited.flux_back.assign(tria.n_active_cells(),
                                   std::numeric_limits<double>::quiet_NaN());
        inherited.estimated_gap.assign(tria.n_active_cells(), infinity);
        cells = build_cells(inherited);
        for (auto &c : cells)
          c.estimated_gap = previous_estimated_gap(c.id);
        build_kelvin();
        orient_push(cells);
        // Elastic model = half-space or bem: the new vertices take the mean
        // of the estimated gaps of the cells about them, inherited from the
        // cells they come from; the others keep theirs.
        if (signorini_on_vertices)
          {
            const unsigned int  old_size = vertex_gap.size();
            std::vector<double> sum(tria.n_vertices(), 0.);
            std::vector<unsigned int> count(tria.n_vertices(), 0);
            for (const auto &c : cells)
              if (c.is_deformable)
                {
                  const auto cell = tria.create_cell_iterator(c.id);
                  for (const unsigned int v : cell->vertex_indices())
                    {
                      sum[cell->vertex_index(v)] += c.estimated_gap;
                      ++count[cell->vertex_index(v)];
                    }
                }
            vertex_gap.resize(tria.n_vertices(), infinity);
            for (unsigned int v = old_size; v < tria.n_vertices(); ++v)
              if (count[v] > 0)
                vertex_gap[v] = sum[v] / count[v];
            if (use_elastic_bem)
              orient_vertex_push();
          }
        return marked;
      };
      // Deformed scheme = continuation: the displacement of the vertices from
      // the final pressure of the last case, along the motion and as a
      // vector (empty before the first case).
      std::vector<double>       last_displacement;
      std::vector<Tensor<1, 3>> last_vector;
      // After a refinement, the new vertices take the mean of the ends of
      // their edge, or of the four corners of their cell, coarse levels
      // first; then the mesh is deformed by these displacements and they
      // become the applied ones.
      const auto apply_last_displacement = [&]() {
        const unsigned int old_size = last_displacement.size();
        last_displacement.resize(tria.n_vertices(), 0.);
        last_vector.resize(tria.n_vertices(), Tensor<1, 3>());
        std::vector<char> known(tria.n_vertices(), 0);
        for (unsigned int v = 0; v < std::min(old_size, tria.n_vertices()); ++v)
          known[v] = 1;
        const auto mean_into =
          [&](const unsigned int target,
              const std::vector<unsigned int> &from) {
            if (known[target])
              return;
            double       d = 0;
            Tensor<1, 3> u;
            for (const unsigned int f : from)
              {
                d += last_displacement[f];
                u += last_vector[f];
              }
            last_displacement[target] = d / static_cast<double>(from.size());
            last_vector[target]       = u / static_cast<double>(from.size());
            known[target]             = 1;
          };
        for (const auto &cell : tria.cell_iterators())
          if (cell->has_children())
            {
              for (const unsigned int f : cell->face_indices())
                if (cell->face(f)->has_children())
                  mean_into(cell->face(f)->child(0)->vertex_index(1),
                            {cell->face(f)->vertex_index(0),
                             cell->face(f)->vertex_index(1)});
              mean_into(cell->child(0)->vertex_index(3),
                        {cell->vertex_index(0),
                         cell->vertex_index(1),
                         cell->vertex_index(2),
                         cell->vertex_index(3)});
            }
        applied_displacement = last_displacement;
        applied_vector       = last_vector;
        std::vector<char> done(tria.n_vertices(), 0);
        for (const auto &cell : tria.cell_iterators())
          for (const unsigned int v : cell->vertex_indices())
            {
              const unsigned int index = cell->vertex_index(v);
              if (done[index])
                continue;
              done[index] = 1;
              if (use_body && deformable_vertex[index])
                cell->vertex(v) = undeformed[index] + last_vector[index];
              else if (!use_body && surface_vertex[index])
                cell->vertex(v) =
                  undeformed[index] - last_displacement[index] * normal;
            }
      };
      // The displacement of the final pressure of a case, kept for the
      // next case; the mesh is left undeformed.
      const auto keep_last_displacement = [&](const Contact &contact) {
        const PressureField field = field_of(contact);
        deforming_contact         = &contact;
        deform_surface(&field);
        deforming_contact = nullptr;
        deform_surface(nullptr);
        last_displacement = applied_displacement;
        last_vector       = use_body ? applied_vector :
                                       std::vector<Tensor<1, 3>>(
                                         tria.n_vertices(), Tensor<1, 3>());
      };

      // 2. and 3. on the deformed configuration, for one approach (with an
      //    imposed force, the approach changes):
      //  - the pressure from the Signorini problem with the estimated gaps
      //    as they are, and the deformable surface displaced by it;
      //  - the rigid body moved by the approach minus the safety gap s, so
      //    that the surfaces stay about s apart where they are in contact
      //    (touching surfaces make the near-singular integrals and the solve
      //    fail), and the solve;
      //  - the gap g of every cell from this solve, and its estimated gap
      //    g - s - u + approach, u the displacement of the surface under it:
      //    the undeformed gap at the approach is g - s - u. A cell without a
      //    positive gap keeps the estimated gap it had;
      //  - the Signorini problem with these estimated gaps.
      // With Deformed scheme = continuation, the surface is displaced instead
      // by the final pressure of the previous case, and the displacement of
      // the final pressure of this case is kept for the next one.
      const bool continuation = contact_deformed_scheme == "continuation";
      const auto deformed_step =
        [&](double &approach, const double target, Contact &contact) {
          const bool by_force = !std::isnan(target);
          if (by_force)
            approach = approach_for_force(target);
          estimated_gap_of.clear();
          for (const auto &c : cells)
            estimated_gap_of[c.id] = c.estimated_gap;
          if (continuation)
            {
              apply_last_displacement();
              pcout << "    the body deformed by the final pressure of the "
                       "previous case"
                    << std::endl;
            }
          else
            {
              contact                   = solve_contact(approach);
              const PressureField field = field_of(contact);
              pcout << "    with the estimated gaps as they are: approach "
                    << approach << ", force " << contact.solution.force
                    << std::endl;
              report_gap_errors(approach);
              deforming_contact = &contact;
              deform_surface(&field);
              deforming_contact = nullptr;
            }
          const double placed = approach - contact_deformed_safety_gap;
          computational_domain.translate_cells(rigid, placed * direction);
          bem_problem.geometry_changed();
          {
            Teuchos::TimeMonitor LocalTimer(*SolveTime);
            bem_problem.reinit();
            MPI_Barrier(MPI_COMM_WORLD);
            solve_components();
          }
          const Estimate estimate = estimate_gaps();
          computational_domain.translate_cells(rigid, -placed * direction);
          deform_surface(nullptr);
          bem_problem.geometry_changed();

          std::vector<ContactCell> updated = build_cells(estimate);
          orient_push(updated);
          // Elastic model = bem: the same for the estimated gap of every
          // vertex of the deformable body, with the displacement of the
          // vertex along the motion.
          if (use_elastic_bem)
            {
              // Diagnosis: the gap of the deformed configuration estimated
              // by the solve against the exact one (the sphere at placed,
              // the vertex at its deformed position), on the vertices whose
              // estimated gap is within twice the safety gap.
              {
                const Point<3> centre = body_centre + placed * direction;
                std::vector<std::tuple<double, unsigned int, double>> worst;
                for (unsigned int v = 0; v < tria.n_vertices(); ++v)
                  if (bem_problem.elastic_vertex_node[v] !=
                        numbers::invalid_unsigned_int &&
                      estimate.vertex_gap[v] < 2 * contact_deformed_safety_gap)
                    {
                      const Point<3> x = undeformed[v] + applied_vector[v];
                      const Tensor<1, 3> r       = centre - x;
                      const double       along   = r * normal;
                      const double       lateral =
                        (r - along * normal).norm_square();
                      const double exact =
                        along - std::sqrt(body_radius * body_radius - lateral);
                      worst.emplace_back(estimate.vertex_gap[v] - exact,
                                         v,
                                         exact);
                    }
                std::sort(worst.begin(), worst.end());
                pcout << "      deformed configuration, estimated gap - exact "
                         "on "
                      << worst.size() << " vertices:";
                for (unsigned int k = 0;
                     k < std::min<std::size_t>(6, worst.size());
                     ++k)
                  {
                    const unsigned int v = std::get<1>(worst[k]);
                    pcout << "\n        at " << undeformed[v] << ": error "
                          << std::get<0>(worst[k]) << ", exact "
                          << std::get<2>(worst[k]) << ", u "
                          << applied_vector[v];
                  }
                pcout << std::endl;
              }
              for (unsigned int v = 0; v < tria.n_vertices(); ++v)
                if (bem_problem.elastic_vertex_node[v] !=
                    numbers::invalid_unsigned_int)
                  {
                    const double gap = estimate.vertex_gap[v];
                    if (gap > 0)
                      vertex_gap[v] =
                        std::isfinite(gap) ?
                          gap + approach - contact_deformed_safety_gap -
                            applied_displacement[v] :
                          gap;
                    if (estimate.vertex_push[v].norm() > 0)
                      vertex_push[v] = estimate.vertex_push[v];
                  }
              orient_vertex_push();
            }
          // Elastic model = half-space: the same for the estimated gap of
          // every vertex of the deformable body, with the displacement of the
          // vertex along the motion (zero off the deformable surface).
          if (signorini_on_vertices && !use_elastic_bem)
            for (unsigned int v = 0; v < tria.n_vertices(); ++v)
              if (deformable_vertex[v])
                {
                  const double gap = estimate.vertex_gap[v];
                  const double u   = v < applied_displacement.size() ?
                                       applied_displacement[v] :
                                       0.;
                  if (gap > 0)
                    vertex_gap[v] =
                      std::isfinite(gap) ?
                        gap + approach - contact_deformed_safety_gap - u :
                        gap;
                }
          gap_of.clear();
          for (auto &c : updated)
            {
              gap_of[c.id] = c.estimated_gap;
              if (c.estimated_gap > 0)
                {
                  if (std::isfinite(c.estimated_gap))
                    c.estimated_gap += approach - contact_deformed_safety_gap -
                               applied_displacement_under(updated, c);
                }
              else
                c.estimated_gap = previous_estimated_gap(c.id);
            }
          cells = std::move(updated);

          if (by_force)
            approach = approach_for_force(target);
          contact = solve_contact(approach);
          pcout << "    after the solve on the deformed configuration: "
                   "approach "
                << approach << ", force " << contact.solution.force
                << std::endl;
          report_gap_errors(approach);
          if (continuation)
            keep_last_displacement(contact);
        };

      Contact last;
      double  last_approach = 0;
      for (unsigned int k = 0; k < cases.size(); ++k)
        {
          double       approach = cases[k].first;
          const double target   = cases[k].second;
          Contact      contact;
          if (contact_deformed)
            {
              pcout << "\n  --- case " << k
                    << ": on the deformed configuration ---" << std::endl;
              if (contact_deformed_refinement == "current_gaps")
                {
                  // First solve at this approach on the mesh of the previous
                  // case, then the refinement towards its gaps, and the
                  // second solve on the refined mesh, which gives the gaps
                  // of the contact.
                  deformed_step(approach, target, contact);
                  const unsigned int marked = refine_by_last_gaps();
                  pcout << "    " << marked
                        << " cells refined towards the gaps of this approach, "
                        << tria.n_active_cells() << " cells" << std::endl;
                  deformed_step(approach, target, contact);
                }
              else
                {
                  const unsigned int marked = refine_by_last_gaps();
                  pcout << "    " << marked
                        << " cells refined towards the gaps of the last "
                           "solve, "
                        << tria.n_active_cells() << " cells" << std::endl;
                  deformed_step(approach, target, contact);
                }
            }
          else
            {
              contact = solve_contact(approach);
              report_gap_errors(approach);
            }
          const auto  &solution         = contact.solution;
          const double indentation      = approach - first_contact;
          const double hertz_force =
            indentation > 0 ? 4. / 3 * modulus * std::sqrt(hertz_R) *
                                std::pow(indentation, 1.5) :
                              0.;
          const double hertz_a =
            indentation > 0 ? std::sqrt(hertz_R * indentation) : 0.;
          const double radius = std::sqrt(solution.contact_area / numbers::PI);
          const double hertz_peak =
            hertz_a > 0 ? 1.5 * hertz_force / (numbers::PI * hertz_a * hertz_a) :
                          0.;
          // On both bodies: the cells in contact and the error of their
          // estimated gap; on the rigid one, the reaction along the motion.
          unsigned int contact_rigid = 0, contact_deformable = 0;
          double       gap_error = 0, force_on_rigid = 0;
          for (unsigned int i = 0; i < cells.size(); ++i)
            if (contact.pressure[i] > 0)
              {
                const ContactCell &c = cells[i];
                (c.is_deformable ? contact_deformable : contact_rigid) += 1;
                gap_error =
                  std::max(gap_error, std::abs(c.estimated_gap - exact_gap(c)));
                if (!c.is_deformable)
                  force_on_rigid += contact.pressure[i] * c.projected_area;
              }
          pcout << "\n  --- case " << k << ": approach " << approach
                << ", indentation beyond the first contact " << indentation;
          if (!std::isnan(target))
            pcout << ", imposed force " << target;
          pcout << " ---"
                << "\n    flagged cells (estimated gap < approach): "
                << contact.flagged_rigid << " of the rigid body, "
                << contact.flagged_deformable << " of the deformable one"
                << "\n    in contact (p > 0): " << contact_rigid
                << " of the rigid body, " << contact_deformable
                << " of the deformable one; Signorini "
                << (solution.converged ? "converged" : "NOT converged")
                << " in " << solution.iterations << " iterations"
                << "\n    force on the deformable body " << solution.force
                << ", reaction on the rigid body " << force_on_rigid
                << ", Hertz " << hertz_force
                << "\n    contact radius sqrt(area / pi) " << radius
                << ", Hertz " << hertz_a << "\n    peak pressure "
                << solution.peak_pressure << ", Hertz " << hertz_peak
                << "\n    largest error of the estimated gap on the cells in "
                   "contact "
                << gap_error << std::endl;
          if (contact.tilted > 0)
            pcout << "    Warning: " << contact.tilted
                  << " flagged deformable cells are not normal to the "
                     "motion and carry no pressure."
                  << std::endl;
          if (this_mpi_process == 0)
            {
              table << k << ' ' << approach << ' ' << indentation << ' '
                    << target << ' ' << solution.force << ' ' << hertz_force
                    << ' ' << radius << ' ' << hertz_a << ' '
                    << solution.peak_pressure << ' ' << hertz_peak << ' '
                    << contact.flagged_rigid << ' '
                    << contact.flagged_deformable << ' ' << contact_rigid
                    << ' ' << contact_deformable << ' ' << force_on_rigid
                    << ' ' << solution.converged << ' ' << gap_error
                    << ' ' << tria.n_active_cells() << std::endl;
              // The cells of both bodies near the contact.
              std::ofstream csv(name + "_contact_detection_" +
                                Utilities::int_to_string(k, 2) + ".csv");
              csv << "x,y,z,deformable,dphi_dn,dphi_dn_moved_back,"
                     "estimated_distance,exact_distance,pressure,"
                     "displacement\n"
                  << std::setprecision(12);
              for (unsigned int i = 0; i < cells.size(); ++i)
                if (cells[i].estimated_gap <
                    first_contact + 4 * std::max(indentation, 0.))
                  {
                    const ContactCell &c = cells[i];
                    csv << c.centre[0] << ',' << c.centre[1] << ','
                        << c.centre[2] << ',' << c.is_deformable << ','
                        << c.flux << ',' << c.flux_back << ',' << c.estimated_gap
                        << ',' << exact_gap(c) << ',' << contact.pressure[i]
                        << ','
                        << (!c.is_deformable ? 0. :
                            use_kelvin ?
                                       contact.cell_u[kelvin_index[c.index]] *
                                         direction :
                            use_elastic_bem ?
                                       bem_problem.elastic_cell_centre_value(
                                         contact.node_u, c.index) *
                                         direction :
                                       displacement(contact, c.x, c.y))
                        << '\n';
                  }
            }
          write_frame(k, contact, approach);
          last          = std::move(contact);
          last_approach = approach;
        }
      if (this_mpi_process == 0)
        {
          std::ofstream pvd(name + "_contact_detection.pvd");
          DataOutBase::write_pvd_record(pvd, frames);
        }

      // 5. Leave the mesh deformed as in the last case: the deformable
      //    surface displaced by its pressure, and the rigid body moved by
      //    the approach together with its manifold.
      const double approach = last_approach;
      const double largest  = place_vertices(last, approach, false);
      computational_domain.translate_cells(rigid, approach * direction);
      body_centre += approach * direction;
      // The check: the deformed surface against the moved sphere. In the
      // contact its vertices should lie on the sphere; elsewhere outside.
      double deepest = infinity;
      for (const auto &cell : tria.active_cell_iterators())
        if (deformable.count(cell->material_id()))
          for (const unsigned int v : cell->vertex_indices())
            deepest = std::min(deepest,
                               cell->vertex(v).distance(body_centre) -
                                 body_radius);
      pcout << "\n  The deformable body is deformed by the last case: "
               "largest displacement "
            << largest
            << "; distance of its vertices from the moved rigid body at "
               "least "
            << deepest
            << " (negative: penetration, from the error of the estimated gap"
               " and of the piecewise constant pressure)"
            << std::endl;
    }
}

template <int dim>
void
Driver<dim>::obstacle_distance_study()
{
  if constexpr (dim != 3)
    AssertThrow(false, ExcMessage("The obstacle distance is 3d only."));
  else
    {
      AssertThrow(bem_problem.kernel_type == "screened",
                  ExcMessage("The obstacle distance needs Kernel type = "
                             "screened."));
      AssertThrow(global_refinement,
                  ExcMessage("The obstacle distance needs Set Global "
                             "Refinement = true."));
      const double       kappa = bem_problem.screened_kappa;
      const std::string &name  = boundary_conditions.output_file_name;

      // The screened problem with phi = 1 on the obstacle, once.
      {
        Teuchos::TimeMonitor LocalTimer(*SolveTime);
        bem_problem.reinit();
        MPI_Barrier(MPI_COMM_WORLD);
        solve_components();
      }
      boundary_conditions.set_current_phi_component(0);
      const Vector<double> trace(boundary_conditions.get_phi());
      const Vector<double> flux(boundary_conditions.get_dphi_dn());
      // The solution on the obstacle: there is no exact solution to compare
      // with, so not through output_results().
      if (this_mpi_process == 0)
        {
          DataOut<2, 3> data_out;
          data_out.attach_dof_handler(bem_problem.dh);
          data_out.add_data_vector(trace, "phi");
          data_out.add_data_vector(flux, "dphi_dn");
          data_out.build_patches(*bem_problem.mapping,
                                 bem_problem.mapping_degree,
                                 DataOut<2, 3>::curved_inner_cells);
          std::ofstream vtu(name + "_obstacle.vtu");
          data_out.write_vtu(vtu);
        }
      unsigned int geometry_degree = bem_problem.mapping_type == "FE" ?
                                       bem_problem.vector_fe_order :
                                       bem_problem.mapping_degree;
      if (const auto *polynomial =
            dynamic_cast<const MappingQ<2, 3> *>(bem_problem.mapping.get()))
        geometry_degree = polynomial->get_degree();
      ObstacleDistance::AdditionalData distance_data;
      distance_data.duffy_order = near_quadrature_order;
      distance_data.use_fmm     = distance_evaluation == "fmm";
      distance_data.fmm_order   = distance_fmm_order;
      distance_data.unbounded_domain =
        computational_domain.unbounded_domain;
      const ObstacleDistance distance(*bem_problem.mapping,
                                      bem_problem.dh,
                                      geometry_degree,
                                      trace,
                                      flux,
                                      kappa,
                                      mpi_communicator,
                                      distance_data);
      pcout << "\n==================== Obstacle distance ===================="
            << "\n  kappa " << kappa << ", orientation of the obstacle mesh "
            << distance.orientation() << ", evaluation " << distance_evaluation
            << std::endl;

      auto &body = computational_domain.body_tria;
      body.refine_global(body_refinement_level);
      const bool sphere = computational_domain.body_is_sphere;
      pcout << "  the body has " << body.n_active_cells()
            << " cells and " << body.n_used_vertices() << " vertices"
            << std::endl;

      // The exact closest points of a sphere and of the obstacle: the
      // sphere's point towards the obstacle point closest to its centre.
      const auto sphere_contact = [&]() {
        const Point<3> centre = computational_domain.body_sphere_centre;
        const double   radius = computational_domain.body_sphere_radius;
        const auto [to_centre, on_obstacle] =
          computational_domain.distance_to_surface(centre);
        const Point<3> on_sphere =
          centre + radius / to_centre * (on_obstacle - centre);
        return std::make_tuple(to_centre - radius, on_sphere, on_obstacle);
      };

      // d_kappa against the distance on the line from the obstacle towards
      // the centre of the sphere: the planar half-space test of the report,
      // independent of the body.
      if (sphere && probe_points > 0)
        {
          const auto [gap, on_sphere, on_obstacle] = sphere_contact();
          const Tensor<1, 3> direction =
            (on_sphere - on_obstacle) / (on_sphere - on_obstacle).norm();
          std::vector<Point<3>> points;
          std::vector<double>   heights;
          for (unsigned int i = 0; i < probe_points; ++i)
            {
              const double h =
                probe_points == 1 ?
                  1e-4 :
                  std::pow(10., -4. + 4. * i / (probe_points - 1));
              heights.push_back(h);
              points.push_back(on_obstacle + h * direction);
            }
          const auto values = distance.evaluate(points);
          if (this_mpi_process == 0)
            {
              std::ofstream probe(name + "_obstacle_probe.txt");
              probe << "# from " << on_obstacle << " along " << direction
                    << "\n# height exact_distance d_kappa phi "
                       "relative_error\n"
                    << std::setprecision(12);
              for (unsigned int i = 0; i < points.size(); ++i)
                {
                  const double exact =
                    computational_domain.distance_to_surface(points[i]).first;
                  probe << heights[i] << ' ' << exact << ' '
                        << values[i].distance << ' ' << values[i].potential
                        << ' ' << std::abs(values[i].distance - exact) / exact
                        << '\n';
                }
            }
        }

      std::ofstream table;
      if (this_mpi_process == 0)
        {
          table.open(name + "_obstacle_distance.txt");
          table << "# kappa " << kappa << ", contact band " << contact_band
                << "\n# position displacement exact_gap d_kappa_at_contact "
                   "contact_error min_d_kappa band_points "
                   "band_max_abs_error band_max_relative_error "
                   "nonpositive_phi band_max_normal_angle_degrees "
                   "band_max_gradient_norm_error\n"
                << std::setprecision(10);
        }

      const std::vector<double> displacements = motion_displacements.empty() ?
                                                  std::vector<double>{0.} :
                                                  motion_displacements;
      const Tensor<1, 3> direction = motion_direction / motion_direction.norm();
      double             displacement = 0;
      for (unsigned int k = 0; k < displacements.size(); ++k)
        {
          computational_domain.translate_body(
            (displacements[k] - displacement) * direction);
          displacement = displacements[k];

          // The vertices of the body and, for a sphere, its exact contact
          // point, last.
          std::vector<Point<3>> points(body.get_vertices());
          std::vector<bool>     used      = body.get_used_vertices();
          double                exact_gap = 0;
          if (sphere)
            {
              const auto [gap, on_sphere, on_obstacle] = sphere_contact();
              exact_gap                                = gap;
              points.push_back(on_sphere);
              used.push_back(true);
            }
          const auto values = distance.evaluate(points, true);

          // The exact distance and normal, from the closest point.
          std::vector<double>       exact(points.size(), 0.);
          std::vector<Tensor<1, 3>> exact_normal(points.size());
          std::vector<Point<3>>     closest_points(points.size());
          for (unsigned int i = 0; i < points.size(); ++i)
            if (used[i])
              {
                const auto [d, closest] =
                  computational_domain.distance_to_surface(points[i]);
                exact[i]          = d;
                exact_normal[i]   = (points[i] - closest) / d;
                closest_points[i] = closest;
              }
            else
              closest_points[i] =
                computational_domain.distance_to_surface(points[i]).second;
          // The boundary slopes at the closest points, for the matched gap
          // d_kappa / a(pi(x)) (report, proposition 11.11).
          const std::vector<double> slopes =
            distance.boundary_slopes(closest_points);
          if (!sphere)
            {
              exact_gap = std::numeric_limits<double>::max();
              for (unsigned int i = 0; i < points.size(); ++i)
                if (used[i])
                  exact_gap = std::min(exact_gap, exact[i]);
            }

          double min_distance = std::numeric_limits<double>::max();
          double band_abs = 0, band_rel = 0, band_angle = 0, band_norm = 0;
          // Against the exact screened field of a spherical cavity,
          // phi = R sinh(kappa r) / (r sinh(kappa R)): the error of the
          // boundary elements, the bias of the screening, and the error of
          // the normalised gap d_kappa / |grad d_kappa|.
          const bool cavity =
            computational_domain.obstacle_is_sphere &&
            (!sphere || computational_domain.body_sphere_centre.distance(
                          computational_domain.obstacle_sphere_centre) <
                          computational_domain.obstacle_sphere_radius);
          double band_bem = 0, band_bias = 0, band_normalised = 0;
          // The two corrections of the gap, for any obstacle.
          double       band_corrected = 0, band_matched = 0;
          unsigned int band_points = 0, nonpositive = 0;
          for (unsigned int i = 0; i < points.size(); ++i)
            if (used[i])
              {
                if (!(values[i].potential > 0))
                  {
                    ++nonpositive;
                    continue;
                  }
                min_distance = std::min(min_distance, values[i].distance);
                if (exact[i] < contact_band)
                  {
                    const double error =
                      std::abs(values[i].distance - exact[i]);
                    ++band_points;
                    band_abs = std::max(band_abs, error);
                    band_rel = std::max(band_rel, error / exact[i]);
                    band_corrected =
                      std::max(band_corrected,
                               std::abs(values[i].distance /
                                          values[i].distance_gradient.norm() -
                                        exact[i]));
                    band_matched =
                      std::max(band_matched,
                               std::abs(values[i].distance / slopes[i] -
                                        exact[i]));
                    if (cavity)
                      {
                        const double R =
                          computational_domain.obstacle_sphere_radius;
                        const double r = points[i].distance(
                          computational_domain.obstacle_sphere_centre);
                        const double exact_phi =
                          R / r * std::exp(kappa * (r - R)) *
                          (1 - std::exp(-2 * kappa * r)) /
                          (1 - std::exp(-2 * kappa * R));
                        const double exact_d = -std::log(exact_phi) / kappa;
                        band_bem =
                          std::max(band_bem,
                                   std::abs(values[i].distance - exact_d));
                        band_bias =
                          std::max(band_bias, std::abs(exact_d - exact[i]));
                        band_normalised =
                          std::max(band_normalised,
                                   std::abs(
                                     values[i].distance /
                                       values[i].distance_gradient.norm() -
                                     exact[i]));
                      }
                    // Strategy B: the normal from grad d_kappa, of unit
                    // length up to the screening bias.
                    const Tensor<1, 3> &gradient = values[i].distance_gradient;
                    band_norm =
                      std::max(band_norm, std::abs(gradient.norm() - 1));
                    band_angle =
                      std::max(band_angle,
                               std::acos(
                                 std::min(1.,
                                          std::max(-1.,
                                                   gradient * exact_normal[i] /
                                                     gradient.norm()))) *
                                 180 / numbers::PI);
                  }
              }
          const double at_contact =
            sphere ? values.back().distance : min_distance;

          pcout << "\n  --- position " << k << ", displacement " << displacement
                << " ---"
                << "\n    exact gap " << exact_gap
                << ", d_kappa at the contact point " << at_contact << " (error "
                << at_contact - exact_gap << ")"
                << "\n    in the band " << band_points
                << " points, largest error " << band_abs << " (relative "
                << band_rel << ")" << std::endl;
          pcout << "    normal from grad d_kappa in the band:"
                << "\n      largest angle to the exact normal " << band_angle
                << " degrees"
                << "\n      largest | |grad d_kappa| - 1 | " << band_norm
                << std::endl;
          pcout << "    corrected gaps in the band:"
                << "\n      largest error of d_kappa / |grad d_kappa| "
                << band_corrected
                << "\n      largest error of d_kappa / a(pi(x)) " << band_matched
                << std::endl;
          if (cavity)
            pcout << "    against the exact screened field of the cavity in the "
                  << "band:"
                  << "\n      largest error of the boundary elements " << band_bem
                  << ","
                  << "\n      largest bias of the screening " << band_bias
                  << "\n      largest error of d_kappa / |grad d_kappa| "
                  << band_normalised << std::endl;

          if (this_mpi_process == 0)
            {
              table << k << ' ' << displacement << ' ' << exact_gap << ' '
                    << at_contact << ' ' << at_contact - exact_gap << ' '
                    << min_distance << ' ' << band_points << ' ' << band_abs
                    << ' ' << band_rel << ' ' << nonpositive << ' '
                    << band_angle << ' ' << band_norm << std::endl;

              const std::string stem = name + "_obstacle_distance_pos" +
                                       Utilities::int_to_string(k, 2);
              std::ofstream csv(stem + ".csv");
              csv << "x,y,z,exact_distance,d_kappa,phi,grad_x,grad_y,grad_z,"
                     "exact_normal_x,exact_normal_y,exact_normal_z\n"
                  << std::setprecision(12);
              for (unsigned int i = 0; i < points.size(); ++i)
                if (used[i])
                  csv << points[i][0] << ',' << points[i][1] << ','
                      << points[i][2] << ',' << exact[i] << ','
                      << values[i].distance << ',' << values[i].potential << ','
                      << values[i].distance_gradient[0] << ','
                      << values[i].distance_gradient[1] << ','
                      << values[i].distance_gradient[2] << ','
                      << exact_normal[i][0] << ',' << exact_normal[i][1] << ','
                      << exact_normal[i][2] << '\n';

              // The values at the vertices as a field of FE_Q(1) on the
              // body.
              const FE_Q<2, 3> fe(1);
              DoFHandler<2, 3> dof_handler(body);
              dof_handler.distribute_dofs(fe);
              Vector<double> exact_field(dof_handler.n_dofs()),
                screened_field(dof_handler.n_dofs()),
                error_field(dof_handler.n_dofs()),
                phi_field(dof_handler.n_dofs());
              for (const auto &cell : dof_handler.active_cell_iterators())
                for (const unsigned int v : cell->vertex_indices())
                  {
                    const auto dof      = cell->vertex_dof_index(v, 0);
                    const auto i        = cell->vertex_index(v);
                    exact_field[dof]    = exact[i];
                    screened_field[dof] = values[i].distance;
                    error_field[dof]    = values[i].distance - exact[i];
                    phi_field[dof]      = values[i].potential;
                  }
              DataOut<2, 3> data_out;
              data_out.attach_dof_handler(dof_handler);
              data_out.add_data_vector(exact_field, "exact_distance");
              data_out.add_data_vector(screened_field, "d_kappa");
              data_out.add_data_vector(error_field, "d_kappa_error");
              data_out.add_data_vector(phi_field, "phi");
              data_out.build_patches();
              std::ofstream vtu(stem + ".vtu");
              data_out.write_vtu(vtu);
            }
        }

      if (!near_quadrature_study_orders.empty())
        {
          near_quadrature_study(*bem_problem.mapping,
                                bem_problem.dh,
                                geometry_degree,
                                trace,
                                flux,
                                kappa);
          return;
        }
      if (!contact_indentations.empty())
        {
          AssertThrow(elastic_model != "bem",
                      ExcMessage("Elastic model = bem is implemented for the "
                                 "contact detection only."));
          if (elastic_model == "kelvin")
            kelvin_contact_study(distance);
          else
            half_space_contact_study(distance);
        }
    }
}

template <int dim>
void
Driver<dim>::near_quadrature_study(const Mapping<2, 3>    &mapping,
                                   const DoFHandler<2, 3> &dof_handler,
                                   const unsigned int      geometry_degree,
                                   const Vector<double>   &trace,
                                   const Vector<double>   &flux,
                                   const double            kappa)
{
  if constexpr (dim != 3)
    {
      (void)mapping, (void)dof_handler, (void)geometry_degree, (void)trace,
        (void)flux, (void)kappa;
      AssertThrow(false, ExcMessage("The near quadrature study is 3d only."));
    }
  else
    {
      AssertThrow(computational_domain.body_is_sphere,
                  ExcMessage("The near quadrature study needs a spherical "
                             "body."));
      AssertThrow(!contact_indentations.empty(),
                  ExcMessage("The near quadrature study takes its region "
                             "from the Contact Indentations."));
      const Point<3> centre = computational_domain.body_sphere_centre;
      const double   radius = computational_domain.body_sphere_radius;
      const double   reference =
        computational_domain.distance_to_surface(centre).first - radius;
      const double hertz   = hertz_radius();
      const double largest = *std::max_element(contact_indentations.begin(),
                                               contact_indentations.end());
      const double reach   = 1.4 * std::sqrt(hertz * largest);

      // Points of the sphere where it may touch, as the candidate cells of
      // the Kelvin contact: Fibonacci directions, at most 300 of them.
      std::vector<Point<3>> on_sphere;
      const unsigned int    n_directions = 200000;
      for (unsigned int k = 0; k < n_directions; ++k)
        {
          const double z   = 1 - (2. * k + 1) / n_directions;
          const double rho = std::sqrt(1 - z * z);
          const double phi = k * numbers::PI * (3 - std::sqrt(5.));
          const Point<3> x =
            centre +
            radius * Point<3>(rho * std::cos(phi), rho * std::sin(phi), z);
          if (computational_domain.distance_to_surface(x).first - reference <
              reach * reach / (2 * hertz))
            on_sphere.push_back(x);
        }
      AssertThrow(!on_sphere.empty(),
                  ExcMessage("No point of the sphere near the obstacle."));
      const unsigned int stride = (on_sphere.size() + 299) / 300;
      std::vector<Point<3>> lateral;
      for (unsigned int k = 0; k < on_sphere.size(); k += stride)
        lateral.push_back(on_sphere[k]);

      // Above the closest point of the obstacle, along the normal there.
      const std::array<double, 6> heights{{1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}};
      const auto                  to_obstacle =
        computational_domain.distance_to_surface(lateral);
      std::vector<Point<3>> points;
      for (const double t : heights)
        for (unsigned int k = 0; k < lateral.size(); ++k)
          {
            const auto &[d, q] = to_obstacle[k];
            points.push_back(q + t / d * (lateral[k] - q));
          }
      const unsigned int m = lateral.size();

      std::vector<unsigned int> orders = near_quadrature_study_orders;
      std::sort(orders.begin(), orders.end());
      std::vector<std::vector<ObstacleDistance::Value>> values;
      std::vector<double>                               seconds;
      for (const unsigned int order : orders)
        {
          ObstacleDistance::AdditionalData data;
          data.duffy_order = order;
          const ObstacleDistance distance(mapping,
                                          dof_handler,
                                          geometry_degree,
                                          trace,
                                          flux,
                                          kappa,
                                          mpi_communicator,
                                          data);
          Timer timer;
          values.push_back(distance.evaluate(points, true));
          seconds.push_back(timer.wall_time());
        }

      // Against the highest order, by height: the largest differences of
      // d_kappa, absolute and relative to the height, and of its gradient.
      const auto &best = values.back();
      std::ostringstream table;
      table << "# kappa " << kappa << ", " << m << " points of the sphere "
            << "within " << reach << " of a contact, at " << heights.size()
            << " heights above the obstacle; against order " << orders.back()
            << " (order 0: adaptive)"
            << "\n# order seconds_per_point height max_abs_error_d "
            << "max_rel_error_d max_error_grad_d non_finite\n"
            << std::setprecision(4);
      for (unsigned int o = 0; o < orders.size(); ++o)
        for (unsigned int h = 0; h < heights.size(); ++h)
          {
            double       error = 0, relative = 0, gradient = 0;
            unsigned int non_finite = 0;
            for (unsigned int k = 0; k < m; ++k)
              {
                const auto &a = values[o][h * m + k];
                const auto &b = best[h * m + k];
                if (!std::isfinite(a.distance) || !std::isfinite(b.distance))
                  {
                    ++non_finite;
                    continue;
                  }
                const double e = std::abs(a.distance - b.distance);
                error          = std::max(error, e);
                relative       = std::max(relative, e / heights[h]);
                gradient       = std::max(
                  gradient, (a.distance_gradient - b.distance_gradient).norm());
              }
            table << orders[o] << ' ' << seconds[o] / points.size() << ' '
                  << heights[h] << ' ' << error << ' ' << relative << ' '
                  << gradient << ' ' << non_finite << '\n';
          }
      pcout << "Near quadrature study:\n" << table.str() << std::flush;
      if (this_mpi_process == 0)
        {
          std::ofstream out(boundary_conditions.output_file_name +
                            "_near_quadrature.txt");
          out << table.str();
        }
    }
}


template <int dim>
double
Driver<dim>::hertz_radius() const
{
  const double radius = computational_domain.body_sphere_radius;
  if (!computational_domain.obstacle_is_sphere)
    return radius;
  const double obstacle = computational_domain.obstacle_sphere_radius;
  const bool   concave =
    computational_domain.body_sphere_centre.distance(
      computational_domain.obstacle_sphere_centre) < obstacle;
  return 1. / (1. / radius + (concave ? -1. : 1.) / obstacle);
}

template <int dim>
void
Driver<dim>::half_space_contact_study(const ObstacleDistance &distance)
{
  if constexpr (dim != 3)
    {
      (void)distance;
      AssertThrow(false, ExcMessage("The half-space contact is 3d only."));
    }
  else
    {
      AssertThrow(computational_domain.body_is_sphere,
                  ExcMessage("The half-space contact needs a spherical "
                             "body."));
      const std::string &name   = boundary_conditions.output_file_name;
      const Point<3>     centre = computational_domain.body_sphere_centre;
      const double       radius = computational_domain.body_sphere_radius;
      const auto [to_centre, on_obstacle] =
        computational_domain.distance_to_surface(centre);
      // The obstacle normal towards the body, and the gap of the reference
      // position, the last of the study.
      const Tensor<1, 3> normal    = (centre - on_obstacle) / to_centre;
      const double       reference = to_centre - radius;
      // Hertz's radius: the sphere's, or its combination with that of a
      // spherical obstacle, concave when the body is inside it.
      const double hertz = hertz_radius();
      AssertThrow(reference > 0,
                  ExcMessage("The half-space contact starts from a position "
                             "where the body does not touch the obstacle."));

      // The contact plane: tangent to the sphere at its point closest to
      // the obstacle.
      Tensor<1, 3> first;
      first[std::abs(normal[0]) < 0.9 ? 0 : 1] = 1;
      first -= (first * normal) * normal;
      first /= first.norm();
      const Tensor<1, 3> second = cross_product_3d(normal, first);

      const double modulus =
        young_modulus / (1 - poisson_ratio * poisson_ratio);
      const double largest    = *std::max_element(contact_indentations.begin(),
                                               contact_indentations.end());
      const double half_width = contact_grid_half_width > 0 ?
                                  contact_grid_half_width :
                                  1.25 * std::sqrt(hertz * largest);
      AssertThrow(half_width < radius / 2,
                  ExcMessage("The contact grid is not small against the "
                             "sphere: the half-space model does not hold."));
      const HalfSpaceContact contact(contact_grid_cells, half_width, modulus);

      // The points of the sphere over the cell centres, and their gaps to
      // the obstacle: exact, and through the screened equation.
      const unsigned int    n_cells = contact.n_cells();
      std::vector<Point<3>> points(n_cells);
      for (unsigned int i = 0; i < n_cells; ++i)
        {
          const auto   uv  = contact.centre(i);
          const double rho = std::hypot(uv[0], uv[1]);
          points[i] = centre - std::sqrt(radius * radius - rho * rho) * normal +
                      uv[0] * first + uv[1] * second;
        }
      const auto          screened = distance.evaluate(points);
      std::vector<double> exact(n_cells);
      for (unsigned int i = 0; i < n_cells; ++i)
        exact[i] = computational_domain.distance_to_surface(points[i]).first;
      double largest_gap_error = 0;
      for (unsigned int i = 0; i < n_cells; ++i)
        largest_gap_error = std::max(largest_gap_error,
                                     std::abs(screened[i].distance - exact[i]));
      pcout << "\n==================== Half-space contact ===================="
            << "\n  E* " << modulus << ", sphere radius " << radius
            << ", grid of " << contact_grid_cells << "^2 cells, half width "
            << half_width
            << "\n  largest error of the screened gap on the grid "
            << largest_gap_error << std::endl;

      if (this_mpi_process != 0)
        return;

      std::ofstream table(name + "_contact.txt");
      table << "# E* " << modulus << ", R " << hertz << ", sphere radius "
            << radius << ", grid " << contact_grid_cells << "^2, half width "
            << half_width
            << "\n# indentation gap force hertz_force contact_radius "
               "hertz_radius peak_pressure hertz_peak radius_from_force "
               "peak_from_force active_cells iterations\n"
            << std::setprecision(10);

      std::vector<std::vector<double>> last_pressures(2);
      unsigned int                     indentation_index = 0;
      for (const double indentation : contact_indentations)
        {
          // The pressures of this indentation, with the exact and with the
          // screened gap.
          std::vector<std::vector<double>> pressures(2);
          // Hertz, rigid flat and elastic sphere.
          const double a_hertz = std::sqrt(hertz * indentation);
          const double f_hertz =
            4. / 3. * modulus * std::sqrt(hertz) * std::pow(indentation, 1.5);
          const double p_hertz = 2 * modulus * a_hertz / (numbers::PI * hertz);
          pcout << "\n  ======== indentation " << indentation << " ========"
                << std::endl;
          for (unsigned int variant = 0; variant < 2; ++variant)
            {
              // The rigid approach that makes the exact surfaces overlap by
              // the indentation, along the normal: n.v = -(reference +
              // indentation).
              std::vector<double> gap(n_cells);
              for (unsigned int i = 0; i < n_cells; ++i)
                gap[i] = (variant == 0 ? exact[i] : screened[i].distance) -
                         (reference + indentation);
              const auto solution = contact.solve(gap);
              AssertThrow(solution.converged,
                          ExcMessage("The contact active set did not "
                                     "converge."));
              const double a = std::sqrt(solution.contact_area / numbers::PI);
              // Hertz from the computed force: radius and peak pressure.
              const double a_force =
                std::cbrt(3 * solution.force * hertz / (4 * modulus));
              const double p_force =
                3 * solution.force / (2 * numbers::PI * a_force * a_force);
              const char *gap_name = variant == 0 ? "exact" : "screened";
              pcout << "  " << gap_name << " gap:"
                    << "\n    force " << solution.force << " (Hertz " << f_hertz
                    << ", relative error " << solution.force / f_hertz - 1
                    << ")"
                    << "\n    contact radius " << a << " (Hertz " << a_hertz
                    << ")"
                    << "\n    peak pressure " << solution.peak_pressure
                    << " (Hertz " << p_hertz << ")"
                    << "\n    " << solution.active_cells << " cells in contact, "
                    << solution.iterations << " iterations" << std::endl;
              table << indentation << ' ' << gap_name << ' ' << solution.force
                    << ' ' << f_hertz << ' ' << a << ' ' << a_hertz << ' '
                    << solution.peak_pressure << ' ' << p_hertz << ' '
                    << a_force << ' ' << p_force << ' ' << solution.active_cells
                    << ' ' << solution.iterations << std::endl;
              if (indentation == largest)
                last_pressures[variant] = solution.pressure;
              pressures[variant] = solution.pressure;
            }
          // The pressures of this indentation with the Hertz profile
          // p0 sqrt(1 - r^2 / a^2), in result_contact_pressure_<k>.csv, k the
          // position of the indentation in the list.
          std::ofstream csv(name + "_contact_pressure_" +
                            Utilities::int_to_string(indentation_index, 2) +
                            ".csv");
          csv << "# indentation " << indentation
              << "\nu,v,r,pressure_exact_gap,pressure_screened_gap,hertz\n"
              << std::setprecision(10);
          for (unsigned int i = 0; i < n_cells; ++i)
            {
              const auto   uv = contact.centre(i);
              const double r  = std::hypot(uv[0], uv[1]);
              csv << uv[0] << ',' << uv[1] << ',' << r << ','
                  << pressures[0][i] << ',' << pressures[1][i] << ','
                  << (r < a_hertz ?
                        p_hertz * std::sqrt(1 - r * r / (a_hertz * a_hertz)) :
                        0.)
                  << '\n';
            }
          ++indentation_index;
        }

      // The pressures at the largest indentation with the Hertz profile
      // p0 sqrt(1 - r^2 / a^2).
      const double  a_hertz = std::sqrt(hertz * largest);
      const double  p_hertz = 2 * modulus * a_hertz / (numbers::PI * hertz);
      std::ofstream csv(name + "_contact_pressure.csv");
      csv << "u,v,r,pressure_exact_gap,pressure_screened_gap,hertz\n"
          << std::setprecision(10);
      for (unsigned int i = 0; i < n_cells; ++i)
        {
          const auto   uv = contact.centre(i);
          const double r  = std::hypot(uv[0], uv[1]);
          csv << uv[0] << ',' << uv[1] << ',' << r << ','
              << last_pressures[0][i] << ',' << last_pressures[1][i] << ','
              << (r < a_hertz ?
                    p_hertz * std::sqrt(1 - r * r / (a_hertz * a_hertz)) :
                    0.)
              << '\n';
        }
    }
}

template <int dim>
void
Driver<dim>::kelvin_contact_study(const ObstacleDistance &distance)
{
  if constexpr (dim != 3)
    {
      (void)distance;
      AssertThrow(false, ExcMessage("The Kelvin contact is 3d only."));
    }
  else
    {
      AssertThrow(computational_domain.body_is_sphere,
                  ExcMessage("The Kelvin contact needs a spherical body."));
      const std::string &name   = boundary_conditions.output_file_name;
      const Point<3>     centre = computational_domain.body_sphere_centre;
      const double       radius = computational_domain.body_sphere_radius;
      const auto [to_centre, on_obstacle] =
        computational_domain.distance_to_surface(centre);
      // The obstacle normal at the first contact, the smallest gap, and the
      // direction in which the cap pushes the body (Rigid motion, Direction).
      const Tensor<1, 3> normal    = (centre - on_obstacle) / to_centre;
      const double       reference = to_centre - radius;
      AssertThrow(reference > 0,
                  ExcMessage("The Kelvin contact starts from a position "
                             "where the body does not touch the obstacle."));
      const Tensor<1, 3> push = motion_direction / motion_direction.norm();
      AssertThrow(push * normal < 0,
                  ExcMessage("The Kelvin contact: the Direction of the Rigid "
                             "motion does not move the body towards the "
                             "obstacle."));
      const double hertz = hertz_radius();
      // The gap of a point of the sphere at the distance rho from a contact
      // point grows like rho^2 / (2 R*): the cells near some contact are
      // those whose gap exceeds the smallest by less than that.
      const auto near_contact = [&](const Point<3> &x, const double rho) {
        // The point of the sphere over x: cell centres lie inside it.
        const Point<3> on_sphere =
          centre + radius / x.distance(centre) * (x - centre);
        return computational_domain.distance_to_surface(on_sphere).first -
                 reference <
               rho * rho / (2 * hertz);
      };

      // The body refined about its contacts.
      auto &body = computational_domain.body_tria;
      for (unsigned int level = 0; level < contact_refinement_levels; ++level)
        {
          const double within =
            contact_refinement_radius * std::pow(0.6, level);
          for (const auto &cell : body.active_cell_iterators())
            if (near_contact(cell->center(), within))
              cell->set_refine_flag();
          body.execute_coarsening_and_refinement();
        }
      const MappingQ<2, 3> mapping(2);
      const double         modulus =
        young_modulus / (1 - poisson_ratio * poisson_ratio);
      KelvinCollocation  kelvin(body, mapping, young_modulus, poisson_ratio);
      const unsigned int n_cells = kelvin.n_cells();

      // The cells that may touch: within 1.4 Hertz radii of the largest
      // indentation from a contact; the cap on the side away from the push.
      const double largest = *std::max_element(contact_indentations.begin(),
                                               contact_indentations.end());
      const double reach   = 1.4 * std::sqrt(hertz * largest);
      std::vector<unsigned int> candidates;
      std::vector<bool>         dirichlet(n_cells, false);
      double                    smallest_cell = 1e300;
      for (unsigned int i = 0; i < n_cells; ++i)
        {
          if (near_contact(kelvin.centre(i), reach))
            {
              candidates.push_back(i);
              smallest_cell =
                std::min(smallest_cell, std::sqrt(kelvin.area(i)));
            }
          dirichlet[i] =
            (kelvin.centre(i) - centre) * (-push) > cap_height * radius;
        }
      const unsigned int    n_candidates = candidates.size();
      std::vector<Point<3>> points;
      for (const unsigned int i : candidates)
        points.push_back(kelvin.centre(i));
      // Collective: the screened gap and its gradient at the candidate
      // centres; the normal of Strategy B is grad d_kappa / |grad d_kappa|.
      const auto                screened = distance.evaluate(points, true);
      std::vector<Tensor<1, 3>> field_normal(n_candidates);
      for (unsigned int k = 0; k < n_candidates; ++k)
        field_normal[k] =
          screened[k].distance_gradient / screened[k].distance_gradient.norm();
      // Diagnostic (environment SCA_PROBE): the screened field along
      // segments tangent to the obstacle at the first contact point, at the
      // distances delta, 2 delta, 3 delta used by the iterated
      // linearisation, short (to see roughness below the cell size) and long
      // (across cells); written to <name>_probe.csv, then the study stops.
      if (std::getenv("SCA_PROBE") != nullptr)
        {
          const double largest_indentation =
            *std::max_element(contact_indentations.begin(),
                              contact_indentations.end());
          const double delta = 0.5 * largest_indentation;
          Tensor<1, 3> tangent =
            cross_product_3d(normal, std::abs(normal[0]) < 0.9 ?
                                       Tensor<1, 3>({1., 0., 0.}) :
                                       Tensor<1, 3>({0., 1., 0.}));
          tangent /= tangent.norm();
          const unsigned int    n_probe = 2001;
          const double          lengths[2] = {2e-4, 5e-2};
          std::vector<Point<3>> probe;
          for (unsigned int l = 0; l < 2; ++l)
            for (unsigned int j = 1; j <= 3; ++j)
              for (unsigned int i = 0; i < n_probe; ++i)
                {
                  const double t =
                    lengths[l] * (2. * i / (n_probe - 1) - 1.);
                  probe.push_back(on_obstacle + j * delta * normal +
                                  t * tangent);
                }
          const auto values = distance.evaluate(probe, true);
          if (this_mpi_process == 0)
            {
              std::ofstream out(name + "_probe.csv");
              out << "line,distance,t,x,y,z,phi,d,gx,gy,gz\n"
                  << std::setprecision(17);
              unsigned int k = 0;
              for (unsigned int l = 0; l < 2; ++l)
                for (unsigned int j = 1; j <= 3; ++j)
                  for (unsigned int i = 0; i < n_probe; ++i, ++k)
                    {
                      const double t =
                        lengths[l] * (2. * i / (n_probe - 1) - 1.);
                      out << l << ',' << j * delta << ',' << t << ','
                          << probe[k][0] << ',' << probe[k][1] << ','
                          << probe[k][2] << ',' << values[k].potential << ','
                          << values[k].distance << ','
                          << values[k].distance_gradient[0] << ','
                          << values[k].distance_gradient[1] << ','
                          << values[k].distance_gradient[2] << '\n';
                    }
            }
          pcout << "Kelvin contact: probe written, stopping (SCA_PROBE)"
                << std::endl;
          return;
        }
      // The exact gap and the exact obstacle normal at each cell, from its
      // closest point of the obstacle (Strategy A on a curved obstacle).
      std::vector<double>       exact(n_candidates);
      std::vector<Tensor<1, 3>> exact_normal(n_candidates);
      std::vector<Point<3>>     closest_points(n_candidates);
      double                    largest_gap_error = 0, largest_angle = 0;
      const auto to_obstacle = computational_domain.distance_to_surface(points);
      for (unsigned int k = 0; k < n_candidates; ++k)
        {
          const auto [d, closest] = to_obstacle[k];
          exact[k]          = d;
          exact_normal[k]   = (points[k] - closest) / d;
          closest_points[k] = closest;
          largest_angle =
            std::max(largest_angle,
                     std::acos(
                       std::min(1., field_normal[k] * exact_normal[k])) *
                       180 / numbers::PI);
          largest_gap_error =
            std::max(largest_gap_error,
                     std::abs(screened[k].distance - exact[k]));
        }

      // The contacts: the candidates grouped by their exact normal (within
      // 20 degrees of the first cell of a group); each has its contact
      // point, the cell of smallest gap, and is compared with Hertz alone.
      std::vector<unsigned int> contact_of(n_candidates);
      std::vector<unsigned int> first_of_contact;
      for (unsigned int k = 0; k < n_candidates; ++k)
        {
          unsigned int c = 0;
          for (; c < first_of_contact.size(); ++c)
            if (exact_normal[k] * exact_normal[first_of_contact[c]] >
                std::cos(20. * numbers::PI / 180))
              break;
          if (c == first_of_contact.size())
            first_of_contact.push_back(k);
          contact_of[k] = c;
        }
      const unsigned int        n_contacts = first_of_contact.size();
      std::vector<unsigned int> contact_cell(n_contacts);
      for (unsigned int c = 0; c < n_contacts; ++c)
        contact_cell[c] = first_of_contact[c];
      for (unsigned int k = 0; k < n_candidates; ++k)
        if (exact[k] < exact[contact_cell[contact_of[k]]])
          contact_cell[contact_of[k]] = k;

      pcout << "\n==================== Kelvin contact ===================="
            << "\n  the body has " << n_cells << " cells (" << 3 * n_cells
            << " unknowns), "
            << std::count(dirichlet.begin(), dirichlet.end(), true)
            << " in the cap"
            << "\n  " << n_candidates << " candidate cells in " << n_contacts
            << " contact(s), within " << reach
            << " of a contact point, the smallest of size " << smallest_cell
            << "\n  largest error of the screened gap there "
            << largest_gap_error
            << "\n  largest angle of the normal from grad d_kappa to the exact "
            << "one " << largest_angle << " degrees" << std::endl;

      if (this_mpi_process != 0)
        return;

      Timer timer;
      kelvin.assemble();
      const double assembly_time = timer.wall_time();
      kelvin.factorize(dirichlet);
      pcout << "  assembled in " << assembly_time
            << " s, factorised in " << timer.wall_time() - assembly_time
            << " s; assembled and factorised in " << timer.wall_time()
            << " s" << std::endl;

      // Check: a uniform uniaxial stress E e along the push, u = eps (x - c),
      // eps = e (n n - nu (I - n n)), t = sigma n on the free cells, u on
      // the cap.
      {
        const double e = 1e-3;
        Tensor<2, 3> strain, stress;
        for (unsigned int a = 0; a < 3; ++a)
          for (unsigned int b = 0; b < 3; ++b)
            {
              const double nn = push[a] * push[b];
              strain[a][b]    = e * (nn - poisson_ratio * ((a == b) - nn));
              stress[a][b]    = young_modulus * e * nn;
            }
        std::vector<Tensor<1, 3>> prescribed(n_cells);
        for (unsigned int i = 0; i < n_cells; ++i)
          prescribed[i] = dirichlet[i] ? strain * (kelvin.centre(i) - centre) :
                                         stress * kelvin.normal(i);
        const auto solution = kelvin.solve(prescribed);
        double     u_error = 0, u_scale = 0, t_error = 0;
        for (unsigned int i = 0; i < n_cells; ++i)
          if (dirichlet[i])
            t_error =
              std::max(t_error,
                       (solution[i] - stress * kelvin.normal(i)).norm());
          else
            {
              const Tensor<1, 3> u = strain * (kelvin.centre(i) - centre);
              u_error = std::max(u_error, (solution[i] - u).norm());
              u_scale = std::max(u_scale, u.norm());
            }
        pcout << "  check on a uniform uniaxial stress:"
              << "\n    largest relative error of the displacement "
              << u_error / u_scale << ","
              << "\n    largest relative error of the traction on the cap "
              << t_error / (young_modulus * e) << std::endl;
      }

      // The response to a unit push of the cap, and the compliance of the
      // candidate cells: normal displacements under unit pressures
      // (traction p n on the body, n pointing from the obstacle).
      std::vector<Tensor<1, 3>> approach(n_cells);
      for (unsigned int i = 0; i < n_cells; ++i)
        if (dirichlet[i])
          approach[i] = push;
      const auto          moved = kelvin.solve(approach);
      std::vector<double> approach_gap(n_candidates);
      std::vector<double> areas(n_candidates);
      for (unsigned int k = 0; k < n_candidates; ++k)
        {
          approach_gap[k] = exact_normal[k] * moved[candidates[k]];
          areas[k]        = kelvin.area(candidates[k]);
        }
      // The iterated linearisation needs the displacements of the
      // candidates under unit pressures along the axes, which give the
      // compliance under any directions by linearity: with it, both
      // compliances below come from them, three solves with as many
      // right-hand sides as candidates instead of five; without it, each
      // comes from a solve under its own directions.
      std::array<std::vector<std::vector<Tensor<1, 3>>>, 3> axis_response;
      if (linearisation_iterations > 0)
        {
          for (unsigned int a = 0; a < 3; ++a)
            {
              Tensor<1, 3> axis;
              axis[a]          = 1;
              axis_response[a] = kelvin.responses(
                candidates,
                std::vector<Tensor<1, 3>>(n_candidates, axis),
                candidates);
            }
          pcout << "  responses along the axes in "
                << timer.wall_time() << " s" << std::endl;
        }
      // The normal displacements of the candidates under unit pressures
      // along the directions n: C_ij = n_i . u_i(p_j = 1).
      const auto compliance_along = [&](const std::vector<Tensor<1, 3>> &n) {
        std::vector<double> matrix(n_candidates * n_candidates);
        if (linearisation_iterations > 0)
          for (unsigned int j = 0; j < n_candidates; ++j)
            for (unsigned int i = 0; i < n_candidates; ++i)
              {
                double c = 0;
                for (unsigned int a = 0; a < 3; ++a)
                  c += n[j][a] * (n[i] * axis_response[a][j][i]);
                matrix[i * n_candidates + j] = c;
              }
        else
          {
            const auto response = kelvin.responses(candidates, n, candidates);
            for (unsigned int j = 0; j < n_candidates; ++j)
              for (unsigned int i = 0; i < n_candidates; ++i)
                matrix[i * n_candidates + j] = n[i] * response[j][i];
          }
        return matrix;
      };
      const std::vector<double> compliance = compliance_along(exact_normal);
      // Strategy B: the pressure along the normal of each cell from the
      // screened field, and the gap measured along it.
      std::vector<double> field_approach_gap(n_candidates);
      for (unsigned int k = 0; k < n_candidates; ++k)
        field_approach_gap[k] = field_normal[k] * moved[candidates[k]];
      const std::vector<double> field_compliance =
        compliance_along(field_normal);
      pcout << "  compliance of the candidate cells in "
            << timer.wall_time() << " s" << std::endl;

      std::ofstream table(name + "_kelvin_contact.txt");
      table << "# E " << young_modulus << ", nu " << poisson_ratio << ", E* "
            << modulus << ", R " << hertz << ", sphere radius " << radius
            << ", " << n_cells << " cells, " << n_candidates << " candidates, "
            << n_contacts << " contacts\n# indentation gap force "
            << "hertz_force_at_indentation contact_radius "
            << "hertz_radius_at_force peak_pressure hertz_peak_at_force "
            << "active_cells iterations contact force_x force_y force_z\n"
            << std::setprecision(10);
      // The boundary slopes at the closest points, for the matched gap.
      const std::vector<double> slopes =
        distance.boundary_slopes(closest_points);
      std::vector<std::vector<double>> last_pressures(5);
      std::vector<double>              last_force(n_contacts, 0.);
      // The push that makes the exact surfaces overlap by the indentation at
      // the first contact.
      const double rate = -(push * normal);
      // The cells of the body for visualisation: vertices, centre, normal,
      // area, cap flag and candidate index.
      std::vector<int> candidate_of(n_cells, -1);
      for (unsigned int k = 0; k < n_candidates; ++k)
        candidate_of[candidates[k]] = k;
      if (write_contact_fields)
        {
          std::ofstream mesh(name + "_kelvin_mesh.csv");
          mesh << "cell,x0,y0,z0,x1,y1,z1,x2,y2,z2,x3,y3,z3,cx,cy,cz,nx,ny,nz,"
                  "area,cap,candidate\n"
               << std::setprecision(12);
          unsigned int i = 0;
          for (const auto &cell : body.active_cell_iterators())
            {
              mesh << i;
              for (const unsigned int v : cell->vertex_indices())
                for (unsigned int d = 0; d < 3; ++d)
                  mesh << ',' << cell->vertex(v)[d];
              for (unsigned int d = 0; d < 3; ++d)
                mesh << ',' << kelvin.centre(i)[d];
              for (unsigned int d = 0; d < 3; ++d)
                mesh << ',' << kelvin.normal(i)[d];
              mesh << ',' << kelvin.area(i) << ',' << int(dirichlet[i]) << ','
                   << candidate_of[i] << '\n';
              ++i;
            }
          std::ofstream summary(name + "_kelvin_fields.txt");
          summary << "# centre " << centre << "\n# radius " << radius
                  << "\n# push " << push << "\n# normal " << normal
                  << "\n# reference_gap " << reference << "\n# hertz_radius "
                  << hertz << "\n# effective_modulus " << modulus
                  << "\n# state indentation travel\n";
          for (unsigned int k = 0; k < contact_indentations.size(); ++k)
            summary << k << ' ' << contact_indentations[k] << ' '
                    << (reference + contact_indentations[k]) / rate << '\n';
        }
      std::vector<std::vector<double>> state_pressures(5);
      unsigned int                     state = 0;
      for (const double indentation : contact_indentations)
        for (unsigned int variant = 0; variant < 5; ++variant)
          {
            // Variants: exact gap, screened gap (both with the exact
            // obstacle normals, Strategy A), screened gap and normal
            // (Strategy B), the gap normalised by the length of its
            // gradient, d_kappa / |grad d_kappa| (report, remark 11.12), and
            // the gap matched by the boundary slope at the closest point,
            // d_kappa / a(pi(x)) (proposition 11.11), both with that normal.
            if (variant == 0)
              pcout << "\n  ======== indentation " << indentation
                    << " ========" << std::endl;
            const double        travel = (reference + indentation) / rate;
            const bool          field  = variant >= 2;
            std::vector<double> gap(n_candidates);
            for (unsigned int k = 0; k < n_candidates; ++k)
              {
                const double g0 =
                  variant == 0 ? exact[k] :
                  variant == 3 ? screened[k].distance /
                                   screened[k].distance_gradient.norm() :
                  variant == 4 ? screened[k].distance / slopes[k] :
                                 screened[k].distance;
                gap[k] = g0 + travel * (field ? field_approach_gap[k] :
                                                approach_gap[k]);
              }
            const std::vector<double> &matrix =
              field ? field_compliance : compliance;
            const auto solution = solve_signorini(
              [&](const unsigned int i, const unsigned int j) {
                return matrix[i * n_candidates + j];
              },
              gap,
              areas,
              false);
            AssertThrow(solution.converged,
                        ExcMessage("The contact active set did not "
                                   "converge."));
            const char *gap_name = variant == 0 ? "exact" :
                                   variant == 1 ? "screened" :
                                   variant == 2 ? "screened+normal" :
                                   variant == 3 ? "normalised+normal" :
                                                  "matched+normal";
            for (unsigned int c = 0; c < n_contacts; ++c)
              {
                // This contact alone: its force (resultant along the
                // normals used), area and peak pressure.
                double       force = 0, area = 0, peak = 0;
                unsigned int active = 0;
                Tensor<1, 3> resultant;
                for (unsigned int k = 0; k < n_candidates; ++k)
                  if (contact_of[k] == c && solution.pressure[k] > 0)
                    {
                      const double load = solution.pressure[k] * areas[k];
                      force += load;
                      area += areas[k];
                      peak = std::max(peak, solution.pressure[k]);
                      resultant +=
                        load * (field ? field_normal[k] : exact_normal[k]);
                      ++active;
                    }
                const double a = std::sqrt(area / numbers::PI);
                const double a_force =
                  std::cbrt(3 * force * hertz / (4 * modulus));
                const double p_force =
                  3 * force / (2 * numbers::PI * a_force * a_force);
                // The indentation of this contact, from its own gap and the
                // rate at which the push closes it.
                const unsigned int k0 = contact_cell[c];
                const double       own =
                  -travel * (push * exact_normal[k0]) - exact[k0];
                const double f_indentation = 4. / 3. * modulus *
                                             std::sqrt(hertz) *
                                             std::pow(std::max(own, 0.), 1.5);
                pcout << "  "
                      << (n_contacts > 1 ? "contact " + std::to_string(c) +
                                             ", " :
                                           std::string())
                      << gap_name << " gap:"
                      << "\n    force " << force << " (Hertz at the indentation "
                      << f_indentation << ")"
                      << "\n    contact radius " << a << " (Hertz at the force "
                      << a_force << ", relative error " << a / a_force - 1
                      << ")"
                      << "\n    peak pressure " << peak
                      << " (Hertz at the force " << p_force
                      << ", relative error " << peak / p_force - 1 << ")"
                      << "\n    " << active << " cells in contact, "
                      << solution.iterations << " iterations" << std::endl;
                table << indentation << ' ' << gap_name << ' ' << force << ' '
                      << f_indentation << ' ' << a << ' ' << a_force << ' '
                      << peak << ' ' << p_force << ' ' << active << ' '
                      << solution.iterations << ' ' << c << ' ' << resultant[0]
                      << ' ' << resultant[1] << ' ' << resultant[2]
                      << std::endl;
                if (indentation == largest && variant == 0)
                  last_force[c] = force;
              }
            if (indentation == largest)
              last_pressures[variant] = solution.pressure;
            state_pressures[variant] = solution.pressure;
            if (write_contact_fields && variant == 4)
              {
                // The displacement of every cell with the exact gap: the cap
                // moved, the pressures of the exact gap on the candidates.
                std::vector<Tensor<1, 3>> prescribed(n_cells);
                for (unsigned int i = 0; i < n_cells; ++i)
                  if (dirichlet[i])
                    prescribed[i] = travel * push;
                  else if (candidate_of[i] >= 0)
                    prescribed[i] = state_pressures[0][candidate_of[i]] *
                                    exact_normal[candidate_of[i]];
                const auto    unknowns = kelvin.solve(prescribed);
                std::ofstream out(name + "_kelvin_state_" +
                                  Utilities::int_to_string(state, 3) + ".csv");
                out << "cell,ux,uy,uz,p_exact,p_screened,p_screened_normal,"
                       "p_normalised,p_matched\n"
                    << std::setprecision(10);
                for (unsigned int i = 0; i < n_cells; ++i)
                  {
                    const Tensor<1, 3> u =
                      dirichlet[i] ? travel * push : unknowns[i];
                    out << i << ',' << u[0] << ',' << u[1] << ',' << u[2];
                    for (unsigned int w = 0; w < 5; ++w)
                      out << ','
                          << (candidate_of[i] >= 0 ?
                                state_pressures[w][candidate_of[i]] :
                                0.);
                    out << '\n';
                  }
                ++state;
              }
          }

      // The pressures at the largest indentation, with Hertz's profile at
      // the force of the exact gap, each cell measured from the contact
      // point of its contact in its tangent plane.
      std::ofstream csv(name + "_kelvin_contact_pressure.csv");
      csv << "contact,r,area,pressure_exact_gap,pressure_screened_gap,"
             "pressure_screened_gap_and_normal,"
             "pressure_normalised_gap_and_normal,"
             "pressure_matched_gap_and_normal,hertz\n"
          << std::setprecision(10);
      for (unsigned int k = 0; k < n_candidates; ++k)
        {
          const unsigned int c  = contact_of[k];
          const unsigned int k0 = contact_cell[c];
          Tensor<1, 3>       d  = points[k] - points[k0];
          d -= (d * exact_normal[k0]) * exact_normal[k0];
          const double r = d.norm();
          const double a_hertz =
            std::cbrt(3 * last_force[c] * hertz / (4 * modulus));
          const double p_hertz =
            3 * last_force[c] / (2 * numbers::PI * a_hertz * a_hertz);
          csv << c << ',' << r << ',' << areas[k] << ',' << last_pressures[0][k]
              << ',' << last_pressures[1][k] << ',' << last_pressures[2][k]
              << ',' << last_pressures[3][k] << ',' << last_pressures[4][k]
              << ','
              << (r < a_hertz ?
                    p_hertz * std::sqrt(1 - r * r / (a_hertz * a_hertz)) :
                    0.)
              << '\n';
        }

      if (linearisation_iterations == 0)
        return;
      // The sequential consistent linearisation (report/directions,
      // algorithm SCA): the linearised contact solved above is its first
      // step from the reference configuration. Each next step moves the
      // candidate cells by the displacement of the previous one, evaluates
      // the gap and its normal there, and solves the contact linearised
      // about these positions. A fixed point satisfies the contact
      // conditions with the gap of the variant at the deformed positions,
      // whose zero set is the obstacle for all variants: they all converge
      // to the same solution, the one with the exact gap (theorem
      // "Fixed points are exact"), at a rate which does not depend on the
      // gap for the consistent ones (theorem "Local convergence").
      AssertThrow(n_mpi_processes == 1,
                  ExcMessage("The iterated linearisation evaluates the "
                             "screened field, a collective call, on the "
                             "first process only: run on one process."));

      // Cumulative wall times of the iteration, by part: the exact distance,
      // the screened field (index 0 in the steps, 1 in the analysis of the
      // converged states) with the number of points evaluated, the active
      // set, the analysis as a whole, and the iteration as a whole.
      const auto stopped = []() {
        Timer t;
        t.reset();
        return t;
      };
      Timer                        exact_timer     = stopped();
      std::array<Timer, 2>         field_timer     = {{stopped(), stopped()}};
      std::array<unsigned long, 2> field_points    = {{0, 0}};
      Timer                        signorini_timer = stopped();
      Timer                        analysis_timer  = stopped();
      Timer                        sca_timer;
      unsigned int                 in_analysis = 0;

      // The gap of a variant and its unit normal at points y. Positions of
      // the iteration may lie slightly across the obstacle, where neither
      // the unsigned exact distance nor the one-sided screened field is the
      // gap: there the values are extrapolated along the normal n from
      // three points outside, y + j delta n, j = 1, 2, 3, exactly for the
      // exact distance, which is linear along its normals, and with an
      // error delta^3 g''' for the screened gaps.
      const auto gap_at = [&](const unsigned int              variant,
                              const std::vector<Point<3>>    &y,
                              std::vector<double>            &value,
                              std::vector<Tensor<1, 3>>      &unit_normal) {
        const unsigned int        m = y.size();
        std::vector<Point<3>>     closest(m);
        std::vector<Tensor<1, 3>> exact_n(m);
        value.resize(m);
        unit_normal.resize(m);
        exact_timer.start();
        const auto to_obstacle = computational_domain.distance_to_surface(y);
        for (unsigned int i = 0; i < m; ++i)
          {
            const auto [d, q] = to_obstacle[i];
            closest[i]        = q;
            exact_n[i]        = (y[i] - q) / d;
            value[i]          = d;
            unit_normal[i]    = exact_n[i];
          }
        exact_timer.stop();
        if (variant == 0)
          return;
        field_timer[in_analysis].start();
        field_points[in_analysis] += m;
        const auto          field = distance.evaluate(y, true);
        std::vector<double> slope;
        if (variant == 4)
          slope = distance.boundary_slopes(closest);
        field_timer[in_analysis].stop();
        for (unsigned int i = 0; i < m; ++i)
          {
            const double       g    = field[i].distance;
            const Tensor<1, 3> grad = field[i].distance_gradient;
            value[i]       = variant == 3 ? g / grad.norm() :
                             variant == 4 ? g / slope[i] :
                                            g;
            unit_normal[i] = variant == 1 ? exact_n[i] : grad / grad.norm();
          }
      };
      const double offset = 0.5 * largest;
      // With the selective extrapolation, a position farther from the
      // obstacle than a threshold, and on the side of its normal, is
      // measured where it is. The threshold is ten times the change of the
      // displacements in the last step, at least a tenth of the offset: the
      // next solve moves the gaps by about the next change, which the
      // iteration contracts below the last one, so a cell measured where it
      // is stays inactive, and neither the pressures nor the displacements
      // depend on the gaps of the inactive cells: the contact is the same
      // as with every position extrapolated. Both scales are the problem's
      // own, whatever the cells and kappa. The active cells, at the
      // obstacle, are extrapolated, and so are the points of the analysis
      // about them; the slope along the normal is known only where the gap
      // is extrapolated, NaN elsewhere.
      const double least_threshold  = 0.1 * offset;
      const auto   extrapolated_gap = [&](const unsigned int           variant,
                                        const std::vector<Point<3>> &y,
                                        std::vector<double>         &value,
                                        std::vector<Tensor<1, 3>> &unit_normal,
                                        std::vector<double>       &slope,
                                        const double               threshold) {
        const unsigned int m = y.size();
        std::vector<bool>  direct(m, false);
        if (selective_extrapolation)
          {
            exact_timer.start();
            const auto to_obstacle =
              computational_domain.distance_to_surface(y);
            exact_timer.stop();
            for (unsigned int i = 0; i < m; ++i)
              direct[i] = to_obstacle[i].first > threshold &&
                          (y[i] - to_obstacle[i].second) * unit_normal[i] > 0;
          }
        // The positions measured, one for a direct position, three for an
        // extrapolated one, the first of each at first[i].
        std::vector<Point<3>>     where;
        std::vector<unsigned int> first(m);
        for (unsigned int i = 0; i < m; ++i)
          {
            first[i] = where.size();
            if (direct[i])
              where.push_back(y[i]);
            else
              for (unsigned int j = 0; j < 3; ++j)
                where.push_back(y[i] + (j + 1) * offset * unit_normal[i]);
          }
        std::vector<double>       v;
        std::vector<Tensor<1, 3>> n;
        gap_at(variant, where, v, n);
        value.resize(m);
        slope.resize(m);
        for (unsigned int i = 0; i < m; ++i)
          {
            const unsigned int k = first[i];
            if (direct[i])
              {
                AssertThrow(std::isfinite(v[k]),
                            ExcMessage("The iterated linearisation: no gap "
                                       "at a position off the obstacle."));
                value[i]       = v[k];
                unit_normal[i] = n[k];
                slope[i]       = std::numeric_limits<double>::quiet_NaN();
                continue;
              }
            AssertThrow(std::isfinite(v[k]) && std::isfinite(v[k + 2]),
                        ExcMessage("The iterated linearisation: a shifted "
                                   "point is still across the obstacle."));
            value[i] = 3 * v[k] - 3 * v[k + 1] + v[k + 2];
            // The slope of the gap along the normal, from the quadratic
            // through the three values: 1 for a consistent gap.
            slope[i] = (-2.5 * v[k] + 4 * v[k + 1] - 1.5 * v[k + 2]) / offset;
            const Tensor<1, 3> e = 3 * n[k] - 3 * n[k + 1] + n[k + 2];
            unit_normal[i]       = e / e.norm();
          }
      };

      // The linearised iteration at a converged state, on the displacements
      // e of the active cells:
      //   e' = W (C e + A^T dp),  A e' = (A - B) e,
      // W the compliance of the active cells (displacements under unit
      // tractions), A the rows of the normals used, C = diag(p_i J_i) with
      // J_i the derivative of the normal field at the cell (the force
      // directions follow the positions), and B the rows of the gradient of
      // the gap value: B = A for a consistent gap (theorem "Local
      // convergence"), B = a A for a gap of slope a along the normal (then
      // the normal mode contracts by 1 - a). Returned: the spectral radius,
      // by the growth of |M^k v| (Gelfand's formula), and the ratio
      // |M d| / |d| for a given vector d (the observed correction).
      const auto linearised_rates =
        [&](const std::vector<unsigned int> &act,
            const std::vector<Tensor<1, 3>> &n,
            const std::vector<Tensor<2, 3>> &C,
            const std::vector<Tensor<1, 3>> &B,
            const std::vector<Tensor<1, 3>> &observed) {
          const unsigned int m = act.size();
          if (m == 0)
            return std::make_pair(0., 0.);
          const unsigned int       M3 = 3 * m;
          LAPACKFullMatrix<double> W(M3, M3);
          for (unsigned int i = 0; i < m; ++i)
            for (unsigned int j = 0; j < m; ++j)
              for (unsigned int al = 0; al < 3; ++al)
                for (unsigned int be = 0; be < 3; ++be)
                  W(3 * i + al, 3 * j + be) =
                    axis_response[be][act[j]][act[i]][al];
          LAPACKFullMatrix<double> S(m, m);
          for (unsigned int i = 0; i < m; ++i)
            for (unsigned int j = 0; j < m; ++j)
              {
                double v = 0;
                for (unsigned int al = 0; al < 3; ++al)
                  for (unsigned int be = 0; be < 3; ++be)
                    v += n[i][al] * W(3 * i + al, 3 * j + be) * n[j][be];
                S(i, j) = v;
              }
          S.compute_lu_factorization();
          const auto apply = [&](const Vector<double> &e) {
            Vector<double> f(M3), w(M3), rhs(m), traction(M3), out(M3);
            for (unsigned int i = 0; i < m; ++i)
              for (unsigned int al = 0; al < 3; ++al)
                for (unsigned int be = 0; be < 3; ++be)
                  f(3 * i + al) += C[i][al][be] * e(3 * i + be);
            W.vmult(w, f);
            for (unsigned int i = 0; i < m; ++i)
              {
                double ae = 0, be = 0, aw = 0;
                for (unsigned int al = 0; al < 3; ++al)
                  {
                    ae += n[i][al] * e(3 * i + al);
                    be += B[i][al] * e(3 * i + al);
                    aw += n[i][al] * w(3 * i + al);
                  }
                rhs(i) = ae - be - aw;
              }
            S.solve(rhs);
            for (unsigned int i = 0; i < m; ++i)
              for (unsigned int al = 0; al < 3; ++al)
                traction(3 * i + al) = rhs(i) * n[i][al];
            W.vmult(out, traction);
            out += w;
            return out;
          };
          Vector<double> v(M3);
          for (unsigned int k = 0; k < M3; ++k)
            v(k) = 1 + 0.37 * std::sin(1.7 * k);
          v /= v.l2_norm();
          double             log_growth = 0, previous = 0;
          const unsigned int steps = 120, window = 40;
          for (unsigned int k = 1; k <= steps; ++k)
            {
              v                 = apply(v);
              const double norm = v.l2_norm();
              if (norm == 0)
                return std::make_pair(0., 0.);
              log_growth += std::log(norm);
              v /= norm;
              if (k == steps - window)
                previous = log_growth;
            }
          double along = 0;
          if (!observed.empty())
            {
              Vector<double> d(M3);
              for (unsigned int i = 0; i < m; ++i)
                for (unsigned int al = 0; al < 3; ++al)
                  d(3 * i + al) = observed[act[i]][al];
              if (d.l2_norm() > 0)
                along = apply(d).l2_norm() / d.l2_norm();
            }
          return std::make_pair(std::exp((log_growth - previous) / window),
                                along);
        };
      // The model of the theory at a converged state: the normal field of
      // the exact distance (J = Hess s, the sphere's, zero on flat cells),
      // the gap of slope a along the normal; and the measured one: J and the
      // gradient of the gap value of the variant by central differences of
      // step h at the active cells.
      const auto analyse = [&](const unsigned int               variant,
                               const std::vector<Tensor<1, 3>> &u,
                               const std::vector<Tensor<1, 3>> &n_all,
                               const std::vector<double>       &a_all,
                               const std::vector<double>       &p,
                               const std::vector<Tensor<1, 3>> &observed) {
        std::vector<unsigned int> act;
        for (unsigned int k = 0; k < n_candidates; ++k)
          if (p[k] > 0)
            act.push_back(k);
        const unsigned int        m = act.size();
        std::vector<Tensor<1, 3>> n(m), B_model(m), B_measured(m);
        std::vector<Tensor<2, 3>> C_model(m), C_measured(m);
        for (unsigned int i = 0; i < m; ++i)
          {
            n[i]       = n_all[act[i]];
            AssertThrow(std::isfinite(a_all[act[i]]),
                        ExcMessage("The analysis: an active cell whose gap "
                                   "was not extrapolated."));
            B_model[i] = a_all[act[i]] * n[i];
            if (computational_domain.obstacle_is_sphere)
              {
                const Point<3> x = points[act[i]] + u[act[i]];
                Tensor<1, 3>   e =
                  x - computational_domain.obstacle_sphere_centre;
                const double r = e.norm();
                e /= r;
                const double sign =
                  (points[act[i]] -
                   computational_domain.obstacle_sphere_centre)
                        .norm() <
                      computational_domain.obstacle_sphere_radius ?
                    -1. :
                    1.;
                for (unsigned int al = 0; al < 3; ++al)
                  for (unsigned int be = 0; be < 3; ++be)
                    C_model[i][al][be] =
                      sign * p[act[i]] * ((al == be) - e[al] * e[be]) / r;
              }
          }
        // Central differences: 6 m positions, each extrapolated along the
        // converged normal.
        const double h =
          std::getenv("SCA_FD_STEP") ? std::atof(std::getenv("SCA_FD_STEP")) :
                                       1e-5;
        std::vector<Point<3>>     y(6 * m);
        std::vector<Tensor<1, 3>> nn(6 * m);
        for (unsigned int i = 0; i < m; ++i)
          for (unsigned int be = 0; be < 3; ++be)
            for (unsigned int sgn = 0; sgn < 2; ++sgn)
              {
                Point<3> x = points[act[i]] + u[act[i]];
                x[be] += (sgn == 0 ? h : -h);
                y[6 * i + 2 * be + sgn]  = x;
                nn[6 * i + 2 * be + sgn] = n[i];
              }
        std::vector<double> value, a_unused;
        extrapolated_gap(variant, y, value, nn, a_unused, least_threshold);
        for (unsigned int i = 0; i < m; ++i)
          for (unsigned int be = 0; be < 3; ++be)
            {
              const unsigned int plus = 6 * i + 2 * be, minus = plus + 1;
              B_measured[i][be] = (value[plus] - value[minus]) / (2 * h);
              for (unsigned int al = 0; al < 3; ++al)
                C_measured[i][al][be] =
                  p[act[i]] * (nn[plus][al] - nn[minus][al]) / (2 * h);
            }
        const auto model    = linearised_rates(act, n, C_model, B_model,
                                            observed);
        const auto measured = linearised_rates(act, n, C_measured,
                                               B_measured, observed);
        // Diagnostic (environment SCA_DUMP): the measured derivatives of
        // every active cell.
        if (std::getenv("SCA_DUMP") != nullptr)
          {
            std::ofstream dump(name + "_dump_" + std::to_string(variant) +
                               ".csv");
            dump << "cell,x,y,z,nx,ny,nz,p,slope_defect,normal_defect,"
                    "v_plus_minus_max,n_jump_max\n"
                 << std::setprecision(15);
            for (unsigned int i = 0; i < m; ++i)
              {
                const Point<3> x = points[act[i]] + u[act[i]];
                double         v_jump = 0, n_jump = 0;
                for (unsigned int be = 0; be < 3; ++be)
                  {
                    v_jump = std::max(v_jump,
                                      std::abs(value[6 * i + 2 * be] -
                                               value[6 * i + 2 * be + 1]));
                    n_jump = std::max(
                      n_jump,
                      (nn[6 * i + 2 * be] - nn[6 * i + 2 * be + 1]).norm());
                  }
                dump << act[i] << ',' << x[0] << ',' << x[1] << ',' << x[2]
                     << ',' << n[i][0] << ',' << n[i][1] << ',' << n[i][2]
                     << ',' << p[act[i]] << ','
                     << (B_measured[i] - n[i]).norm() << ','
                     << (C_measured[i] - C_model[i]).norm() / p[act[i]]
                     << ',' << v_jump << ',' << n_jump << '\n';
              }
          }
        // The departures of the measured derivatives from the model.
        double slope_defect = 0, normal_defect = 0, hessian_scale = 0;
        for (unsigned int i = 0; i < m; ++i)
          {
            slope_defect =
              std::max(slope_defect, (B_measured[i] - n[i]).norm());
            normal_defect = std::max(normal_defect,
                                     (C_measured[i] - C_model[i]).norm() /
                                       p[act[i]]);
            hessian_scale =
              std::max(hessian_scale, C_model[i].norm() / p[act[i]]);
          }
        return std::array<double, 7>{{model.first,
                                      model.second,
                                      measured.first,
                                      measured.second,
                                      slope_defect,
                                      normal_defect,
                                      hessian_scale}};
      };

      std::ofstream iterations(name + "_kelvin_iterations.txt");
      iterations << "# the consistent linearisation iterated, kappa "
                 << bem_problem.screened_kappa << ", offset " << offset
                 << "\n# indentation gap step contact force "
                 << "relative_to_exact_converged active_cells "
                 << "largest_displacement_change largest_penetration "
                 << "largest_normal_change_active "
                 << "largest_tangential_change_active\n"
                 << std::setprecision(12);
      const char *names[5] = {"exact",
                              "screened",
                              "screened+normal",
                              "normalised+normal",
                              "matched+normal"};
      for (const double indentation : contact_indentations)
        {
          const double              travel = (reference + indentation) / rate;
          std::vector<Tensor<1, 3>> rigid(n_candidates);
          for (unsigned int k = 0; k < n_candidates; ++k)
            rigid[k] = travel * moved[candidates[k]];
          std::vector<double> exact_force(n_contacts, 0.);
          for (unsigned int variant = 0; variant < 5; ++variant)
            {
              std::vector<Tensor<1, 3>> u(n_candidates);
              std::vector<double>       value;
              std::vector<Tensor<1, 3>> unit_normal;
              // The gap at the cell centres, gap_at(variant, points) from the
              // values of the one-step study: the exact distance, the screened
              // field and the boundary slopes there.
              value.resize(n_candidates);
              unit_normal.resize(n_candidates);
              for (unsigned int k = 0; k < n_candidates; ++k)
                {
                  const double       g    = screened[k].distance;
                  const Tensor<1, 3> grad = screened[k].distance_gradient;
                  value[k]       = variant == 0 ? exact[k] :
                                   variant == 3 ? g / grad.norm() :
                                   variant == 4 ? g / slopes[k] :
                                                  g;
                  unit_normal[k] = variant <= 1 ? exact_normal[k] :
                                                  grad / grad.norm();
                }
              std::vector<double> matrix(n_candidates * n_candidates);
              std::vector<double> gap(n_candidates);
              std::vector<bool>   active(n_candidates, false);
              double              last_change = 0;
              std::vector<double> slope(n_candidates, 1.);
              std::vector<double> pressure(n_candidates, 0.);
              // The corrections u^k - u^(k-1) of every step and their sizes.
              std::vector<std::vector<Tensor<1, 3>>> corrections;
              std::vector<double>                    sizes;
              for (unsigned int step = 1; step <= linearisation_iterations;
                   ++step)
                {
                  std::vector<Point<3>> y(n_candidates);
                  for (unsigned int k = 0; k < n_candidates; ++k)
                    y[k] = points[k] + u[k];
                  double penetration = 0;
                  if (step > 1)
                    {
                      extrapolated_gap(variant,
                                       y,
                                       value,
                                       unit_normal,
                                       slope,
                                       std::max(least_threshold,
                                                10 * last_change));
                      for (const double v : value)
                        penetration = std::max(penetration, -v);
                    }
                  for (unsigned int k = 0; k < n_candidates; ++k)
                    gap[k] = value[k] + unit_normal[k] * (rigid[k] - u[k]);
                  for (unsigned int j = 0; j < n_candidates; ++j)
                    for (unsigned int i = 0; i < n_candidates; ++i)
                      {
                        double c = 0;
                        for (unsigned int a = 0; a < 3; ++a)
                          c += unit_normal[j][a] *
                               (unit_normal[i] * axis_response[a][j][i]);
                        matrix[i * n_candidates + j] = c;
                      }
                  signorini_timer.start();
                  const auto solution = solve_signorini(
                    [&](const unsigned int i, const unsigned int j) {
                      return matrix[i * n_candidates + j];
                    },
                    gap,
                    areas,
                    false);
                  signorini_timer.stop();
                  AssertThrow(solution.converged,
                              ExcMessage("The contact active set did not "
                                         "converge."));
                  // The displacement of the candidates: the push of the
                  // cap and the pressures along the normals of this step.
                  double            change      = 0;
                  double            normal_change = 0, tangential_change = 0;
                  bool              same_active = true;
                  std::vector<bool> now_active(n_candidates);
                  std::vector<Tensor<1, 3>> correction(n_candidates);
                  for (unsigned int k = 0; k < n_candidates; ++k)
                    now_active[k] = solution.pressure[k] > 0;
                  for (unsigned int i = 0; i < n_candidates; ++i)
                    {
                      Tensor<1, 3> next = rigid[i];
                      for (unsigned int j = 0; j < n_candidates; ++j)
                        if (now_active[j])
                          for (unsigned int a = 0; a < 3; ++a)
                            next += solution.pressure[j] * unit_normal[j][a] *
                                    axis_response[a][j][i];
                      const Tensor<1, 3> difference = next - u[i];
                      correction[i]                 = difference;
                      change = std::max(change, difference.norm());
                      if (now_active[i])
                        {
                          const double along = unit_normal[i] * difference;
                          normal_change =
                            std::max(normal_change, std::abs(along));
                          tangential_change =
                            std::max(tangential_change,
                                     (difference - along * unit_normal[i])
                                       .norm());
                        }
                      u[i]   = next;
                      same_active &= now_active[i] == active[i];
                    }
                  active   = now_active;
                  pressure = solution.pressure;
                  std::vector<double>       force(n_contacts, 0.);
                  std::vector<unsigned int> n_active(n_contacts, 0);
                  for (unsigned int k = 0; k < n_candidates; ++k)
                    if (now_active[k])
                      {
                        force[contact_of[k]] +=
                          solution.pressure[k] * areas[k];
                        ++n_active[contact_of[k]];
                      }
                  const bool done =
                    step > 1 && same_active &&
                    change < linearisation_tolerance * largest;
                  for (unsigned int c = 0; c < n_contacts; ++c)
                    {
                      if (variant == 0)
                        exact_force[c] = force[c];
                      const double relative =
                        exact_force[c] > 0 ? force[c] / exact_force[c] - 1 :
                                             0.;
                      pcout << "Kelvin contact"
                            << (n_contacts > 1 ? " " + std::to_string(c) : "")
                            << ": indentation " << indentation << ", "
                            << names[variant] << " gap, step " << step
                            << ": force " << force[c]
                            << " (relative to the exact gap converged "
                            << (variant == 0 ? 0. : relative) << "), "
                            << n_active[c] << " cells in contact, "
                            << "displacement change " << change
                            << (step > 1 ? " (ratio " +
                                             std::to_string(change /
                                                            last_change) +
                                             ")" :
                                           std::string())
                            << ", penetration " << penetration << std::endl;
                      iterations << indentation << ' ' << names[variant]
                                 << ' ' << step << ' ' << c << ' ' << force[c]
                                 << ' ' << (variant == 0 ? 0. : relative)
                                 << ' ' << n_active[c] << ' ' << change << ' '
                                 << penetration << ' ' << normal_change << ' '
                                 << tangential_change << '\n';
                    }
                  last_change = change;
                  corrections.push_back(correction);
                  sizes.push_back(change);
                  if (done)
                    break;
                }
              // The last correction well above round-off, from the second
              // step on, and the ratio of the next one to it.
              std::vector<Tensor<1, 3>> observed;
              double                    observed_ratio = 0;
              for (unsigned int k = 1; k + 1 < sizes.size(); ++k)
                if (sizes[k + 1] > 1e-12)
                  {
                    observed       = corrections[k];
                    double num = 0, den = 0;
                    for (unsigned int i = 0; i < n_candidates; ++i)
                      if (pressure[i] > 0)
                        {
                          num += corrections[k + 1][i].norm_square();
                          den += corrections[k][i].norm_square();
                        }
                    observed_ratio = std::sqrt(num / den);
                  }
              if (!linearisation_analysis)
                {
                  iterations << "# rates " << indentation << ' '
                             << names[variant] << " observed "
                             << observed_ratio << '\n';
                  continue;
                }
              analysis_timer.start();
              in_analysis = 1;
              const auto r = analyse(variant, u, unit_normal, slope, pressure,
                                     observed);
              in_analysis = 0;
              analysis_timer.stop();
              iterations << "# rates " << indentation << ' ' << names[variant]
                         << " model_radius " << r[0] << " model_along "
                         << r[1] << " measured_radius " << r[2]
                         << " measured_along " << r[3] << " observed "
                         << observed_ratio << " slope_defect " << r[4]
                         << " normal_defect " << r[5] << " curvature "
                         << r[6] << '\n';
            }
        }
      std::ostringstream timing;
      timing << "iteration " << sca_timer.wall_time()
             << " s: exact distance " << exact_timer.wall_time()
             << " s, screened field in the steps "
             << field_timer[0].wall_time() << " s (" << field_points[0]
             << " points), active set " << signorini_timer.wall_time()
             << " s, analysis " << analysis_timer.wall_time()
             << " s (of which screened field " << field_timer[1].wall_time()
             << " s, " << field_points[1] << " points)";
      pcout << "  timing of the " << timing.str() << std::endl;
      iterations << "# timing " << timing.str() << '\n';
    }
}

template class Driver<2>;
template class Driver<3>;
