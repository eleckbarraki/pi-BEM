#include "screened_dirichlet_flux.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_values.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/solver_cg.h>

#include "galerkin_panel_pair_integrator.h"

Vector<double>
screened_dirichlet_flux(const Mapping<2, 3>    &mapping,
                        const DoFHandler<2, 3> &dof_handler,
                        const Function<3>      &trace,
                        const double            kappa,
                        const bool              exterior,
                        const unsigned int      quadrature_order,
                        const MPI_Comm          comm)
{
  AssertThrow(kappa > 0,
              ExcMessage("The exterior and the interior field need the "
                         "screened kernel, kappa > 0."));
  const FiniteElement<2, 3> &fe = dof_handler.get_fe();
  const unsigned int         n  = dof_handler.n_dofs();

  // The orientation of the mesh, from the sign of int n . x = 3 |Omega|, and
  // the moments of the trace.
  const QGauss<2> rule(quadrature_order + 2);
  FEValues<2, 3>  values(mapping,
                        fe,
                        rule,
                        update_values | update_normal_vectors |
                          update_quadrature_points | update_JxW_values);
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  double                               position_flux = 0;
  Vector<double>                       moments(n);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      values.reinit(cell);
      cell->get_dof_indices(indices);
      for (const unsigned int q : values.quadrature_point_indices())
        {
          const Point<3> &y = values.quadrature_point(q);
          position_flux += values.normal_vector(q) * y * values.JxW(q);
          const double weighted = trace.value(y) * values.JxW(q);
          for (const unsigned int i : values.dof_indices())
            moments(indices[i]) += weighted * values.shape_value(i, q);
        }
    }
  const double sigma = (position_flux > 0) == exterior ? -1. : 1.;

  // The parameters of the singular and near rules of BEMProblem.
  GalerkinPanelPairIntegrator<3> integrator(
    mapping, fe, GalerkinSingularQuadrature::sauter_schwab, 7, 4, 0.5, 3, 6);
  integrator.set_screening(kappa);
  integrator.set_light_geometry(true);
  AffineConstraints<double> constraints;
  constraints.close();

  // The integrator returns -K phi, the sign of the right-hand side in the
  // convention of BEMProblem.
  FullMatrix<double> single_layer(n, n);
  Vector<double>     minus_double_layer(n);
  // The test cells are dealt out in turn to the processes, by subdomains
  // that are put back afterwards.
  const unsigned int rank  = Utilities::MPI::this_mpi_process(comm),
                     ranks = Utilities::MPI::n_mpi_processes(comm);
  std::vector<types::subdomain_id> subdomains;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      subdomains.push_back(cell->subdomain_id());
      cell->set_subdomain_id(cell->active_cell_index() % ranks);
    }
  integrator.assemble_single_layer_and_double_layer_rhs(
    dof_handler,
    constraints,
    single_layer,
    minus_double_layer,
    quadrature_order,
    trace,
    ranks > 1 ? rank : numbers::invalid_subdomain_id);
  for (const auto &cell : dof_handler.active_cell_iterators())
    cell->set_subdomain_id(subdomains[cell->active_cell_index()]);
  if (ranks > 1)
    {
      Utilities::MPI::sum(single_layer, comm, single_layer);
      Utilities::MPI::sum(minus_double_layer, comm, minus_double_layer);
    }
  Vector<double> rhs(n);
  rhs.add(0.5 * sigma, moments, -1., minus_double_layer);

  // The diagonal takes care of the sizes of the cells of a graded mesh.
  Vector<double>                         flux(n);
  Vector<double>                         diagonal(n);
  for (unsigned int i = 0; i < n; ++i)
    diagonal(i) = 1. / single_layer(i, i);
  SolverControl            control(n + 100, 1e-12 * rhs.l2_norm());
  SolverCG<Vector<double>> solver(control);
  // The products by rows.
  struct
  {
    const FullMatrix<double> &matrix;
    const unsigned int        begin, end;
    const MPI_Comm            comm;
    void
    vmult(Vector<double> &dst, const Vector<double> &src) const
    {
      dst = 0;
      for (unsigned int i = begin; i < end; ++i)
        {
          const double *row = &matrix(i, 0);
          double        sum = 0;
          for (unsigned int j = 0; j < src.size(); ++j)
            sum += row[j] * src(j);
          dst(i) = sum;
        }
      Utilities::MPI::sum(dst, comm, dst);
    }
  } const rows{single_layer,
               static_cast<unsigned int>(std::size_t(n) * rank / ranks),
               static_cast<unsigned int>(std::size_t(n) * (rank + 1) / ranks),
               comm};
  solver.solve(rows,
               flux,
               rhs,
               DiagonalMatrix<Vector<double>>(diagonal));
  return flux;
}
