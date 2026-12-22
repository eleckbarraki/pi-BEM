// Driver::two_body_contact_study(): the contact of two elastic bodies from
// the parameter file.

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/timer.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/rtree.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>

#include "../include/driver.h"
#include "../include/kelvin_collocation.h"
#include "../include/two_body_contact.h"

namespace
{
  // Above this number of cells the multipole method, without matrices.
  const unsigned int largest_dense = 2000;

  // The distance to the obstacle of points and their closest points on it.
  using Distance = std::function<std::vector<std::pair<double, Point<3>>>(
    const std::vector<Point<3>> &)>;

  // The cells of the body that may touch when the surfaces overlap by
  // indentation, those whose gap exceeds the smallest by less than 1.2 times
  // it somewhere: the gap changes from the centre of a cell by at most half
  // its diameter.
  struct Zone
  {
    std::vector<Triangulation<2, 3>::active_cell_iterator> cells;
    std::vector<Point<3>>                                  feet;
    double                                                 smallest_gap;
  };

  Zone
  contact_zone(const Triangulation<2, 3> &body,
               const Mapping<2, 3>       &mapping,
               const Distance            &distance,
               const double               indentation)
  {
    std::vector<Point<3>> centres;
    for (const auto &cell : body.active_cell_iterators())
      centres.push_back(
        mapping.transform_unit_to_real_cell(cell, Point<2>(0.5, 0.5)));
    const auto gaps = distance(centres);
    Zone       zone;
    zone.smallest_gap = std::numeric_limits<double>::max();
    for (const auto &gap : gaps)
      zone.smallest_gap = std::min(zone.smallest_gap, gap.first);
    for (const auto &cell : body.active_cell_iterators())
      {
        const auto &[gap, foot] = gaps[cell->active_cell_index()];
        if (gap - 0.5 * cell->diameter() <
            zone.smallest_gap + 1.2 * indentation)
          {
            zone.cells.push_back(cell);
            zone.feet.push_back(foot);
          }
      }
    return zone;
  }


  // Refine the obstacle opposite to the zone until no cell there is larger
  // than those of the body: the rule of TwoBodyContact.
  void
  refine_opposite(Triangulation<2, 3> &obstacle, const Zone &zone)
  {
    std::vector<std::pair<BoundingBox<3>, unsigned int>> boxes;
    for (unsigned int i = 0; i < zone.cells.size(); ++i)
      {
        boxes.emplace_back(BoundingBox<3>({zone.feet[i], zone.feet[i]}), i);
        boxes.back().first.extend(2 * zone.cells[i]->diameter());
      }
    const auto tree = pack_rtree(boxes);
    for (bool changed = true; changed;)
      {
        changed = false;
        for (const auto &cell : obstacle.active_cell_iterators())
          {
            auto box = cell->bounding_box();
            box.extend(0.1 * cell->diameter());
            std::vector<std::pair<BoundingBox<3>, unsigned int>> near;
            tree.query(boost::geometry::index::intersects(box),
                       std::back_inserter(near));
            for (const auto &hit : near)
              if (cell->diameter() >
                  (1 + 1e-6) * zone.cells[hit.second]->diameter())
                {
                  cell->set_refine_flag();
                  changed = true;
                  break;
                }
          }
        if (changed)
          obstacle.execute_coarsening_and_refinement();
      }
  }


  // The collocation of a body, held on the cells farther along away from its
  // middle than cap times half its extent; of the medium around a cavity,
  // held at infinity alone.
  std::unique_ptr<KelvinCollocation>
  make_kelvin(const Triangulation<2, 3> &tria,
              const Mapping<2, 3>       &mapping,
              const double               young_modulus,
              const double               poisson_ratio,
              const Tensor<1, 3>        &away,
              const double               cap,
              const bool                 linear_displacements,
              const bool                 cavity,
              const MPI_Comm             comm)
  {
    auto kelvin = std::make_unique<KelvinCollocation>(
      tria, mapping, young_modulus, poisson_ratio, comm, cavity);
    double lower = std::numeric_limits<double>::max(), upper = -lower;
    for (const auto &cell : tria.active_cell_iterators())
      for (const unsigned int v : cell->vertex_indices())
        {
          const double height = away * (cell->vertex(v) - Point<3>());
          lower               = std::min(lower, height);
          upper               = std::max(upper, height);
        }
    std::vector<bool> held(kelvin->n_cells());
    for (unsigned int i = 0; i < held.size(); ++i)
      held[i] = !cavity && away * (kelvin->centre(i) - Point<3>()) -
                               0.5 * (lower + upper) >
                             cap * 0.5 * (upper - lower);
    AssertThrow(cavity ||
                  std::count(held.begin(), held.end(), true) > 0,
                ExcMessage("Two-body contact: no cell of a body is held; "
                           "lower its cap height."));
    if (kelvin->n_cells() > largest_dense)
      kelvin->assemble_multipole(linear_displacements,
                                 KelvinCollocation::MultipoleData());
    else
      kelvin->assemble(linear_displacements);
    kelvin->factorize(held);
    return kelvin;
  }


  // Whether x is inside of the closed surface, by the solid angle under
  // which it sees it, 4 pi or 0; for points not close to it.
  bool
  is_inside(const Triangulation<2, 3> &tria,
            const Mapping<2, 3>       &mapping,
            const Point<3>            &x)
  {
    const FE_DGQ<2, 3> fe(0);
    FEValues<2, 3>     values(mapping,
                          fe,
                          QGauss<2>(6),
                          update_quadrature_points | update_normal_vectors |
                            update_JxW_values);
    double             angle = 0;
    for (const auto &cell : tria.active_cell_iterators())
      {
        values.reinit(cell);
        for (const unsigned int q : values.quadrature_point_indices())
          {
            const Tensor<1, 3> r = values.quadrature_point(q) - x;
            angle += values.normal_vector(q) * r / std::pow(r.norm(), 3) *
                     values.JxW(q);
          }
      }
    return std::abs(angle) > 2 * numbers::PI;
  }


  // The separate contacts: the active cells joined to those closer than the
  // sum of their diameters. The contact of each candidate, or invalid.
  std::vector<unsigned int>
  separate_contacts(const std::vector<Point<3>> &centres,
                    const std::vector<double>   &diameters,
                    const std::vector<double>   &pressure,
                    unsigned int                &n_contacts)
  {
    std::vector<std::pair<BoundingBox<3>, unsigned int>> boxes;
    for (unsigned int i = 0; i < centres.size(); ++i)
      if (pressure[i] > 0)
        {
          boxes.emplace_back(BoundingBox<3>({centres[i], centres[i]}), i);
          boxes.back().first.extend(0.5 * diameters[i]);
        }
    const auto                tree = pack_rtree(boxes);
    std::vector<unsigned int> contact(centres.size(),
                                      numbers::invalid_unsigned_int);
    n_contacts = 0;
    for (const auto &first : boxes)
      {
        if (contact[first.second] != numbers::invalid_unsigned_int)
          continue;
        contact[first.second]           = n_contacts;
        std::vector<unsigned int> stack = {first.second};
        while (!stack.empty())
          {
            const unsigned int i = stack.back();
            stack.pop_back();
            BoundingBox<3> around({centres[i], centres[i]});
            around.extend(diameters[i]);
            std::vector<std::pair<BoundingBox<3>, unsigned int>> near;
            tree.query(boost::geometry::index::intersects(around),
                       std::back_inserter(near));
            for (const auto &hit : near)
              if (contact[hit.second] == numbers::invalid_unsigned_int)
                {
                  contact[hit.second] = n_contacts;
                  stack.push_back(hit.second);
                }
          }
        ++n_contacts;
      }
    return contact;
  }


  // The pressures over the parts of the cells in contact.
  void
  write_samples(const std::string                         &file,
                const std::vector<TwoBodyContact::Sample> &samples)
  {
    std::ofstream csv(file);
    csv << "x,y,z,area,pressure\n" << std::setprecision(10);
    for (const auto &sample : samples)
      if (sample.pressure > 0)
        {
          for (unsigned int d = 0; d < 3; ++d)
            csv << sample.point[d] << ',';
          csv << sample.area << ',' << sample.pressure << '\n';
        }
  }


  void
  write_fields(const std::string            &file,
               const Triangulation<2, 3>    &tria,
               const Mapping<2, 3>          &mapping,
               const TwoBodyContact::Fields &fields)
  {
    const FESystem<2, 3> fe(FE_DGQ<2, 3>(0), 3);
    DoFHandler<2, 3>     dof_handler(tria);
    dof_handler.distribute_dofs(fe);
    Vector<double> displacement(dof_handler.n_dofs()),
      traction(dof_handler.n_dofs());
    std::vector<types::global_dof_index> dofs(3);
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        cell->get_dof_indices(dofs);
        for (unsigned int d = 0; d < 3; ++d)
          {
            const unsigned int c  = fe.system_to_component_index(d).first;
            const unsigned int i  = cell->active_cell_index();
            displacement(dofs[d]) = fields.displacement[i][c];
            traction(dofs[d])     = fields.traction[i][c];
          }
      }
    DataOut<2, 3> data_out;
    data_out.attach_dof_handler(dof_handler);
    const std::vector<DataComponentInterpretation::DataComponentInterpretation>
      vector(3, DataComponentInterpretation::component_is_part_of_vector);
    data_out.add_data_vector(displacement,
                             std::vector<std::string>(3, "displacement"),
                             DataOut<2, 3>::type_dof_data,
                             vector);
    data_out.add_data_vector(traction,
                             std::vector<std::string>(3, "traction"),
                             DataOut<2, 3>::type_dof_data,
                             vector);
    data_out.build_patches(mapping, 2, DataOut<2, 3>::curved_inner_cells);
    std::ofstream out(file);
    data_out.write_vtu(out);
  }
} // namespace


template <int dim>
void
Driver<dim>::two_body_contact_study()
{
  if constexpr (dim != 3)
    AssertThrow(false, ExcMessage("The two-body contact is 3d only."));
  else
    {
      const std::string &name     = boundary_conditions.output_file_name;
      const double       kappa    = bem_problem.screened_kappa;
      auto              &body     = computational_domain.body_tria;
      auto              &obstacle = computational_domain.tria;
      AssertThrow(kappa > 0,
                  ExcMessage("The two-body contact takes the gap from the "
                             "screened field: Screened Kappa must be "
                             "positive."));
      AssertThrow(motion_direction.norm() > 0,
                  ExcMessage("Rigid motion: the Direction is zero."));
      const Tensor<1, 3> push = motion_direction / motion_direction.norm();
      const double       largest =
        *std::max_element(contact_indentations.begin(),
                          contact_indentations.end());
      AssertThrow(largest > 0,
                  ExcMessage("The two-body contact needs a positive "
                             "indentation."));
      const auto distance = [&](const std::vector<Point<3>> &points) {
        return computational_domain.distance_to_surface(points);
      };
      const MappingQ<2, 3> mapping(2);
      if (!motion_displacements.empty())
        computational_domain.translate_body(motion_displacements.back() *
                                            push);

      // An obstacle that surrounds the body is a cavity in a medium without
      // end.
      const bool cavity =
        is_inside(obstacle, mapping, body.begin_active()->center());

      // The meshes: the body where it may touch, then the obstacle opposite.
      Timer timer;
      body.refine_global(body_refinement_level);
      for (unsigned int level = 0; level < contact_refinement_levels; ++level)
        {
          for (const auto &cell :
               contact_zone(body, mapping, distance, largest).cells)
            cell->set_refine_flag();
          body.execute_coarsening_and_refinement();
        }
      const Zone   zone     = contact_zone(body, mapping, distance, largest);
      const double estimate = zone.smallest_gap;
      AssertThrow(estimate > 0,
                  ExcMessage("The two-body contact starts from a position "
                             "where the bodies do not touch."));
      refine_opposite(obstacle, zone);
      const double mesh_time = timer.wall_time();
      pcout << "Two-body contact: the body has " << body.n_active_cells()
            << " cells, the obstacle" << (cavity ? ", a cavity, " : " ")
            << obstacle.n_active_cells() << std::endl;

      const auto kelvin_A = make_kelvin(body,
                                        mapping,
                                        young_modulus,
                                        poisson_ratio,
                                        -push,
                                        cap_height,
                                        linear_displacements,
                                        false,
                                        mpi_communicator);
      const auto kelvin_B = make_kelvin(obstacle,
                                        mapping,
                                        obstacle_young_modulus,
                                        obstacle_poisson_ratio,
                                        push,
                                        obstacle_cap_height,
                                        linear_displacements,
                                        cavity,
                                        mpi_communicator);
      const double bodies_time = timer.wall_time() - mesh_time;

      TwoBodyContact::AdditionalData contact_data;
      contact_data.reconstruct_pressures = reconstruct_pressures;
      DeformedContact deformed({body, mapping, *kelvin_A},
                               {obstacle, mapping, *kelvin_B},
                               kappa,
                               estimate + 1.2 * largest,
                               contact_data);
      // The linearisation about the undeformed bodies; the first update of
      // deformed replaces it.
      const std::vector<unsigned int> candidates =
        deformed.linearised().candidates();
      const std::vector<Tensor<1, 3>> normals =
        deformed.linearised().normals();
      const std::vector<double> gaps = deformed.linearised().gaps();
      const unsigned int        n    = candidates.size();
      const double              modulus =
        1. / ((1 - poisson_ratio * poisson_ratio) / young_modulus +
              (1 - obstacle_poisson_ratio * obstacle_poisson_ratio) /
                obstacle_young_modulus);

      // The point of the first contact: the smallest gap on a grid of the
      // cells around the candidate with the smallest one at its centre.
      std::vector<double> diameters;
      for (const auto &cell : body.active_cell_iterators())
        diameters.push_back(cell->diameter());
      const unsigned int closest =
        candidates[std::min_element(gaps.begin(), gaps.end()) - gaps.begin()];
      std::vector<Point<3>> grid;
      {
        const std::set<unsigned int> candidate(candidates.begin(),
                                               candidates.end());
        const unsigned int           m = 16;
        for (const auto &cell : body.active_cell_iterators())
          {
            const unsigned int i = cell->active_cell_index();
            if (candidate.count(i) > 0 &&
                kelvin_A->centre(i).distance(kelvin_A->centre(closest)) <
                  0.8 * (diameters[i] + diameters[closest]))
              for (unsigned int a = 0; a <= m; ++a)
                for (unsigned int b = 0; b <= m; ++b)
                  grid.push_back(mapping.transform_unit_to_real_cell(
                    cell, Point<2>(double(a) / m, double(b) / m)));
          }
      }
      const auto   on_grid = deformed.linearised().field()->evaluate(grid);
      const auto   first   = *std::min_element(on_grid.begin(),
                                           on_grid.end(),
                                           [](const auto &a, const auto &b) {
                                             return a.distance < b.distance;
                                           });
      const double rate    = -(push * first.normal);
      AssertThrow(rate > 0,
                  ExcMessage("The Direction of the Rigid motion does not move "
                             "the body towards the obstacle."));
      const double contact_time = timer.wall_time() - mesh_time - bodies_time;

      const auto held = [](const KelvinCollocation &kelvin) {
        unsigned int count = 0;
        for (unsigned int i = 0; i < kelvin.n_cells(); ++i)
          count += kelvin.is_dirichlet(i);
        return count;
      };
      pcout << "Two-body contact: " << held(*kelvin_A) << " and "
            << held(*kelvin_B) << " cells held, " << n
            << " cells of the body that may touch and "
            << deformed.linearised().opposite_cells().size()
            << " opposite to them, largest ratio of their sizes "
            << deformed.linearised().largest_cell_ratio() << "; screened field with kappa "
            << kappa << " on " << deformed.linearised().field()->n_cells()
            << " cells, smallest gap " << first.distance << " at "
            << first.foot << std::endl;
      if (young_modulus / (1 - poisson_ratio * poisson_ratio) >
          10 * obstacle_young_modulus /
            (1 - obstacle_poisson_ratio * obstacle_poisson_ratio))
        pcout << "Two-body contact: WARNING, the body is much stiffer than "
              << "the obstacle, and its pressures may oscillate: exchange "
              << "the two (Body material ids)." << std::endl;

      const bool   sphere = computational_domain.body_is_sphere;
      const double radius = sphere ? hertz_radius() : 0.;
      std::ofstream table;
      if (this_mpi_process == 0)
        {
          table.open(name + "_two_body_contact.txt");
          table << "# E " << young_modulus << " and " << obstacle_young_modulus
                << ", nu " << poisson_ratio << " and "
                << obstacle_poisson_ratio << ", E* " << modulus << ", "
                << body.n_active_cells() << " and "
                << obstacle.n_active_cells() << " cells, kappa " << kappa
                << ", smallest gap " << first.distance
                << "\n# Hertz at the force of each contact, for a spherical "
                   "body on a flat or spherical obstacle, else nan\n"
                << "# indentation travel contact force_x force_y force_z "
                   "centre_x centre_y centre_z contact_radius hertz_radius "
                   "peak_pressure hertz_peak active_cells iterations "
                   "linearisations last_change\n"
                << std::setprecision(10);
        }

      // By cell of the body, for each indentation.
      std::vector<std::vector<double>> pressures;
      for (unsigned int state = 0; state < contact_indentations.size();
           ++state)
        {
          const double indentation = contact_indentations[state];
          const double travel      = (first.distance + indentation) / rate;
          std::vector<double> changes;
          const auto          solution = deformed.solve(travel * push,
                                               linearisation_iterations,
                                               linearisation_tolerance,
                                               &changes);
          const TwoBodyContact &contact = deformed.linearised();
          const auto           &cells   = contact.candidates();
          std::vector<Point<3>> centres;
          std::vector<double>   sizes;
          pressures.emplace_back(kelvin_A->n_cells(), 0.);
          for (unsigned int k = 0; k < cells.size(); ++k)
            {
              centres.push_back(kelvin_A->centre(cells[k]));
              sizes.push_back(diameters[cells[k]]);
              pressures.back()[cells[k]] = solution.pressure[k];
            }
          // Of each cell the part in contact, its first moment of the
          // pressure and its peak.
          const bool varying = !solution.sample_pressure.empty();
          std::vector<double>       part(cells.size(), 0.), peaks(part);
          std::vector<Tensor<1, 3>> moments(cells.size());
          std::vector<TwoBodyContact::Sample> samples;
          if (varying)
            {
              samples = contact.samples(solution);
              for (const auto &sample : samples)
                if (sample.pressure > 0)
                  {
                    const unsigned int k = sample.candidate;
                    part[k] += sample.area;
                    peaks[k] = std::max(peaks[k], sample.pressure);
                    moments[k] += sample.pressure * sample.area *
                                  (sample.point - Point<3>());
                  }
            }
          else
            for (unsigned int k = 0; k < cells.size(); ++k)
              if (solution.pressure[k] > 0)
                {
                  part[k]    = contact.areas()[k];
                  peaks[k]   = solution.pressure[k];
                  moments[k] = solution.pressure[k] * part[k] *
                               (centres[k] - Point<3>());
                }
          unsigned int n_contacts = 0;
          const auto   contact_of = separate_contacts(centres,
                                                    sizes,
                                                    solution.pressure,
                                                    n_contacts);
          pcout << "Two-body contact: indentation " << indentation
                << ", force " << solution.resultant << ", " << n_contacts
                << " contact(s), " << solution.iterations << " iterations"
                << std::endl;
          if (!changes.empty())
            {
              pcout << "  about the deformed bodies, relative changes of the "
                    << "pressures";
              for (const double change : changes)
                pcout << ' ' << change;
              pcout << std::endl;
              if (changes.back() >= linearisation_tolerance)
                pcout << "Two-body contact: WARNING, the tolerance of the "
                      << "linearisation is not reached" << std::endl;
            }
          if (indentation > 0 && solution.active_cells < 12 * n_contacts + 1)
            pcout << "Two-body contact: WARNING, only "
                  << solution.active_cells << " cells in contact, too few "
                  << "for this indentation: raise the Contact refinement "
                  << "levels." << std::endl;
          if (reconstruct_pressures && indentation > 0 && !varying)
            pcout << "Two-body contact: WARNING, too few cells in contact "
                  << "to reconstruct the pressures: constant on the cells"
                  << std::endl;
          for (unsigned int c = 0; c < n_contacts; ++c)
            {
              Tensor<1, 3> force;
              Tensor<1, 3> centre;
              double       load = 0, area = 0, peak = 0;
              unsigned int active = 0;
              for (unsigned int k = 0; k < cells.size(); ++k)
                if (contact_of[k] == c)
                  {
                    const double p = solution.pressure[k] * contact.areas()[k];
                    force += p * contact.normals()[k];
                    centre += moments[k];
                    load += p;
                    area += part[k];
                    peak = std::max(peak, peaks[k]);
                    // Without the cells that the contact only enters.
                    active += !varying || solution.centre_pressure[k] > 0;
                  }
              centre /= load;
              const double nan = std::numeric_limits<double>::quiet_NaN();
              const double a   = std::sqrt(area / numbers::PI);
              const double a_hertz =
                sphere ? std::cbrt(3 * force.norm() * radius / (4 * modulus)) :
                         nan;
              const double p_hertz =
                3 * force.norm() / (2 * numbers::PI * a_hertz * a_hertz);
              pcout << "  contact " << c << " at " << centre << ": force "
                    << force.norm() << ", contact radius " << a
                    << ", peak pressure " << peak << ", " << active
                    << " cells";
              if (sphere)
                pcout << " (Hertz at the force: radius " << a_hertz
                      << ", relative error " << a / a_hertz - 1
                      << "; peak " << p_hertz << ", relative error "
                      << peak / p_hertz - 1 << ")";
              pcout << std::endl;
              if (this_mpi_process == 0)
                table << indentation << ' ' << travel << ' ' << c << ' '
                      << force << ' ' << centre << ' ' << a << ' ' << a_hertz
                      << ' ' << peak << ' ' << p_hertz << ' ' << active << ' '
                      << solution.iterations << ' ' << changes.size() << ' '
                      << (changes.empty() ? nan : changes.back())
                      << std::endl;
            }

          if (write_contact_fields)
            {
              const auto [of_body, of_obstacle] =
                contact.fields(solution, travel * push);
              // The forces that hold the bodies balance the contact.
              const auto reaction = [](const KelvinCollocation      &kelvin,
                                       const TwoBodyContact::Fields &fields) {
                Tensor<1, 3> sum;
                for (unsigned int i = 0; i < kelvin.n_cells(); ++i)
                  if (kelvin.is_dirichlet(i))
                    sum += kelvin.area(i) * fields.traction[i];
                return sum;
              };
              const Tensor<1, 3> &force = solution.resultant;
              if (force.norm() > 0)
                {
                  pcout << "  forces that hold the bodies against that of the "
                        << "contact, relative errors "
                        << (reaction(*kelvin_A, of_body) + force).norm() /
                             force.norm();
                  // Nothing holds a cavity.
                  if (!cavity)
                    pcout << " and "
                          << (reaction(*kelvin_B, of_obstacle) - force)
                                 .norm() /
                               force.norm();
                  pcout << std::endl;
                }
              if (this_mpi_process == 0)
                {
                  const std::string end =
                    "_" + Utilities::int_to_string(state, 3) + ".vtu";
                  write_fields(name + "_two_body_body" + end,
                               body,
                               mapping,
                               of_body);
                  write_fields(name + "_two_body_obstacle" + end,
                               obstacle,
                               mapping,
                               of_obstacle);
                  if (varying)
                    write_samples(name + "_two_body_samples_" +
                                    Utilities::int_to_string(state, 3) +
                                    ".csv",
                                  samples);
                }
            }
        }

      if (this_mpi_process == 0)
        {
          std::ofstream csv(name + "_two_body_pressure.csv");
          csv << "x,y,z,normal_x,normal_y,normal_z,area,gap";
          for (const double indentation : contact_indentations)
            csv << ",pressure_" << indentation;
          csv << '\n' << std::setprecision(10);
          // Any other cell that touches once the bodies are deformed has
          // no undeformed gap.
          std::vector<int> row(kelvin_A->n_cells(), -1);
          for (unsigned int k = 0; k < n; ++k)
            row[candidates[k]] = k;
          for (unsigned int i = 0; i < kelvin_A->n_cells(); ++i)
            {
              const int k = row[i];
              if (k < 0 && std::none_of(pressures.begin(),
                                        pressures.end(),
                                        [i](const std::vector<double> &p) {
                                          return p[i] > 0;
                                        }))
                continue;
              const double nan = std::numeric_limits<double>::quiet_NaN();
              for (unsigned int d = 0; d < 3; ++d)
                csv << kelvin_A->centre(i)[d] << ',';
              for (unsigned int d = 0; d < 3; ++d)
                csv << (k < 0 ? nan : normals[k][d]) << ',';
              csv << kelvin_A->area(i) << ',' << (k < 0 ? nan : gaps[k]);
              for (const auto &pressure : pressures)
                csv << ',' << pressure[i];
              csv << '\n';
            }
        }
      pcout << "Two-body contact: meshes " << mesh_time << " s, bodies "
            << bodies_time << " s, field and transfer " << contact_time
            << " s, solutions and output "
            << timer.wall_time() - mesh_time - bodies_time - contact_time
            << " s" << std::endl;
    }
}

template void
Driver<2>::two_body_contact_study();
template void
Driver<3>::two_body_contact_study();
