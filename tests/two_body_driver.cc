// The contact of two elastic bodies from a parameter file (Driver, Elastic
// model = two-body): a sphere on a block, against Hertz at the computed
// force, on grids/sphere_on_block. The block has to be refined by the driver
// as finely as the sphere, and the files have to be there. The same with the
// gap of the deformed bodies. Then the sphere in a box, a cavity in an
// elastic medium, against Hertz on its flat wall. Then the sphere on the
// block with the pressures that vary within the cells.

#include <fstream>
#include <sstream>

#include "driver.h"
#include "tests.h"

namespace
{
  void
  write_parameters(const std::string &file,
                   const std::string &grid,
                   const unsigned int linearisations = 0,
                   const bool         reconstruct    = false)
  {
#ifdef DEBUG
    // For the assertions; the contact is one or two cells wide.
    const unsigned int levels = 2;
#else
    const unsigned int levels = 4;
#endif
    std::ofstream(file)
      << "subsection ComputationalDomain<3>\n"
         "  set Input grid format = inp\n"
         "  set Input grid name = "
      << SOURCE_DIR << "/../grids/" << grid
      << "\n"
         "  set Number of cycles = 0\n"
         "  set Use iges surfaces and curves = false\n"
         "end\n"
         "subsection BEMProblem<3>\n"
         "  set Kernel type = screened\n"
         "  set Screened Kappa = 40\n"
         "end\n"
         "subsection BoundaryConditions<3>\n"
         "  set Output file name = two_body\n"
         "end\n"
         "subsection Driver<3>\n"
         "  subsection Obstacle distance\n"
         "    set Body material ids = 1\n"
         "    set Body refinement level = 0\n"
         "  end\n"
         "  subsection Rigid motion\n"
         "    set Moving material ids = 1\n"
         "    set Direction = 0, 0, -1\n"
         "  end\n"
         "  subsection Contact\n"
         "    set Elastic model = two-body\n"
         "    set Indentations = 0.002, 0.004\n"
         "    set Obstacle Young modulus = 3\n"
         "    set Obstacle cap height = 0.99\n"
         "    set Write fields = true\n"
         "    set Contact refinement levels = "
      << levels
      << "\n    set Linearisation tolerance = 1e-4\n"
         "    set Linearisation iterations = "
      << linearisations << "\n    set Reconstruct pressures = "
      << (reconstruct ? "true" : "false") << "\n  end\nend\n";
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 2);
  const bool root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;
  if (root)
    initlog();
  deallog << std::setprecision(3);

  // Run and print the table of the contacts.
  const auto run = [&](const std::string &grid,
                       const unsigned int steps,
                       const bool         reconstruct = false) {
    if (root)
      write_parameters("two_body.prm", grid, steps, reconstruct);
    MPI_Barrier(MPI_COMM_WORLD);
    {
      Driver<3> driver;
      ParameterAcceptor::initialize("two_body.prm");
      driver.run();
      ParameterAcceptor::clear();
    }
    if (!root)
      return;
    deallog << grid << ", at most " << steps
            << " linearisations about the deformed bodies"
            << (reconstruct ? ", pressures reconstructed" : "") << std::endl;
    std::ifstream table("two_body_two_body_contact.txt");
    std::string   line;
    while (std::getline(table, line))
      if (line[0] != '#')
        {
          std::istringstream  row(line);
          std::vector<double> x(16);
          for (double &value : x)
            row >> value;
          deallog << "indentation " << x[0] << ", contact " << x[2]
                  << ": travel " << x[1] << ", force "
                  << std::sqrt(x[3] * x[3] + x[4] * x[4] + x[5] * x[5])
                  << ", radius " << x[9] << " (Hertz ratio " << x[9] / x[10]
                  << "), peak " << x[11] << " (Hertz ratio "
                  << x[11] / x[12] << "), " << x[13] << " cells" << std::endl;
        }
  };
  run("sphere_on_block", 0);
#ifdef DEBUG
  run("sphere_on_block", 1);
#else
  run("sphere_on_block", 3);
#endif
  if (root)
    for (const std::string file : {"two_body_two_body_pressure.csv",
                                   "two_body_two_body_body_001.vtu",
                                   "two_body_two_body_obstacle_001.vtu"})
      deallog << file << (std::ifstream(file).good() ? " written" : " missing")
              << std::endl;
  run("sphere_box_flipped_gap002", 0);
#ifndef DEBUG
  // On the meshes for the assertions too few cells touch.
  run("sphere_on_block", 0, true);
  if (root)
    deallog << "two_body_two_body_samples_001.csv"
            << (std::ifstream("two_body_two_body_samples_001.csv").good() ?
                  " written" :
                  " missing")
            << std::endl;
#endif
}
