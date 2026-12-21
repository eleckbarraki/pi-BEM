// KelvinCollocation with the multipole method, and TwoBodyContact without
// the compliance matrices, against the dense ones, on several processes:
// - the operators G t and H u and a solution on a graded sphere, partly
//   held, whose errors fall with the order of the expansions;
// - the contact of a sphere on a block: the iterations with the dense
//   matrices reach the pressures of the direct solution, those with the
//   multipole method up to the truncation. The gap is that of the screened
//   field, with its flux from the dense matrix in the first two and by the
//   multipole method in the last.
//
// By hand, without the dense matrices: <levels of the sphere> <of the
// block>, for meshes they cannot hold; the error of the pressures against
// Hertz's halves with each level.

#include "two_body_contact_common.h"

namespace
{
  using Values = std::vector<Tensor<1, 3>>;

  double
  relative_difference(const Values &a, const Values &b)
  {
    double difference = 0, norm = 0;
    for (unsigned int i = 0; i < a.size(); ++i)
      {
        difference += (a[i] - b[i]).norm_square();
        norm += b[i].norm_square();
      }
    return std::sqrt(difference / norm);
  }

  void
  operators()
  {
    const Tensor<1, 3> up({0., 0., 1.});
    const Material     material{1., 1., 0.3};
    const auto         dense = make_sphere(material, Point<3>(), up, 3, 0.2);
    const unsigned int N     = dense->kelvin->n_cells();
    Values             u(N), t(N), zero(N), load(N);
    for (unsigned int i = 0; i < N; ++i)
      {
        const Point<3> &x = dense->kelvin->centre(i);
        u[i]    = Tensor<1, 3>({std::sin(3 * x[1]), x[0] * x[2], std::cos(x[0])});
        t[i]    = Tensor<1, 3>({x[2], std::sin(2 * x[0]), 1. + x[1]});
        load[i] = (x.norm() < 0.2 ? 1. : 0.) * up;
      }
    const auto Gt = dense->kelvin->residual(zero, t),
               Hu = dense->kelvin->residual(u, zero),
               s  = dense->kelvin->solve(load);
    deallog << "Sphere, " << N << " cells" << std::endl;
    for (const auto &[order, bound] :
         std::vector<std::pair<unsigned int, double>>{{6, 1e-2},
                                                      {10, 5e-4},
                                                      {14, 2e-5}})
      {
        KelvinCollocation::MultipoleData data;
        data.order = order;
        const auto fast =
          make_sphere(material, Point<3>(), up, 3, 0.2, 0.1, &data);
        const auto &k = *fast->kelvin;
        const double e_G = relative_difference(k.residual(zero, t), Gt),
                     e_H = relative_difference(k.residual(u, zero), Hu),
                     e_s = relative_difference(k.solve(load), s);
        deallog << "  order " << order << ": errors below " << bound
                << " of G t " << (e_G < bound) << ", of H u " << (e_H < bound)
                << ", of the solution " << (e_s < bound)
                << "; fewer than 30 iterations " << (k.last_iterations() < 30)
                << std::endl;
      }
  }

  void
  contact(const unsigned int levels_A,
          const unsigned int levels_B,
          const bool         by_hand)
  {
    const double                     gap = 0.002, indentation = 0.004;
    const Tensor<1, 3>               up({0., 0., 1.});
    KelvinCollocation::MultipoleData data;
    std::vector<double>              reference;
    for (const std::string way : {"direct", "iterative", "multipole"})
      {
        if (by_hand && way != "multipole")
          continue;
        const auto *multipole = way == "multipole" ? &data : nullptr;
        const auto  A         = make_sphere({1., 1., 0.3},
                                   Point<3>(gap * up),
                                   up,
                                   levels_A,
                                   0.2,
                                   0.1,
                                   multipole);
        const auto  B         = make_block(2.,
                                  0.2,
                                  unit_symmetric_tensor<3>(),
                                  levels_B,
                                  0.1,
                                  multipole);
        // The gap from the screened field, its flux and its values by the
        // multipole method as well.
        LaplaceFMM::AdditionalData fmm;
        fmm.order = 12;
        const Distance distance(*B, 10., true, multipole ? &fmm : nullptr);
        TwoBodyContact::AdditionalData contact_data;
        contact_data.iterative = way == "iterative";
        const TwoBodyContact contact(A->view(),
                                     B->view(),
                                     *distance.distance,
                                     gap + 1.2 * indentation,
                                     contact_data);
        const auto s = contact.solve(-(gap + indentation) * up);
        if (reference.empty())
          reference = s.pressure;
        double              difference = 0, norm = 0;
        std::vector<double> r;
        for (unsigned int i = 0; i < reference.size(); ++i)
          {
            const Point<3> &x = A->kelvin->centre(contact.candidates()[i]);
            r.push_back(std::hypot(x[0], x[1]));
            difference +=
              contact.areas()[i] * std::pow(s.pressure[i] - reference[i], 2);
            norm += contact.areas()[i] * std::pow(reference[i], 2);
          }
        const double error = std::sqrt(difference / norm);
        if (way == "direct" || by_hand)
          print("cells " + std::to_string(A->kelvin->n_cells()) + " and " +
                  std::to_string(B->kelvin->n_cells()),
                contact,
                s,
                Hertz(A->material, B->material),
                indentation,
                r);
        else
          deallog << "  " << way << ": pressures as the direct ones to "
                  << (multipole ? 5e-4 : 1e-6) << ' '
                  << (error < (multipole ? 5e-4 : 1e-6)) << ", steps "
                  << s.iterations << std::endl;
      }
  }
} // namespace


int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  deallog << std::setprecision(4);
  if (argc > 2)
    {
      contact(std::atoi(argv[1]), std::atoi(argv[2]), true);
      return 0;
    }
  operators();
  contact(4, 5, false);
}
