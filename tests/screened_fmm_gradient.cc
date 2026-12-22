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

// LaplaceFMM::evaluate_with_gradient() for the screened kernel with charges,
// dipoles and both, against the direct sum of the potentials and of their
// gradients, at kappa = 3, 30 and 300 (where the large boxes have no
// expansions) and two truncation orders, on points of two nearby spheres
// with targets off them: the gradients of the local expansions (by a complex
// step) and of the near interactions (from the derivatives of the kernel).
// The potentials must also agree with evaluate().

#include "laplace_fmm.h"

#include <random>

#include "tests.h"

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  initlog();

  // Sources on two unit spheres 0.05 apart, with outer normals, and
  // targets without sources at 1e-3 to 0.3 off the first sphere.
  std::mt19937                     rng(5);
  std::normal_distribution<double> g(0., 1.);
  std::uniform_real_distribution<double> u(-1., 1.), h(-3., -0.5);
  std::vector<Point<3>>                  points;
  std::vector<double>                    q;
  std::vector<Tensor<1, 3>>              d;
  for (unsigned int i = 0; i < 4000; ++i)
    {
      Tensor<1, 3> v({g(rng), g(rng), g(rng)});
      v /= v.norm();
      points.push_back(Point<3>(v) + Point<3>(0, 0, i % 2 ? 1.025 : -1.025));
      q.push_back(u(rng));
      d.push_back(u(rng) * v);
    }
  const unsigned int m = points.size();
  for (unsigned int i = 0; i < 200; ++i)
    {
      Tensor<1, 3> v({g(rng), g(rng), g(rng)});
      v /= v.norm();
      points.push_back(Point<3>((1 + std::pow(10., h(rng))) * v) +
                       Point<3>(0, 0, -1.025));
      q.push_back(0.);
      d.push_back(Tensor<1, 3>());
    }
  const unsigned int n = points.size();
  std::vector<bool>  targets(n, false);
  for (unsigned int i = m; i < n; ++i)
    targets[i] = true;

  for (const double kappa : {3., 30., 300.})
    for (const unsigned int order : {6u, 12u})
      {
        LaplaceFMM                 fmm(MPI_COMM_WORLD);
        LaplaceFMM::AdditionalData data;
        data.order = order;
        data.kappa = kappa;
        fmm.reinit(points, data, targets);
        for (const unsigned int sources : {1u, 2u, 3u})
          {
            const std::vector<double> qs =
              sources & 1 ? q : std::vector<double>();
            const std::vector<Tensor<1, 3>> ds =
              sources & 2 ? d : std::vector<Tensor<1, 3>>();
            std::vector<double>       potential, plain;
            std::vector<Tensor<1, 3>> gradient;
            fmm.evaluate_with_gradient(qs, ds, potential, gradient);
            fmm.evaluate(qs, ds, plain);

            // The direct sums at the targets.
            double error_u = 0, error_g = 0, scale_u = 0, scale_g = 0,
                   error_plain = 0;
            for (unsigned int i = m; i < n; ++i)
              {
                double       sum = 0;
                Tensor<1, 3> grad;
                for (unsigned int j = 0; j < m; ++j)
                  {
                    const Tensor<1, 3> r     = points[i] - points[j];
                    const double       l     = r.norm();
                    const double       kr    = kappa * l;
                    const double       decay = std::exp(-kr);
                    const double       h3    = (1 + kr) * decay / (l * l * l);
                    if (!qs.empty())
                      {
                        sum += qs[j] * decay / l;
                        grad -= qs[j] * h3 * r;
                      }
                    if (!ds.empty())
                      {
                        const double dot = ds[j] * r;
                        sum += dot * h3;
                        grad += h3 * ds[j] - dot * (kr * kr + 3 * kr + 3) *
                                               decay / (l * l * l * l * l) * r;
                      }
                  }
                error_u = std::max(error_u, std::abs(potential[i] - sum));
                error_g = std::max(error_g, (gradient[i] - grad).norm());
                scale_u = std::max(scale_u, std::abs(sum));
                scale_g = std::max(scale_g, grad.norm());
                error_plain =
                  std::max(error_plain, std::abs(potential[i] - plain[i]));
              }
            const auto rounded = [](const double x) {
              return x < 1e-13 ? 0. : std::pow(10., std::ceil(std::log10(x)));
            };
            deallog << "kappa " << kappa << ", order " << order << ", "
                    << (sources == 1 ? "charges" :
                        sources == 2 ? "dipoles" :
                                       "both")
                    << ": relative error of the potential below "
                    << rounded(error_u / scale_u)
                    << ", of the gradient below "
                    << rounded(error_g / scale_g)
                    << ", potential as evaluate() to "
                    << rounded(error_plain / scale_u) << std::endl;
          }
      }
}
