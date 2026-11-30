
#include <deal.II/base/point.h>
#include <deal.II/base/smartpointer.h>
#include <deal.II/base/utilities.h>
//#include <boost/math/special_functions/bessel.hpp> 		// for modified Bessel functions of second kind (not needed?)

// And here are a few C++ standard header
// files that we will need:
#include <cmath>						// for std::exp and modified Bessel functions of second kind
#include <fstream>
#include <iostream>
#include <set>
#include <string>


namespace ScreenedKernel
{
  template <int dim>
  double
  single_layer(const Point<dim> &R, const double kappa)
  {
    switch (dim)
    {
      case 2:
        // G(x, y) = (1 / 2π) * K0(κ * |R|)
        return ( std::cyl_bessel_k(0, kappa * R.norm()) / (2 * numbers::PI));

      case 3:
      {
        // G(x, y) = (1 / 4π) * exp(-κ * |R|) / |R|
        const double r = R.norm();
        return ( std::exp(-kappa * r) / (r * 4 * numbers::PI));
      }

      default:
        Assert(false, ExcInternalError());
        return 0.;
    }
  }

  template <int dim>
  Point<dim>
  double_layer(const Point<dim> &R, const double kappa)
  {
    double r = R.norm();
    const double kr = kappa*r;
    
    switch (dim)
    {
      case 2:
      {
        // ∇G = -κ * K1(κ * |R|) * R / (2π * |R|)
        double K1_kr = std::cyl_bessel_k(1, kr);
        return (- kappa * K1_kr  * R / (2 * numbers::PI * r));
      }
      case 3:
        // ∇G = (κ * |R| + 1) * exp(-κ * |R|) * R / (-4π |R|^3)
        return ((kr + 1.) * std::exp(-kr) * R / (-4 * numbers::PI * r * r * r));

      default:
        Assert(false, ExcInternalError());
        return Point<dim>();
    }
  }

  template <int dim> // mio//
  Tensor<2, dim>
  hypersingular(const Point<dim> &R, const double kappa)
  {
    double r = R.norm();
    const double kr = kappa*r;
    
    Tensor<2, dim> Hyper;
    
    switch (dim)
    {
      case 2:
      {
        double K0_kr = std::cyl_bessel_k(0, kr);
        double K1_kr = std::cyl_bessel_k(1, kr);
    
        Hyper[0][0] = kr * kr * K0_kr + kr * K1_kr + kappa * R[0] * R[0] * K1_kr;
        Hyper[1][1] = kr * kr * K0_kr + kr * K1_kr + kappa * R[1] * R[1] * K1_kr;
        Hyper[0][1] = kappa * K1_kr * R[0] * R[1];
        Hyper[1][0] = kappa * K1_kr * R[0] * R[1];
        Hyper       = Hyper / (2 * numbers::PI * r * r * r);
        return Hyper;
      }
      case 3:
      {
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = 0; j < dim; ++j)
            if (i == j)
              Hyper[j][j] = (kr * kr + 3 * kr + 3) * R[j] * R[j] - (kr + 1.) * r * r;
            else
              Hyper[i][j] = (kr * kr + 3 * kr + 3) * R[i] * R[j];
        return (Hyper * std::exp(-kr) / (4 * numbers::PI * r * r * r * r * r));
      }

      default:
      {
        Assert(false, ExcInternalError());
        return Point<dim>();
      }
    }
  }

  template <int dim>
  void
  kernels(const Tensor<1, dim> &R, Tensor<1, dim> &D, double &d, const double kappa)
  {
    double r = R.norm();
    const double kr = kappa*r;

    switch (dim)
    {
      case 2:
      {
        double K0_kr = std::cyl_bessel_k(0, kr);
        double K1_kr = std::cyl_bessel_k(1, kr);
        d = K0_kr / (2 * numbers::PI);
        D = kappa * K1_kr * R / (-2 * numbers::PI * r);
        break;
      }
      case 3:
      {
        d = std::exp(-kr) / (4 * numbers::PI * r);
        D = std::exp(-kr) * (kr + 1.) * R / (-4 * numbers::PI * r * r * r);
        break;
      }  
      default:
        Assert(false, ExcInternalError());
    }
  }

  template <int dim> // mio//
  void
  kernels(const Tensor<1, dim> &R,
          Tensor<2, dim>       &H,
          Tensor<1, dim>       &D,
          double               &d,
          const double 	       kappa)
  {
    double r = R.norm();
    const double kr = kappa*r;

    switch (dim)
    {
      case 2:
      {
        double K0_kr = std::cyl_bessel_k(0, kr);
        double K1_kr = std::cyl_bessel_k(1, kr);
        d       = K0_kr / (2 * numbers::PI);
        D       = kappa * K1_kr * R / (-2 * numbers::PI * r);
        H       = 0;
        H[0][0] = kr * kr * K0_kr + kr * K1_kr + kappa * R[0] * R[0] * K1_kr;
        H[1][1] = kr * kr * K0_kr + kr * K1_kr + kappa * R[1] * R[1] * K1_kr;
        H[0][1] = kappa * K1_kr * R[0] * R[1];
        H[1][0] = kappa * K1_kr * R[0] * R[1];
        H       = H / (2 * numbers::PI * r * r * r);
        break;
      }
      case 3:
      {
        d = std::exp(-kr) / (4 * numbers::PI * r);
        D = std::exp(-kr) * (kr + 1.) * R / (-4 * numbers::PI * r * r * r);
        H = 0;
        /*	for(unsigned int i=0;i<dim;++i)
              for(unsigned int j=0;j<dim;++j)
                if(i==j)
            {
            H[j][j]=-2*(R[j]*R[j]);
            for(unsigned int k=0;k<dim;++k)
                          if(k!=i)
              H[j][j]+=(R[k]*R[k]);
            }
                else H[i][j]=-3*R[i]*R[j];
          H=H/( 4*numbers::PI * r2 *r2*r );
        */
        for (unsigned int i = 0; i < dim; ++i)
          for (unsigned int j = 0; j < dim; ++j)
            H[i][j] = (kr * kr + 3 * kr + 3) * R[i] * R[j];
        for (unsigned int i = 0; i < dim; ++i)
          H[i][i] -= (kr + 1.) * r * r;
        H = H * std::exp(-kr) / (4 * numbers::PI * r * r * r * r * r);
        break;
      }  
      default:
        Assert(false, ExcInternalError());
    }
  }

} // namespace ScreenedKernel
