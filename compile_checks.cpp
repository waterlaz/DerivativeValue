// Code that must compile. Built with -fsyntax-only by `make test`.

#include "DerivativeValue.hpp"

typedef Eigen::VectorXd VXd;

// Issue 6: constants with a dynamic dense gradient. VectorFactory::zero()
// uses a runtime `if`, so V::Zero() is instantiated for dynamic V and
// triggers Eigen's YOU_CALLED_A_FIXED_SIZE_METHOD static assertion.
void dynamic_dense_constant(){
    DValue<VXd> c(2.0);
    Eigen::Matrix<DValue<VXd>, 2, 2> A;
    A.setZero();
}
