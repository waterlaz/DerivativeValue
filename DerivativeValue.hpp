/* Copyright (c) 2021 Evgeniy Vodolazskiy (waterlaz)  */

#pragma once
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <concepts>

template<typename V>
class VectorFactory{
public:
    static V zero(){
       if(V::RowsAtCompileTime>0){
           return V::Zero();
       }
       return V::Zero(0);
    }
    static V unary(int i, int n = V::RowsAtCompileTime){
        V res = V::Zero(n);
        res[i] = 1;
        return res;
    }
};

//template<>
template<typename T>
class VectorFactory<Eigen::SparseVector<T>>{
public:
    typedef Eigen::SparseVector<T> V;
    static V zero(){
        return V(0);
    }
    static V unary(int i, int n){
        V res(n);
        res.coeffRef(i) = 1;
        return res;
    }
};

template <typename V>
class DValue {
public:
    typedef typename V::Scalar R;
    R value;
    V gradient;
    bool isZeroGradient() const {
        return gradient.rows() == 0;
    }
    int nVars() const{
        return gradient.rows();
    }
    DValue(R _value, V _gradient) :
        value{_value},
        gradient{_gradient}
    {
    }
    DValue(){ }
    DValue(R _value) :
        value{_value},
        gradient{VectorFactory<V>::zero()}
    {
    }
    template <typename S>
    friend std::ostream& operator<<(std::ostream& os,
                                    const DValue<S>& dv);
    /*
    operator R() const {
        return value;
    }
    */
};

template <typename V>
std::ostream& operator<<(std::ostream& os,
                         const DValue<V>& dv)
{
    os<<"("<<dv.value<<", "<<dv.gradient.transpose()<<")";
    return os;
}

template <typename V, int rows, int cols>
Eigen::Matrix<DValue<V>, rows, cols> toDValue(
    const Eigen::Matrix<typename V::Scalar, rows, cols>& M)
{
    return M.template cast<DValue<V>>();
}

template <typename V, int rows, int cols>
Eigen::Matrix<typename V::Scalar, rows, cols> fromDValue(
    const Eigen::Matrix<DValue<V>, rows, cols>& M)
{
    Eigen::Matrix<typename V::Scalar, rows, cols> A(M.rows(), M.cols());
    for(int i=0; i<M.rows(); i++){
        for(int j=0; j<M.cols(); j++){
            A(i, j) = M(i, j).value;
        }
    }
    return A;
}

namespace Eigen {

template <typename V>
struct NumTraits<DValue<V> > : NumTraits<typename V::Scalar> {
    typedef DValue<V>  Real;
    typedef DValue<V>  NonInteger;
    typedef DValue<V>  Nested;

    enum {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 1,
        ReadCost = 1,
        AddCost = 3,
        MulCost = 3
    };
};

// Allow operations between matrices of DValue<V> and V::Scalar
template <typename BinaryOp, typename V>
struct ScalarBinaryOpTraits<typename V::Scalar, DValue<V>, BinaryOp> {
    enum { Defined = 1 };
    typedef DValue<V> ReturnType;
};

template <typename BinaryOp, typename V>
struct ScalarBinaryOpTraits<DValue<V>, typename V::Scalar, BinaryOp> {
    enum { Defined = 1 };
    typedef DValue<V> ReturnType;
};


}// namespace Eigen

template <typename M, typename V>
M jacobianFromVector(const V& v) = delete;

template <typename T, int m>
Eigen::SparseMatrix<T> jacobianFromVector(
    const Eigen::Matrix<DValue<Eigen::SparseVector<T>>, m, 1>& v)
{
    int rows = v.rows();
    int cols = 0;
    for(int i=0; i<rows && cols==0; i++){
        cols = v[i].nVars();
    }
    assert(rows>0 && cols>0);
    Eigen::SparseMatrix<T> J(rows, cols);
    std::vector<Eigen::Triplet<T>> triplets;
    // Eigen should provide a better way to just fill the resulting matrix
    // accessing J.row(i) is 1000x slower then the following code:
    typedef typename Eigen::SparseVector<T>::InnerIterator iterator;
    for(int i=0; i<rows; i++){
        for (iterator it(v[i].gradient); it; ++it){
            int j = it.index();
            triplets.emplace_back(i, j, it.value());
        }
    }
    J.setFromTriplets(triplets.begin(), triplets.end());
    return J;
}

template <typename T, int m, int n>
Eigen::Matrix<T, m, n> jacobianFromVector(
    const Eigen::Matrix<DValue<Eigen::Matrix<T, n, 1>>, m, 1>& v)
{
    int rows = v.rows();
    int cols = v[0].nVars();
    Eigen::Matrix<T, m, n> J(rows, cols);
    for(int i=0; i<rows; i++){
        J.row(i) = v[i].gradient.transpose();
    }
    return J;
}


template<typename Vector>
DValue<Vector> DVariable(int i,
                         typename Vector::Scalar x,
                         int nVar = Vector::RowsAtCompileTime)
{
    Vector gradient = VectorFactory<Vector>::unary(i, nVar);
    return DValue<Vector>(x, gradient);
}

// Arithmetic with scalars

template<typename V>
DValue<V> operator+ ( const typename V::Scalar& a,
                      const DValue<V>& b )
{
    return DValue<V>(a + b.value,
                        b.gradient);
}

template<typename V>
DValue<V> operator+ ( const DValue<V>& b,
                      const typename V::Scalar& a)
{
    return DValue<V>(a + b.value,
                        b.gradient);
}

template<typename V>
DValue<V> operator- ( const typename V::Scalar a,
                      const DValue<V>& b )
{
    return DValue<V>(a - b.value,
                        -b.gradient);
}

template<typename V>
DValue<V> operator- ( const DValue<V>& b,
                      const typename V::Scalar& a)
{
    return DValue<V>(b.value - a,
                        b.gradient);
}

template<typename V>
DValue<V> operator* ( const typename V::Scalar& a,
                      const DValue<V>& b )
{
    return DValue<V>(a * b.value,
                        a*b.gradient);
}

template<typename V>
DValue<V> operator* ( const DValue<V>& b,
                      const typename V::Scalar& a)
{
    return DValue<V>(a*b.value,
                        a*b.gradient);
}

template<typename V>
DValue<V> operator/ ( const typename V::Scalar& a,
                      const DValue<V>& b )
{
    return DValue<V>(a / b.value,
                        -a / b.value / b.value * b.gradient);
}

template<typename V>
DValue<V> operator/ ( const DValue<V>& b,
                      const typename V::Scalar& a)
{
    return DValue<V>(b.value / a,
                     b.gradient / a);
}

template<typename V>
DValue<V>& operator+= (DValue<V>& a, const typename V::Scalar& b)
{
    a = a+b;
    return a;
}

template<typename V>
DValue<V>& operator-= (DValue<V>& a, const typename V::Scalar& b)
{
    a = a-b;
    return a;
}

template<typename V>
DValue<V>& operator*= (DValue<V>& a, const typename V::Scalar& b)
{
    a = a*b;
    return a;
}

template<typename V>
DValue<V>& operator/= (DValue<V>& a, const typename V::Scalar& b)
{
    a = a/b;
    return a;
}

// Arithmetic between DValue

template<typename V>
DValue<V> operator+ ( const DValue<V>& a,
                      const DValue<V>& b )
{
    if(a.isZeroGradient()){
        return a.value + b;
    }
    if(b.isZeroGradient()){
        return a + b.value;
    }
    return DValue<V>(a.value + b.value,
                     a.gradient + b.gradient);
}

template<typename V>
DValue<V> operator- ( const DValue<V>& a,
                      const DValue<V>& b )
{
    if(a.isZeroGradient()){
        return a.value - b;
    }
    if(b.isZeroGradient()){
        return a - b.value;
    }
    return DValue<V>(
        a.value - b.value,
        a.gradient - b.gradient);
}

template<typename V>
DValue<V> operator- ( const DValue<V>& a)
{
    return DValue<V>(
        -a.value,
        -a.gradient);
}


template<typename V>
DValue<V> operator* ( const DValue<V>& a,
                      const DValue<V>& b )
{
    if(a.isZeroGradient()){
        return a.value * b;
    }
    if(b.isZeroGradient()){
        return a * b.value;
    }
    return DValue<V>(
        a.value * b.value,
        a.value * b.gradient
      + b.value * a.gradient);
}

template<typename V>
DValue<V> operator/ ( const DValue<V>& a,
                      const DValue<V>& b )
{
    if(a.isZeroGradient()){
        return a.value / b;
    }
    if(b.isZeroGradient()){
        return a / b.value;
    }
    return DValue<V>(
        a.value / b.value,
        (  b.value * a.gradient
         - a.value * b.gradient)
            / (b.value*b.value) );
}

template<typename V>
DValue<V>& operator+= (DValue<V>& a, const DValue<V>& b)
{
    a = a+b;
    return a;
}

template<typename V>
DValue<V>& operator-= (DValue<V>& a, const DValue<V>& b)
{
    a = a-b;
    return a;
}

/*
template<typename V>
DValue<V>& operator*= (DValue<V>& a, const DValue<V>& b)
{
    a = a*b;
    return a;
}
*/

template<typename V>
DValue<V>& operator/= (DValue<V>& a, const DValue<V>& b)
{
    a = a/b;
    return a;
}

// Trigonometry

template<typename V>
DValue<V> sin(const DValue<V>& x){
    using std::sin; using std::cos;
    return DValue<V>(sin(x.value),
                     cos(x.value) * x.gradient);
}

template<typename V>
DValue<V> cos(const DValue<V>& x){
    using std::sin; using std::cos;
    return DValue<V>(cos(x.value),
                     -sin(x.value) * x.gradient);
}

template<typename V>
DValue<V> atan(const DValue<V>& x){
    using std::atan;
    return DValue<V>(atan(x.value),
                     1.0/(1+x.value*x.value) * x.gradient);
}

template<typename V>
DValue<V> sqrt(const DValue<V>& x){
    using std::sqrt;
    return DValue<V>(sqrt(x.value),
                     1.0/2.0/sqrt(x.value) * x.gradient);
}


template<typename V>
DValue<V> log(const DValue<V>& x){
    using std::log;
    return DValue<V>(log(x.value),
                     x.gradient / x.value);
}
