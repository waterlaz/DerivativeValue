#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <sys/wait.h>
#include <unistd.h>

#include "DerivativeValue.hpp"

// Each test runs in a forked child so that an Eigen assertion or a crash
// is reported as a failure of that test instead of killing the whole run.

static int g_failed = 0;

#define CHECK(cond) do { \
    if(!(cond)){ \
        std::fprintf(stderr, "    %s:%d: CHECK(%s) failed\n", \
                     __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while(0)

template<typename T>
bool near(T a, T b, T tol){
    using std::abs;
    return abs(a - b) <= tol * (1 + abs(b));
}

typedef Eigen::Vector2f V2f;
typedef Eigen::VectorXd VXd;
typedef Eigen::Matrix<long double, 1, 1> V1ld;

// Sanity checks of existing behaviour

void test_basic_gradient(){
    auto x = DVariable<V2f>(0, 1.0);
    auto y = DVariable<V2f>(1, 2.0);
    auto f = x*y + sin(x) / y;
    CHECK(near(f.value, 2.0f + std::sin(1.0f) / 2.0f, 1e-6f));
    CHECK(near(f.gradient[0], 2.0f + std::cos(1.0f) / 2.0f, 1e-6f));
    CHECK(near(f.gradient[1], 1.0f - std::sin(1.0f) / 4.0f, 1e-6f));
}

void test_dynamic_constant_mixing(){
    auto x = DVariable<VXd>(0, 3.0, 2);
    DValue<VXd> c(2.0, VXd());   // constant: empty gradient
    auto f = c*x - c;
    CHECK(f.value == 4.0);
    CHECK(f.nVars() == 2);
    CHECK(f.gradient[0] == 2.0 && f.gradient[1] == 0.0);
}

// Issue 1: the default constructor must initialize value and gradient.

void test_default_ctor_initializes(){
    typedef DValue<V2f> DV;
    alignas(DV) unsigned char buf[sizeof(DV)];
    std::memset(buf, 0x7F, sizeof buf);   // garbage: each float reads as ~3.4e38
    DV* d = new (buf) DV;
    CHECK(d->value == 0);
    CHECK((d->gradient.array() == 0).all());
    d->~DV();
}

// Issue 2: DVariable with a dynamic vector type and no nVar must not
// compile (today it calls VectorXd::Zero(-1) and aborts at runtime).

template<typename V>
concept CanOmitNVar = requires { DVariable<V>(0, typename V::Scalar(1)); };

void test_dvariable_dynamic_requires_nvar(){
    CHECK(CanOmitNVar<V2f>);
    CHECK(!CanOmitNVar<VXd>);
    auto x = DVariable<VXd>(1, 5.0, 3);
    CHECK(x.nVars() == 3);
    CHECK(x.gradient[1] == 1.0);
}

// Issue 3: dense jacobianFromVector must not take the number of columns
// from v[0] alone; constants (empty gradient) give zero rows.

void test_dense_jacobian_constant_first_row(){
    auto x = DVariable<VXd>(0, 1.0, 2);
    auto y = DVariable<VXd>(1, 2.0, 2);
    DValue<VXd> c(5.0, VXd());   // constant: empty gradient
    Eigen::Matrix<DValue<VXd>, 2, 1> v(c, x + 3.0*y);
    auto J = jacobianFromVector(v);
    CHECK(J.rows() == 2);
    CHECK(J.cols() == 2);
    if(J.rows() == 2 && J.cols() == 2){
        CHECK(J(0, 0) == 0.0 && J(0, 1) == 0.0);
        CHECK(J(1, 0) == 1.0 && J(1, 1) == 3.0);
    }
}

// Issue 4: math functions must use the overload for the scalar type
// (unqualified sin(x.value) resolves to ::sin(double) and loses precision).

void test_math_long_double_precision(){
    const long double a = 0.7L;
    const long double eps = 8 * std::numeric_limits<long double>::epsilon();
    auto x = DVariable<V1ld>(0, a);

    CHECK(near(sin(x).value,         std::sin(a),          eps));
    CHECK(near(sin(x).gradient[0],   std::cos(a),          eps));
    CHECK(near(cos(x).value,         std::cos(a),          eps));
    CHECK(near(cos(x).gradient[0],  -std::sin(a),          eps));
    CHECK(near(atan(x).value,        std::atan(a),         eps));
    CHECK(near(sqrt(x).value,        std::sqrt(a),         eps));
    CHECK(near(sqrt(x).gradient[0],  0.5L / std::sqrt(a),  eps));
    CHECK(near(log(x).value,         std::log(a),          eps));
}

struct Test {
    const char* name;
    void (*fn)();
};

int main(){
    const Test tests[] = {
        {"basic_gradient",                  test_basic_gradient},
        {"dynamic_constant_mixing",         test_dynamic_constant_mixing},
        {"default_ctor_initializes",        test_default_ctor_initializes},
        {"dvariable_dynamic_requires_nvar", test_dvariable_dynamic_requires_nvar},
        {"dense_jacobian_constant_first_row",
                                            test_dense_jacobian_constant_first_row},
        {"math_long_double_precision",      test_math_long_double_precision},
    };
    int nFailed = 0;
    for(const Test& t : tests){
        std::fflush(stdout);
        pid_t pid = fork();
        if(pid == 0){
            t.fn();
            std::fflush(stderr);
            _exit(g_failed ? 1 : 0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if(WIFEXITED(status) && WEXITSTATUS(status) == 0){
            std::printf("PASS  %s\n", t.name);
        } else {
            ++nFailed;
            if(WIFSIGNALED(status)){
                std::printf("FAIL  %s (crashed: %s)\n",
                            t.name, strsignal(WTERMSIG(status)));
            } else {
                std::printf("FAIL  %s\n", t.name);
            }
        }
    }
    std::printf("\n%d of %zu tests failed\n",
                nFailed, sizeof(tests) / sizeof(tests[0]));
    return nFailed ? 1 : 0;
}
