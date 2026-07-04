// shock_engine.cu — GPU finite-volume engine.
//
// Entry point and flat C API wrappers, templated over physical equation policies.
// The actual 1-D and 2-D solver pipelines are split into separate `.cuh` headers
// to keep this file concise and focused.
#include "shock_api.h"
#include "shock_common.h"
#include "shock_euler1d.h"
#include "shock_euler2d.h"
#include "shock_scalar1d.h"
#include "shock_recon.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace { // file-local

using namespace shock;

// 9-point Gauss-Legendre rule on [-1,1] (weights sum to 2); used on the host
// for the high-order cell averages of smooth initial / exact states.
constexpr int NQ = 9;
static const double GQ_W[NQ] = {
    0.33023935500125976, 0.18064816069485740, 0.18064816069485740,
    0.08127438836157441, 0.08127438836157441, 0.31234707704000284,
    0.31234707704000284, 0.26061069640293546, 0.26061069640293546};
static const double GQ_X[NQ] = {
    0.0,
   -0.8360311073266358,  0.8360311073266358,
   -0.9681602395076261,  0.9681602395076261,
   -0.3242534234038089,  0.3242534234038089,
   -0.6133714327005904,  0.6133714327005904};

static const int BLK = 256;
static int grid1(int n) { return (n + BLK - 1) / BLK; }

// atomicMax for non-negative doubles (bit-pattern trick).
__device__ inline void atomicMaxDouble(double* addr, double val) {
    unsigned long long* a = (unsigned long long*)addr;
    unsigned long long old = *a, assumed;
    do {
        assumed = old;
        double v = fmax(__longlong_as_double(assumed), val);
        old = atomicCAS(a, assumed, __double_as_longlong(v));
    } while (assumed != old);
}

// Thread-local error message (set on failure, read by shock_last_error).
std::string& err_msg() { static std::string e; return e; }
#define CHECK(CUDA_CALL) do { cudaError_t e_ = (CUDA_CALL); \
    if (e_ != cudaSuccess) { err_msg() = std::string("CUDA: ") + cudaGetErrorString(e_); } } while (0)

#include "shock_engine1d.cuh"
#include "shock_engine2d.cuh"

} // namespace

// Opaque wrapper holding a runtime-selected, type-erased SolverTpl<Eq>.
struct ShockSolver {
    int eq;        // ShockEquation
    int dim;       // 1 or 2
    int ncomp;     // Eq::N
    int nx, ny;
    void* impl;    // SolverTpl<Euler1D|Advect1D|Burgers1D>* or SolverTpl2D<Euler2D>*
};

namespace {

template<class Eq>
static ShockSolver* make_solver(const ShockConfig* cfg, typename Eq::Params ep) {
    SolverTpl<Eq>* t = new SolverTpl<Eq>();
    t->cfg = *cfg;
    t->ep = ep;
    if (t->setup()) { delete t; return nullptr; }
    ShockSolver* S = new ShockSolver;
    S->eq = cfg->equation; S->dim = 1; S->ncomp = Eq::N; S->nx = cfg->nx; S->ny = 0; S->impl = t;
    err_msg().clear();
    return S;
}

template<class Eq>
static ShockSolver* make_solver2d(const ShockConfig* cfg, typename Eq::Params ep) {
    SolverTpl2D<Eq>* t = new SolverTpl2D<Eq>();
    t->cfg = *cfg;
    t->ep = ep;
    if (t->setup()) { delete t; return nullptr; }
    ShockSolver* S = new ShockSolver;
    S->eq = cfg->equation; S->dim = 2; S->ncomp = Eq::N;
    S->nx = cfg->nx; S->ny = cfg->ny; S->impl = t;
    err_msg().clear();
    return S;
}

// Dispatch a generic lambda over the equation tag (non-void return).
template<class F>
static auto dispatch(int eq, void* impl, F f) -> decltype(f((SolverTpl<Euler1D>*)impl)) {
    switch (eq) {
        case SHOCK_EQ_EULER1D:     return f((SolverTpl<Euler1D>*)impl);
        case SHOCK_EQ_ADVECTION1D: return f((SolverTpl<Advect1D>*)impl);
        case SHOCK_EQ_BURGERS1D:   return f((SolverTpl<Burgers1D>*)impl);
    }
    return decltype(f((SolverTpl<Euler1D>*)impl)){};
}

// Same, for the 2-D engine (currently only Euler2D).
template<class F>
static auto dispatch2d(int eq, void* impl, F f) -> decltype(f((SolverTpl2D<Euler2D>*)impl)) {
    if (eq == SHOCK_EQ_EULER2D) return f((SolverTpl2D<Euler2D>*)impl);
    return decltype(f((SolverTpl2D<Euler2D>*)impl)){};
}

} // namespace

extern "C" {

ShockSolver* shock_create(const ShockConfig* cfg) {
    if (!cfg) { err_msg() = "null config"; return nullptr; }
    if (cfg->dim == 2) {
        // 2-D: only Euler2D is implemented.
        if (cfg->equation != SHOCK_EQ_EULER2D) {
            err_msg() = "dim==2 currently supports only --equation euler2d";
            return nullptr;
        }
        double g = cfg->gamma > 0 ? cfg->gamma : 1.4;
        return make_solver2d<Euler2D>(cfg, Euler2D::Params{g, g - 1.0});
    }
    if (cfg->dim != 1) { err_msg() = "dim must be 1 or 2"; return nullptr; }
    switch (cfg->equation) {
        case SHOCK_EQ_EULER1D: {
            double g = cfg->gamma > 0 ? cfg->gamma : 1.4;
            return make_solver<Euler1D>(cfg, Euler1D::Params{g, g - 1.0});
        }
        case SHOCK_EQ_ADVECTION1D:
            return make_solver<Advect1D>(cfg, Advect1D::Params{cfg->velocity != 0.0 ? cfg->velocity : 1.0});
        case SHOCK_EQ_BURGERS1D:
            return make_solver<Burgers1D>(cfg, Burgers1D::Params{});
        default:
            err_msg() = "unknown equation"; return nullptr;
    }
}

void shock_destroy(ShockSolver* S) {
    if (!S) return;
    if (S->dim == 2) {
        if (S->eq == SHOCK_EQ_EULER2D) delete (SolverTpl2D<Euler2D>*)S->impl;
        delete S; return;
    }
    switch (S->eq) {
        case SHOCK_EQ_EULER1D:     delete (SolverTpl<Euler1D>*)S->impl;     break;
        case SHOCK_EQ_ADVECTION1D: delete (SolverTpl<Advect1D>*)S->impl;    break;
        case SHOCK_EQ_BURGERS1D:   delete (SolverTpl<Burgers1D>*)S->impl;   break;
    }
    delete S;
}

int shock_initialize(ShockSolver* S) {
    if (!S) return 1;
    if (S->dim == 2) return dispatch2d(S->eq, S->impl, [](auto* t){ return t->init(); });
    return dispatch(S->eq, S->impl, [](auto* t){ return t->init(); });
}
double shock_dt(ShockSolver* S) {
    if (!S) return 0.0;
    if (S->dim == 2) return dispatch2d(S->eq, S->impl, [](auto* t){ return t->get_dt(); });
    return dispatch(S->eq, S->impl, [](auto* t){ return t->get_dt(); });
}
int shock_step(ShockSolver* S) {
    if (!S) return 1;
    if (S->dim == 2) return dispatch2d(S->eq, S->impl, [](auto* t){ return t->do_step(); });
    return dispatch(S->eq, S->impl, [](auto* t){ return t->do_step(); });
}
double shock_time(const ShockSolver* S) {
    if (!S) return 0.0;
    if (S->dim == 2) return dispatch2d(S->eq, S->impl, [](const auto* t){ return t->t; });
    return dispatch(S->eq, S->impl, [](const auto* t){ return t->t; });
}

int shock_nx(const ShockSolver* s) { return s ? s->nx : 0; }
int shock_ny(const ShockSolver* s) { return s ? s->ny : 0; }
int shock_ncomp(const ShockSolver* s) { return s ? s->ncomp : 0; }

void shock_state_1d(const ShockSolver* S, double* x, double* rho, double* u, double* p) {
    if (!S) return;
    switch (S->eq) {
        case SHOCK_EQ_EULER1D:     ((SolverTpl<Euler1D>*)S->impl)->state_1d(x, rho, u, p);     break;
        case SHOCK_EQ_ADVECTION1D: ((SolverTpl<Advect1D>*)S->impl)->state_1d(x, rho, u, p);    break;
        case SHOCK_EQ_BURGERS1D:   ((SolverTpl<Burgers1D>*)S->impl)->state_1d(x, rho, u, p);   break;
    }
}
void shock_state_scalar(const ShockSolver* S, double* x, double* u) {
    if (!S) return;
    switch (S->eq) {
        case SHOCK_EQ_EULER1D:     ((SolverTpl<Euler1D>*)S->impl)->state_scalar(x, u);     break;
        case SHOCK_EQ_ADVECTION1D: ((SolverTpl<Advect1D>*)S->impl)->state_scalar(x, u);    break;
        case SHOCK_EQ_BURGERS1D:   ((SolverTpl<Burgers1D>*)S->impl)->state_scalar(x, u);   break;
    }
}
void shock_state_2d(const ShockSolver* S, double* x, double* y,
                    double* rho, double* ux, double* uy, double* p) {
    if (!S || S->dim != 2) return;
    if (S->eq == SHOCK_EQ_EULER2D)
        ((SolverTpl2D<Euler2D>*)S->impl)->state_2d(x, y, rho, ux, uy, p);
}

double shock_error(const ShockSolver* S) {
    if (!S) return -1.0;
    if (S->dim == 2) return dispatch2d(S->eq, S->impl, [](const auto* t){ return t->error(); });
    return dispatch(S->eq, S->impl, [](const auto* t){ return t->error(); });
}

const char* shock_last_error(void) { return err_msg().c_str(); }

} // extern "C"
