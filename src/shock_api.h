// shock_api.h — flat C ABI over the GPU engine. Stable surface for the CLI
// and for the Python (ctypes/tkinter) front-end. Add fields here for new
// physics/scheme/flux options; existing call sites keep working.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Reconstruction scheme (Lagrange family). Mirrors shock_recon.h.
typedef enum {
    SHOCK_SCHEME_TENO5  = 0,  // TENO-5
    SHOCK_SCHEME_TENO5I = 1,  // TENO-5-i (improved tau)
} ShockScheme;

// Numerical flux.
typedef enum {
    SHOCK_FLUX_RUSANOV = 0,
    SHOCK_FLUX_HLLC    = 1,   // reserved for future wiring
} ShockFlux;

// Problem / initial condition. Add a case + an ic_* kernel to extend.
typedef enum {
    SHOCK_PROB_ENTROPY_WAVE   = 0,   // 1-D & 2-D smooth wave (has exact solution)
    SHOCK_PROB_SOD            = 1,   // 1-D Sod shock tube
    SHOCK_PROB_SHU_Osher      = 2,   // 1-D Shu-Osher
    SHOCK_PROB_BLAST          = 3,   // 1-D interacting blast
    SHOCK_PROB_SINE           = 4,   // scalar smooth periodic sine wave (exact)
    SHOCK_PROB_RIEMANN2D      = 5,   // 2-D 4-quadrant Riemann (config 5)
    SHOCK_PROB_VORTEX2D       = 6,   // 2-D isentropic vortex (steady)
    SHOCK_PROB_ENTROPY_WAVE_X = 7,   // 2-D x-only wave (v=0, y-uniform): "extended 1-D" test
} ShockProblem;

// Equation / physics set. Selects the policy the engine is built around.
// Add a case + a policy header (shock_<eq>1d.h) + an instantiation to extend.
typedef enum {
    SHOCK_EQ_EULER1D    = 0,   // compressible Euler (system, 3 components)
    SHOCK_EQ_ADVECTION1D = 1,  // scalar linear advection (velocity field below)
    SHOCK_EQ_BURGERS1D  = 2,   // scalar inviscid Burgers
    SHOCK_EQ_EULER2D    = 3,   // 2-D compressible Euler (system, 4 components)
} ShockEquation;

// Boundary condition. Add a case + a bc kernel to extend.
typedef enum {
    SHOCK_BC_ZEROGRAD = 0,   // constant extrapolation (outflow)
    SHOCK_BC_PERIODIC = 1,   // wrap-around (use for the entropy wave)
} ShockBC;

typedef struct {
    int    dim;        // 1 or 2
    int    problem;    // ShockProblem
    int    scheme;     // ShockScheme
    int    flux;       // ShockFlux
    int    bc;         // ShockBC
    int    nx, ny;     // interior cells (ghost layers added internally)
    double xl, xr;     // x domain
    double yb, yt;     // y domain (2-D only)
    double cfl;
    double tmax;
    double gamma;      // ratio of specific heats (Euler)
    int    equation;   // ShockEquation (Euler / advection / Burgers)
    double velocity;   // advection velocity `a` (scalar advection only)
} ShockConfig;

typedef struct ShockSolver ShockSolver;  // opaque

// Lifecycle.
ShockSolver* shock_create(const ShockConfig* cfg);
void         shock_destroy(ShockSolver* s);

// Set initial condition + boundary; resets t=0.
int  shock_initialize(ShockSolver* s);

// CFL-limited time step for the current state.
double shock_dt(ShockSolver* s);

// Advance one SSP-RK3 stage-triple using shock_dt(). Returns 1 once t>=tmax.
int    shock_step(ShockSolver* s);
double shock_time(const ShockSolver* s);

// Copy solution (primitive vars) out to host buffers (1-D): length = nx each.
void shock_state_1d(const ShockSolver* s, double* x, double* rho, double* u, double* p);
// Scalar equation output (1-D): length = nx each. rho/u both hold the scalar.
void shock_state_scalar(const ShockSolver* s, double* x, double* u);
// 2-D: length = nx*ny, row-major (x varies fastest). rho/ux/uy/p.
void shock_state_2d(const ShockSolver* s, double* x, double* y,
                    double* rho, double* ux, double* uy, double* p);

int shock_nx(const ShockSolver* s);
int shock_ny(const ShockSolver* s);
int shock_ncomp(const ShockSolver* s);   // components per cell (3 Euler, 1 scalar)

// L1 error vs the exact entropy-wave solution (meaningful for ENTROPY_WAVE).
double shock_error(const ShockSolver* s);

// Last error string (empty if no error since this call). Thread-hostile.
const char* shock_last_error(void);

#ifdef __cplusplus
}
#endif
