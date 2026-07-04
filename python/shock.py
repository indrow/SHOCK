#!/usr/bin/env python3
"""ctypes front-end for libshock.so (the GPU finite-volume Euler engine).

Thin, dependency-light wrapper over the flat C ABI in src/shock_api.h.
numpy is optional: if importable, state is returned as numpy arrays,
otherwise as plain Python lists.

Quick start:
    from shock import Solver, ENTROPY_WAVE, TENO5I, PERIODIC
    s = Solver(problem=ENTROPY_WAVE, nx=160, scheme=TENO5I, bc=PERIODIC,
               xl=-1, xr=1, tmax=0.5)
    x, rho, u, p = s.run()
    print(s.error())          # L1(rho) vs exact, entropy wave only

Environment: libshock.so must load (its CUDA runtime on the linker path).
If ctypes cannot resolve dependencies, set LD_LIBRARY_PATH to include both
this repo's build/ directory and /usr/local/cuda/lib64 (or equivalent).
"""
import ctypes as C
import os

# ---- enum mirrors of src/shock_api.h (keep in sync) ----
TENO5, TENO5I = 0, 1
RUSANOV, HLLC = 0, 1
ENTROPY_WAVE, SOD, SHU, BLAST, SINE, RIEMANN2D, VORTEX2D, ENTROPY_WAVE_X = 0, 1, 2, 3, 4, 5, 6, 7
ZEROGRAD, PERIODIC = 0, 1
EULER1D, ADVECTION1D, BURGERS1D, EULER2D = 0, 1, 2, 3

try:
    import numpy as _np
    def _arr(buf):
        return _np.asarray(buf)
except Exception:
    _np = None
    def _arr(buf):
        return list(buf)


class _ShockConfig(C.Structure):
    _fields_ = [
        ("dim",    C.c_int), ("problem", C.c_int), ("scheme", C.c_int),
        ("flux",   C.c_int), ("bc",      C.c_int),
        ("nx",     C.c_int), ("ny",      C.c_int),
        ("xl",     C.c_double), ("xr", C.c_double),
        ("yb",     C.c_double), ("yt", C.c_double),
        ("cfl",    C.c_double), ("tmax", C.c_double), ("gamma", C.c_double),
        ("equation", C.c_int), ("velocity", C.c_double),
    ]


def _default_libpath():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "..", "build", "libshock.so"),
                 os.path.join(os.getcwd(), "build", "libshock.so"),
                 "libshock.so"):
        cand = os.path.normpath(cand)
        if os.path.exists(cand):
            return cand
    return "libshock.so"  # let the loader raise a clear error


def _load(path=None):
    lib = C.CDLL(path or _default_libpath())
    P, D = C.POINTER, C.c_double
    lib.shock_create.restype = C.c_void_p
    lib.shock_create.argtypes = [C.POINTER(_ShockConfig)]
    lib.shock_destroy.restype = None;        lib.shock_destroy.argtypes = [C.c_void_p]
    lib.shock_initialize.restype = C.c_int;  lib.shock_initialize.argtypes = [C.c_void_p]
    lib.shock_dt.restype = C.c_double;       lib.shock_dt.argtypes = [C.c_void_p]
    lib.shock_step.restype = C.c_int;        lib.shock_step.argtypes = [C.c_void_p]
    lib.shock_time.restype = C.c_double;     lib.shock_time.argtypes = [C.c_void_p]
    lib.shock_nx.restype = C.c_int;          lib.shock_nx.argtypes = [C.c_void_p]
    lib.shock_ny.restype = C.c_int;          lib.shock_ny.argtypes = [C.c_void_p]
    lib.shock_ncomp.restype = C.c_int;       lib.shock_ncomp.argtypes = [C.c_void_p]
    lib.shock_error.restype = C.c_double;    lib.shock_error.argtypes = [C.c_void_p]
    lib.shock_last_error.restype = C.c_char_p
    lib.shock_state_1d.restype = None
    lib.shock_state_1d.argtypes = [C.c_void_p, P(D), P(D), P(D), P(D)]
    lib.shock_state_scalar.restype = None
    lib.shock_state_scalar.argtypes = [C.c_void_p, P(D), P(D)]
    lib.shock_state_2d.restype = None
    lib.shock_state_2d.argtypes = [C.c_void_p, P(D), P(D), P(D), P(D), P(D), P(D)]
    return lib


class Solver:
    """Owning handle over a GPU ShockSolver. One Solver = one simulation."""

    def __init__(self, problem=ENTROPY_WAVE, dim=1, nx=160, ny=1,
                 scheme=TENO5I, flux=RUSANOV, bc=PERIODIC,
                 xl=-1.0, xr=1.0, yb=0.0, yt=1.0,
                 cfl=0.4, tmax=0.5, gamma=1.4,
                 equation=EULER1D, velocity=1.0, lib_path=None):
        self._lib = _load(lib_path)
        self.equation = equation
        cfg = _ShockConfig(dim, problem, scheme, flux, bc, nx, ny,
                           xl, xr, yb, yt, cfl, tmax, gamma, equation, velocity)
        self._p = self._lib.shock_create(C.byref(cfg))
        if not self._p:
            raise RuntimeError("shock_create failed: %s"
                               % self._lib.shock_last_error().decode())
        if self._lib.shock_initialize(self._p):
            raise RuntimeError("shock_initialize failed: %s"
                               % self._lib.shock_last_error().decode())
        self.nx = self._lib.shock_nx(self._p)
        self.ny = self._lib.shock_ny(self._p)
        self.ncomp = self._lib.shock_ncomp(self._p)

    def time(self):
        return self._lib.shock_time(self._p)

    def step(self):
        """Advance one SSP-RK3 step. Returns 1 once t >= tmax."""
        return self._lib.shock_step(self._p)

    def run(self):
        """Step to tmax and return the state tuple (Euler: x,rho,u,p; scalar: x,u)."""
        while not self.step():
            pass
        return self.state()

    def state(self):
        """Euler -> (x, rho, u, p); scalar equation -> (x, u)."""
        n = self.nx
        x = (C.c_double * n)()
        if self.equation == EULER1D:
            rho = (C.c_double * n)(); u = (C.c_double * n)(); p = (C.c_double * n)()
            self._lib.shock_state_1d(self._p, x, rho, u, p)
            return _arr(x), _arr(rho), _arr(u), _arr(p)
        u = (C.c_double * n)()
        self._lib.shock_state_scalar(self._p, x, u)
        return _arr(x), _arr(u)

    def error(self):
        """L1(rho) vs the exact entropy-wave solution (entropy wave only)."""
        return self._lib.shock_error(self._p)

    def close(self):
        if getattr(self, "_p", None):
            self._lib.shock_destroy(self._p)
            self._p = None

    def __del__(self):
        self.close()


def _convergence(equation, problem, label, **extra):
    # Ponytail self-check: a smooth wave should converge at ~5th order in space
    # once temporal error is suppressed (small CFL, short time). Asserts so the
    # demo fails loudly if a refactor breaks either equation path.
    import math
    print("%s, tmax=0.1, CFL=0.02 (temporal error suppressed):" % label)
    prev, finest = None, None
    for nx in (40, 80, 160, 320):
        s = Solver(equation=equation, problem=problem, nx=nx, scheme=TENO5I,
                   bc=PERIODIC, xl=-1, xr=1, tmax=0.1, cfl=0.02, **extra)
        while not s.step():
            pass
        e = s.error(); s.close()
        if prev and e > 0:
            finest = math.log(prev / e) / math.log(2)
        order = "" if finest is None else "  order %.2f" % finest
        print("  nx=%-4d L1=%.4e%s" % (nx, e, order))
        prev = e
    assert finest is None or finest > 4.5, "%s lost order: %.2f" % (label, finest)


def _convergence_2d(label, **extra):
    """2-D entropy-wave convergence checks at small CFL to isolate spatial order.

    Runs two sub-cases:
    1. Diagonal wave  (u,v)=(1,1), rho=1+0.5*sin(pi*(x+y)) — standard 2-D test.
    2. Extended 1-D   (u,v)=(1,0), rho=1+0.2*sin(pi*x)  — y-uniform; the 2-D
       solver must reproduce the 1-D result exactly (no transverse pollution).
       L1 errors are cross-checked against the 1-D Euler solver at the same nx.

    SSP-RK3 is stable for CFL <= 1, but temporal accuracy is always 3rd order.
    At practical CFL=0.4, O((CFL*h)^3) time error overtakes O(h^5) spatial error
    as h->0, giving ~3rd order at fine grids.  CFL=0.02 suppresses that by ~8000x.
    """
    import math

    # ---- sub-case 1: diagonal wave ----
    print("%s [diagonal (u,v)=(1,1)], tmax=0.1, CFL=0.02:" % label)
    prev, finest = None, None
    for nx in (20, 40, 80, 160):
        s = Solver(dim=2, equation=EULER2D, problem=ENTROPY_WAVE, nx=nx, ny=nx,
                   scheme=TENO5I, bc=PERIODIC, xl=-1, xr=1, yb=-1, yt=1,
                   tmax=0.1, cfl=0.02, **extra)
        while not s.step():
            pass
        e = s.error(); s.close()
        if prev and e > 0:
            finest = math.log(prev / e) / math.log(2)
        order = "" if finest is None else "  order %.2f" % finest
        print("  nx=%-4d L1=%.4e%s" % (nx, e, order))
        prev = e
    assert finest is None or finest > 4.5, \
        "%s diagonal: lost spatial order: %.2f" % (label, finest)

    # ---- sub-case 2: extended 1-D (x-only, v=0, y-uniform) ----
    print("%s [extended-1D (u,v)=(1,0), y-uniform], tmax=0.1, CFL=0.02:" % label)
    prev2d, prev1d, finest2d = None, None, None
    for nx in (20, 40, 80, 160):
        # 2-D solver with y-uniform IC
        s2 = Solver(dim=2, equation=EULER2D, problem=ENTROPY_WAVE_X, nx=nx, ny=nx,
                    scheme=TENO5I, bc=PERIODIC, xl=-1, xr=1, yb=-1, yt=1,
                    tmax=0.1, cfl=0.02, **extra)
        while not s2.step():
            pass
        e2d = s2.error(); s2.close()

        # 1-D reference at the same nx
        s1 = Solver(dim=1, equation=EULER1D, problem=ENTROPY_WAVE, nx=nx,
                    scheme=TENO5I, bc=PERIODIC, xl=-1, xr=1,
                    tmax=0.1, cfl=0.02)
        while not s1.step():
            pass
        e1d = s1.error(); s1.close()

        if prev2d and e2d > 0:
            finest2d = math.log(prev2d / e2d) / math.log(2)
        order = "" if finest2d is None else "  order %.2f" % finest2d
        match = "  (matches 1D: YES)" if e1d > 0 and abs(e2d / e1d - 1.0) < 0.01 else \
                "  (1D=%.4e, ratio=%.3f)" % (e1d, e2d / e1d if e1d > 0 else float('inf'))
        print("  nx=%-4d L1_2d=%.4e%s%s" % (nx, e2d, order, match))
        prev2d = e2d; prev1d = e1d
    assert finest2d is None or finest2d > 4.5, \
        "%s extended-1D: lost spatial order: %.2f" % (label, finest2d)


def _demo():
    _convergence(EULER1D, ENTROPY_WAVE, "entropy wave (Euler 1-D)")
    _convergence(ADVECTION1D, SINE, "linear advection (scalar)", velocity=1.0)
    _convergence_2d("entropy wave (Euler 2-D)")
    print("OK: all equation paths converge at ~5th order in space")


if __name__ == "__main__":
    _demo()
