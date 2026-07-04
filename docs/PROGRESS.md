# SHOCK GPU solver: progress and status

Living document. Newest status at the top.

## Current status (latest)

- **Modular GPU Engine:** Modularized the monolithic `shock_engine.cu` file by separating the 1-D template solver (`shock_engine1d.cuh`) and 2-D template solver (`shock_engine2d.cuh`). This reduced the main `shock_engine.cu` file from ~1,000 lines to under 200 lines, improving clarity while keeping static compile-time optimizations intact.
- **2-D Euler Solver:** The 2-D unsplit solver is fully implemented, verified, and validated (entropy wave, Riemann 2D, and steady isentropic vortex problems all work as expected).
- **SOD shock tube:** correct (textbook rarefaction fan, contact, and shock).
- **Entropy wave:** **converges at the design order** — 5th order in space, 3rd order in time. Fixed-CFL runs at CFL=0.4 show time-limited ~3rd order at fine grids because temporal error O((CFL·h)³) overtakes spatial error O(h⁵) as h→0. This is expected behavior: SSP-RK3 is *stable* for CFL ≤ 1, but stability and temporal accuracy order are independent. Using CFL=0.02 suppresses temporal error and isolates the 5th spatial rate.

### Resolved: two unrelated bugs that both surfaced as "wrong convergence order"

**1. Reconstruction unit test reported 2nd order (the test was wrong, not the recon).**
The solver is *finite-volume*: `U` holds cell averages and `recon::teno5` is a
finite-volume face reconstruction. The combined optimal-weight stencil
`(2u0-13u1+47u2+27u3-3u4)/60` is 5th-order on **cell averages** but only 2nd-order on
**point samples** (it is exact through degree 1 on points, degree 4 on cell averages — the
`+dx²/12` cell-average moment is what buys the extra orders). The test fed point samples
`sin(x_center)` and compared to `sin(face)`. Fix: feed exact cell averages
`(cos(a)-cos(b))/dx`. Result — clean 5th order:

```
n= 40  |o0-f(face)|=7.8e-08   order 5.08
n= 80                  2.3e-09           5.04
n=160                  7.0e-11           5.01
n=320                  2.2e-12           (roundoff)
```

The reconstruction math, candidate polynomials, optimal weights, smoothness indicators,
and TENO cutoff were all correct all along.

**2. Entropy-wave solver L1 error was flat (~1.2e-4) regardless of nx.**
Root cause: the diagnostic output read `d_pvar`, but the last `eval_rhs` in `shock_step`
computes `pvar = primitive(U⁽²⁾)` right before stage 3 advances `d_U` to `U⁽³⁾`. So the
reported state was the SSP-RK3 **stage-2 intermediate** = `Uⁿ + 0.5·dt·L`, i.e. lagged by
half a step — a clean factor-½ in the measured RHS, everywhere, independent of nx. The
conservative state `d_U` always evolved correctly (so SOD, which is order-1, looked fine);
only the output was one stage behind on the final step. Fix: refresh `pvar` (one
`k_primitive` launch) after stage 3 in `shock_step`. Verified:

```
one-step RHS ratio  measured/exact : 0.500 -> 0.9999
# 1-D results (same design rates expected for 2-D):
entropy wave, fixed CFL=0.4, tmax=0.5: ~3rd order (4.6->4.0->3.4->3.1->3.0)  [time-limited at fine grid]
entropy wave, CFL=0.02 (temporal suppressed): 4.99, 5.00, 5.00              [spatial 5th order]
nx=640 L1(rho): 1.6e-5 (before) -> 4.1e-11 (after)
```

---

## What is done

### Toolchain (installed by the user)

- CUDA 13.3 at `/usr/local/cuda-13.3` (nvcc 13.3.73).
- Host compiler pinned to g++-15 (`/usr/bin/g++-15`). CUDA 13's nvcc rejects the system
  gcc 16, so `-ccbin g++-15 -allow-unsupported-compiler` is required.
- clang 22, cmake 4.3, eigen3-devel also installed (eigen is not used by the GPU kernels).

Verified compile recipe:
```
nvcc -arch=sm_75 -ccbin g++-15 -allow-unsupported-compiler -O2 -std=c++17
```
Baked into `CMakeLists.txt` via `CMAKE_CUDA_HOST_COMPILER`.

### Architecture (modular, GPU-first)

```
CMakeLists.txt          build: libshock.so (shared, for ctypes) + shock_cli
src/
  shock_common.h        Vec<N>, Mat3/Mat4: minimal device+host math (no Eigen)
  shock_euler1d.h       1-D Euler flux / primitive / Roe eigensystem / Rusanov (host+device)
  shock_euler2d.h       2-D Euler flux / primitive / Roe eigensystems (host+device)
  shock_scalar1d.h      scalar advection & Burgers flux / primitive / Roe (host+device)
  shock_recon.h         Lagrange reconstruction: teno5/teno5i (device). Extensible here.
  shock_api.h           flat C ABI (create/initialize/step/state/error/destroy) + enums
  shock_engine.cu       C ABI entry points & dispatchers
  shock_engine1d.cuh    1-D kernels and template solver class
  shock_engine2d.cuh    2-D kernels and template solver class
  cli_main.cpp          command-line driver
tests/
  test_recon.cu         reconstruction accuracy unit test
  test_recon2d.cu       2-D reconstruction accuracy unit test
```

Extension points by design: new physics means a `shock_euler*.h`; new scheme means add to
`shock_recon.h` plus a `SHOCK_SCHEME_*` enum; new flux, BC, or problem means an enum plus a
kernel.

### Pipeline (per RHS eval, all on device)

BC, then primitive (and max wave speed), then Roe eigensystem, then characteristic TENO
reconstruction, then Rusanov flux, then divergence; SSP-RK3 on the host. dt comes from the
stage-1 RHS pass.

### Boundary conditions

Added a `ShockBC` enum (`ZEROGRAD`, `PERIODIC`). The entropy wave now defaults to periodic
(the domain width equals one full wave period), which removed the dominant boundary
contamination (full-domain L1 dropped from about 3e-2 to about 1e-4).

---

## Build and run
```
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
cmake --build build -j
export LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH
./build/shock_cli --problem sod --nx 200 --tmax 0.2 --dump sod.dat
./build/shock_cli --problem entropy_wave --nx 160 --scheme teno5i
./build/shock_cli --equation euler2d --problem entropy_wave --nx 160
```

## Roadmap
1. ~~Resolve the 2nd-order reconstruction bug~~ — done. It was a test/data-convention bug (point values fed to an FV reconstruction); the recon was always 5th-order.
2. ~~Re-confirm entropy-wave convergence~~ — done. The solver was correct; the diagnostic output read a stale stage-2 `pvar`. Now 5th-order space / 3rd-order time.
3. ~~README, ARCHITECTURE, and extension guide~~ — updated to document 2-D and modular engine components.
4. Python ctypes wrapper (`python/shock.py`).
5. ~~2-D Euler extension (x and y, 3-point Gauss quadrature flux) and test~~ — done, fully verified and merged.
6. ~~Modularization of shock_engine.cu~~ — done, split into 1-D and 2-D headers.
7. Hermite-based solver (HTENO/HWENO schemes).

