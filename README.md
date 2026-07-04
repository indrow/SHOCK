# SHOCK — GPU finite-volume Euler solver

A compact, GPU-first 1-D and 2-D compressible-Euler solver using characteristic-wise
**TENO-5** reconstruction, a Rusanov flux, and SSP-RK3 time stepping. Targets
the GTX 1660 Ti (CUDA, `sm_75`) and builds a shared library (`libshock.so`)
drivable from C, the CLI, or Python.

This is a **port of an earlier CPU-based finite-volume solver**, reimplemented
in CUDA with dependency-free, host+device-safe math with help of LLMs. The recon and flux
algorithms carry over unchanged; the pipeline was rewritten to run end-to-end
on the GPU.

## Build

CUDA 13 with the host compiler pinned to `g++-15` (CUDA 13's nvcc rejects the
system gcc 16). The pin lives in `CMakeLists.txt` as `CMAKE_CUDA_HOST_COMPILER`.

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
cmake --build build -j
export LD_LIBRARY_PATH=$PWD/build:$LD_LIBRARY_PATH
```

This produces `build/libshock.so` (the engine) and `build/shock_cli`.

## Run

```bash
# Sod shock tube -> dump x rho u p to output/sod.dat
./build/shock_cli --problem sod --nx 200 --tmax 0.2 --dump sod.dat

# Smooth entropy wave (periodic; has an exact solution for error diagnostics)
./build/shock_cli --problem entropy_wave --nx 160 --scheme teno5i

# 2-D Euler: entropy wave / isentropic vortex / Riemann
./build/shock_cli --equation euler2d --problem entropy_wave --nx 160
./build/shock_cli --equation euler2d --problem vortex2d   --nx 128 --tmax 1.0
./build/shock_cli --equation euler2d --problem riemann2d  --nx 256 --tmax 0.8 --dump r2d.dat

# Other flags: --cfl X  --tmax T  --scheme teno5|teno5i
#               --bc zerograd|periodic  --xl X --xr X  --gamma G
# 1-D problems: entropy_wave | sod | shu | blast | sine (scalar)
# 2-D problems: entropy_wave | vortex2d | riemann2d
```

`--problem entropy_wave` prints `L1(rho)` against the exact advected solution.

## Python

```bash
python3 python/shock.py        # self-test: entropy-wave convergence
```

```python
import sys; sys.path.insert(0, "python")
from shock import Solver, ENTROPY_WAVE, TENO5I, PERIODIC, SOD, ZEROGRAD

s = Solver(problem=ENTROPY_WAVE, nx=160, scheme=TENO5I, bc=PERIODIC,
           xl=-1, xr=1, tmax=0.5)
x, rho, u, p = s.run()          # step to tmax, return state arrays
print(s.error())                # L1(rho) vs exact (entropy wave only)
```

The wrapper is ctypes over the flat C ABI in [`src/shock_api.h`](src/shock_api.h);
numpy is optional (falls back to plain lists).

## Validated accuracy

The reconstruction is **5th order in space** on smooth flow. Convergence order
depends on which error source dominates:

- **Small CFL (0.02)**: temporal error O(dt³) ≪ spatial error O(h⁵) → **5th order**
- **Practical CFL (0.4)**: at fine grids, temporal error O((CFL·h)³) overtakes O(h⁵)
  → asymptotically **3rd order** (time-limited)

Note: SSP-RK3 is *stable* for CFL ≤ 1, but stability and temporal *accuracy*
order are independent. CFL=0.4 stays well within the stability region yet still
exhibits 3rd-order temporal truncation error that dominates at fine grids.

```
# 1-D Euler entropy wave (verified)
entropy wave, CFL=0.02 (temporal suppressed):   order 4.99, 5.00, 5.00
entropy wave, CFL=0.4  (time-limited, fine grid):  order ~3.0  (5th space × 3rd time)

# 2-D Euler entropy wave — same design rates apply
# Use CFL=0.02 (or run `python shock.py`) to isolate the 5th spatial order.
```

See [`docs/PROGRESS.md`](docs/PROGRESS.md) for status, the resolved bugs, and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the pipeline and how to
extend it.

## Project layout

```
src/
  shock_common.h      Vec<N>/Mat<N> device+host math (no Eigen)
  shock_euler1d.h     1-D Euler flux / primitive / Roe eigensystem
  shock_euler2d.h     2-D Euler flux (x+y) / primitive / Roe eigensystems
  shock_scalar1d.h    scalar advection & Burgers equation policies
  shock_recon.h       TENO-5 / TENO-5-i + 3-pt Gauss quadrature (extension point)
  shock_api.h         flat C ABI + enums (stable surface for CLI/Python)
  shock_engine.cu     C ABI entry points and compile-time dispatchers
  shock_engine1d.cuh  1-D CUDA kernels + SolverTpl template class
  shock_engine2d.cuh  2-D CUDA kernels + SolverTpl2D template class
  cli_main.cpp        command-line driver
python/shock.py       ctypes wrapper
tests/
  test_recon.cu       1-D reconstruction accuracy unit test
  test_recon2d.cu     2-D reconstruction accuracy unit test
docs/                 PROGRESS.md, ARCHITECTURE.md
```

## Roadmap

- ~~**2-D extension**~~ — Done. True unsplit 2-D Euler with characteristic TENO-5 recon, 3-point Gauss-quadrature transverse flux, SSP-RK3, and full BC support. Validated on entropy wave, isentropic vortex, and Riemann 2D. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
- **Hermite-based solver** — Hermite (HTENO/HWENO) reconstruction alongside the
  current Lagrange-stencil TENO-5, porting the Hermite schemes of the original
  CPU code (and the methods of the cited papers).

## License & citation

This project is **source-available for non-commercial use** under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0).
That means free use, modification, and distribution for research, teaching, and
personal use, but **not** for commercial purposes without a separate commercial
license from the author. (A "non-commercial" clause makes this source-available
rather than OSI-open-source.) See [`LICENSE`](LICENSE).

The Hermite/TENO schemes implemented here are the subject of the following
publications. **If you use this code or methods derived from it in any work, you
must cite all three:**

1. I. Wibisono, Yanuar, E. A. Kosasih. *"Fifth-Order Hermite Targeted
   Essentially Non-oscillatory Schemes for Hyperbolic Conservation Laws."*
   J. Sci. Comput., 2021. [doi:10.1007/s10915-021-01485-0](https://doi.org/10.1007/s10915-021-01485-0)
2. I. Wibisono, E. A. Kosasih, Yanuar. *"An Alternative Smoothness Measure
   Formulation of Targeted ENO Schemes for Compressible Flow Simulation."*
   Int. J. Appl. Math., 34(3), 2021.
   [pdf](https://www.diogenes.bg/ijam/contents/2021-34-3/10/10.pdf)
3. I. Wibisono, Yanuar, Gunawan. *"Hybrid Hermite TENO Scheme with a Simple
   Smoothness Indicator for Compressible Flow Simulations."*
   Results Appl. Math., 13:100234, 2022. [doi:10.1016/j.rinam.2021.100234](https://doi.org/10.1016/j.rinam.2021.100234)

GitHub exposes a "Cite this repository" button driven by [`CITATION.cff`](CITATION.cff).

