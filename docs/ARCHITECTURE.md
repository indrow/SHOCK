# Architecture and extension guide

## Data convention (read this first)

The solver is **finite-volume**. The state array `U` holds **cell averages** of
the conservative variables `[ρ, ρu, E]`, not point samples. This matters in two
places:

- **Reconstruction** (`shock_recon.h`) is a finite-volume face reconstruction.
  The combined optimal-weight stencil `(2u0-13u1+47u2+27u3-3u4)/60` is exact
  through degree 4 (5th order) on cell averages, but only through degree 1 (2nd
  order) on point samples — the cell-average moment `+dx²/12` is what buys the
  extra orders. Any test that feeds `f(x_center)` point values will see 2nd
  order even though the recon is correct. Feed exact cell averages
  (`(cos a − cos b)/dx` for sin) instead. This is exactly the bug that made
  `tests/test_recon.cu` report 2nd order; see PROGRESS.md.
- **Initial / exact states** are built as Gauss-quadrature cell averages
  (9-point rule) on the host in `shock_initialize`.

## Per-step pipeline (all on device)

Each `eval_rhs` runs, in order:

1. **BC** — `k_bc_zerograd` (constant extrapolation) or `k_bc_periodic` (wrap).
2. **Primitive** — `k_primitive`: conservative→primitive, `sqrt(ρ)`, enthalpy,
   and accumulates `smax` over interior cells.
3. **Eigen** — `k_eigen`: Roe-averaged left/right eigensystem per face
   (verified `L·R = I`).
4. **Recon** — `k_recon`: project the 6-cell conservative stencil into
   characteristic variables with the face eigensystem, TENO-5 reconstruct the
   left/right face states per characteristic, back-transform to conservative.
5. **Flux** — `k_flux`: characteristic-wise Rusanov flux per face.
6. **Divergence** — `k_div`: `(F_{i−1/2} − F_{i+1/2})/dx`.

The host advances with **SSP-RK3** (`k_rk`, 3 stages). `dt` comes from the
stage-1 RHS pass (`cfl·dx/smax`). After stage 3, `k_primitive` is re-run so the
cached primitive buffer matches the final `U^(n+1)` (see "Output invariant"
below).

Ghost width: `k = 5` ghosts each side; `s = 2` for the recon interior. Layout is
`U[i*3 + c]` over `nxx = nx + 2k` cells.

## Output invariant

`d_pvar` (read by `shock_state_1d` / `shock_error`) must equal `primitive(d_U)`
at the end of a step. The naive structure breaks this: the last `eval_rhs` of
`shock_step` computes `pvar = primitive(U^(2))` (the stage-2 intermediate) just
before stage 3 advances `d_U` to `U^(3)`. SSP-RK3's stage-2 value is
`U^n + 0.5·dt·L`, so the reported state was lagged by half a step — a clean
factor-½ in the measured RHS and a flat (0th-order) error floor. The fix is the
single `k_primitive` launch after stage 3. Keep it.

## Extension points

The design is "add a header / an enum case / a kernel":

- **New reconstruction scheme**: add the function to `shock_recon.h`, add a
  `SHOCK_SCHEME_*` to `shock_api.h`, and branch on it in `k_recon`.
- **New physics** (e.g. a different system): add a `shock_euler*.h` in the style
  of `shock_euler1d.h` (flux/primitive/Roe/Rusanov) and point the kernels at it.
- **New flux / BC / problem**: add an enum case in `shock_api.h` and a kernel
  (or branch) in `shock_engine.cu`.

The C ABI is the stable surface: the CLI and the Python wrapper both go through
`shock_api.h`, so existing call sites keep working when fields are added.

## 2-D Implementation

The 2-D Euler solver is fully implemented and operational as a true unsplit multi-dimensional finite-volume scheme. It includes the following features:

1. **4-Component State:** The conservative state holds `[ρ, ρu, ρv, E]` (`Vec<4>`, `Mat4` in [shock_common.h](../src/shock_common.h)), mapping to a ghosted 2-D grid of shape `nxx × nyy` (where `k=6` ghost cells are used on each side).
2. **2-D Physics Policy:** Implemented in [shock_euler2d.h](../src/shock_euler2d.h), specifying the x-flux `F`, y-flux `G`, primitive/conservative maps, and two independent 4×4 Roe-averaged eigensystems (`roe_face_x` and `roe_face_y`).
3. **2-D Pipeline:** 
   - **BCs:** Handled in x and y directions by `k_bc2d_x` and `k_bc2d_y`.
   - **Reconstruction:** Uses a two-pass unsplit reconstruction. First, longitudinal TENO-5 reconstruction projects state stencils onto x/y characteristic spaces (`k_recon_x`, `k_recon_y`) to produce left/right face states. Second, a transverse pass gathers 5 face values and applies 3-point Gauss quadrature (`teno5_face3` in [shock_recon.h](../src/shock_recon.h)).
   - **Flux & Divergence:** Back-transforms Gauss-point states to conservative variables, evaluates local Rusanov fluxes, and applies a weights-sum (`k_flux_x`, `k_flux_y`) to calculate 2-D divergence: `div = (F_i-1/2 - F_i+1/2)/dx + (G_j-1/2 - G_j+1/2)/dy` (`k_div2d`).
4. **Verification:** Validated using diagonal 2-D entropy-wave advection (verifying 5th-order spatial convergence under small CFL constraints), steady isentropic vortex, and 2-D Riemann (config 5) cases.

## Modular Engine Layout

To keep the GPU engine manageable and clean, the template solvers and device kernels are split dimensionally:
- **[shock_engine.cu](../src/shock_engine.cu):** Contains the file-local error helper (`err_msg`), the type-erased `ShockSolver` wrapper, compile-time dispatch wrappers, and the flat `extern "C"` ABI functions.
- **[shock_engine1d.cuh](../src/shock_engine1d.cuh):** Contains all 1-D device kernels and the [SolverTpl](../src/shock_engine1d.cuh#L173) template solver class.
- **[shock_engine2d.cuh](../src/shock_engine2d.cuh):** Contains all 2-D device kernels, constants (such as the Gauss-Legendre weights `GW3`), and the [SolverTpl2D](../src/shock_engine2d.cuh#L303) template solver class.

The `.cuh` headers are included directly within the anonymous namespace of `shock_engine.cu` to preserve compiler optimizations, inline template expansions, and shared constants.

