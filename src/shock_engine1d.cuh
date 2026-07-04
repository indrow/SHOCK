// shock_engine1d.cuh — 1-D GPU solver templates and kernels.
// Included inside the anonymous namespace of shock_engine.cu.
#pragma once

// ---- equation-generic kernels (N = Eq::N) ----

template<class Eq>
__global__ void k_bc_zerograd(int nxx, int k, double* U) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= k) return;
    int li = k - 1 - m, ri = nxx - 1 - m;
    for (int c = 0; c < Eq::N; ++c) {
        U[li * Eq::N + c] = U[k * Eq::N + c];
        U[ri * Eq::N + c] = U[(nxx - k - 1) * Eq::N + c];
    }
}
template<class Eq>
__global__ void k_bc_periodic(int nxx, int nx, int k, double* U) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= k) return;
    int li = k - 1 - m, ri = nxx - 1 - m;
    for (int c = 0; c < Eq::N; ++c) {
        U[li * Eq::N + c] = U[(nx + k - 1 - m) * Eq::N + c];   // <- last k interior
        U[ri * Eq::N + c] = U[(k + k - 1 - m) * Eq::N + c];    // <- first k interior
    }
}

// Primitive variables + Roe auxiliaries; also accumulate max wave speed.
template<class Eq>
__global__ void k_primitive(int nxx, int k, typename Eq::Params ep,
                            const double* U, double* pvar, double* sr, double* h,
                            double* smax) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nxx) return;
    Vec<Eq::N> q; for (int c = 0; c < Eq::N; ++c) q[c] = U[i * Eq::N + c];
    Vec<Eq::N> w = Eq::primitive(q, ep);
    for (int c = 0; c < Eq::N; ++c) pvar[i * Eq::N + c] = w[c];
    double sri = 0.0, hi = 0.0;
    Eq::roe_aux(q, w, sri, hi);
    sr[i] = sri; h[i] = hi;
    if (i >= k && i < nxx - k)
        atomicMaxDouble(smax, Eq::max_speed(w, ep));
}

// Roe-averaged left/right eigensystem at each face i in [0, nxx-1).
template<class Eq>
__global__ void k_eigen(int nxx, typename Eq::Params ep,
                        const double* pvar, const double* sr, const double* h,
                        double* Leig, double* Reig) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nxx - 1) return;
    Vec<Eq::N> wl, wr;
    for (int c = 0; c < Eq::N; ++c) { wl[c] = pvar[i * Eq::N + c]; wr[c] = pvar[(i + 1) * Eq::N + c]; }
    Mat<Eq::N> L, R;
    Eq::roe_face(wl, wr, sr[i], sr[i + 1], h[i], h[i + 1], ep, L, R);
    store_mat(L, Leig + i * Eq::N * Eq::N);
    store_mat(R, Reig + i * Eq::N * Eq::N);
}

// Characteristic-wise TENO reconstruction of the two face states per cell.
template<class Eq>
__global__ void k_recon(int nxx, int s, int scheme, const double* U,
                        const double* Leig, const double* Reig,
                        double* uxl, double* uxr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s || i >= nxx - s - 1) return;
    Mat<Eq::N> L = load_mat<Eq::N>(Leig + i * Eq::N * Eq::N);
    Mat<Eq::N> R = load_mat<Eq::N>(Reig + i * Eq::N * Eq::N);
    bool improved = (scheme == SHOCK_SCHEME_TENO5I);

    double vc[6][Eq::N];
    for (int m = 0; m < 6; ++m) {
        Vec<Eq::N> q; for (int c = 0; c < Eq::N; ++c) q[c] = U[(i - 2 + m) * Eq::N + c];
        Vec<Eq::N> p = L * q;
        for (int c = 0; c < Eq::N; ++c) vc[m][c] = p[c];
    }
    Vec<Eq::N> lo, hi;
    for (int c = 0; c < Eq::N; ++c) {
        double st[6] = {vc[0][c], vc[1][c], vc[2][c], vc[3][c], vc[4][c], vc[5][c]};
        double o0, o1;
        recon::teno5(st, o0, o1, improved);
        lo[c] = o0; hi[c] = o1;
    }
    Vec<Eq::N> cl = R * lo, cr = R * hi;
    for (int c = 0; c < Eq::N; ++c) { uxl[i * Eq::N + c] = cl[c]; uxr[i * Eq::N + c] = cr[c]; }
}

// Rusanov flux at each face i in [k-1, nxx-k).
template<class Eq>
__global__ void k_flux(int nxx, int k, typename Eq::Params ep,
                       const double* uxl, const double* uxr,
                       const double* Leig, const double* Reig, double* fx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k - 1 || i >= nxx - k) return;
    Vec<Eq::N> ql, qr;
    for (int c = 0; c < Eq::N; ++c) { ql[c] = uxl[i * Eq::N + c]; qr[c] = uxr[i * Eq::N + c]; }
    Vec<Eq::N> wl = Eq::primitive(ql, ep), wr = Eq::primitive(qr, ep);
    Vec<Eq::N> fl = Eq::flux(ql, wl, ep), fr = Eq::flux(qr, wr, ep);
    Vec<Eq::N> a = Eq::max_local_wave_speed(wl, wr, ep);
    Mat<Eq::N> L = load_mat<Eq::N>(Leig + i * Eq::N * Eq::N);
    Mat<Eq::N> R = load_mat<Eq::N>(Reig + i * Eq::N * Eq::N);
    Vec<Eq::N> f = rusanov_flux(ql, qr, fl, fr, L, R, a);
    for (int c = 0; c < Eq::N; ++c) fx[i * Eq::N + c] = f[c];
}

// Divergence -> semi-discrete RHS for interior cells.
template<class Eq>
__global__ void k_div(int nxx, int k, double area, const double* fx, double* rhsu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k || i >= nxx - k) return;
    for (int c = 0; c < Eq::N; ++c)
        rhsu[i * Eq::N + c] = (fx[(i - 1) * Eq::N + c] - fx[i * Eq::N + c]) / area;
}

// SSP-RK3 stage update for interior cells.
template<class Eq>
__global__ void k_rk(int nxx, int k, int stage, double dt,
                     const double* U0, const double* rhsu, double* U) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k || i >= nxx - k) return;
    for (int c = 0; c < Eq::N; ++c) {
        double u0 = U0[i * Eq::N + c], qn = U[i * Eq::N + c], r = rhsu[i * Eq::N + c], un;
        if (stage == 1)      un = u0 + dt * r;
        else if (stage == 2) un = 0.75 * u0 + 0.25 * (qn + dt * r);
        else                 un = (u0 + 2.0 * (qn + dt * r)) / 3.0;
        U[i * Eq::N + c] = un;
    }
}

// ---- templated solver ----

template<class Eq>
struct SolverTpl {
    static constexpr int N = Eq::N;
    ShockConfig cfg;
    typename Eq::Params ep;
    int nx, nxx, k = 5, s = 2;
    double dx, area, xl, xr;
    double t = 0.0;

    double *d_U = nullptr, *d_U0 = nullptr, *d_rhsu = nullptr;
    double *d_pvar = nullptr, *d_sr = nullptr, *d_h = nullptr;
    double *d_Leig = nullptr, *d_Reig = nullptr;
    double *d_uxl = nullptr, *d_uxr = nullptr, *d_fx = nullptr;
    double *d_smax = nullptr;

    double *h_x = nullptr;         // cell centers, size nxx
    double *h_exact = nullptr;     // exact component-0 (rho/u) for smooth ICs, size nxx

    int setup() {
        nx = cfg.nx; k = 5; s = 2;
        nxx = nx + 2 * k;
        xl = cfg.xl; xr = cfg.xr;
        dx = (xr - xl) / nx;
        area = dx;
        t = 0.0;
        int NN = N * N;
        auto A = [&](int cnt) { return cnt * sizeof(double); };
        CHECK(cudaMalloc(&d_U,    A(nxx * N)));
        CHECK(cudaMalloc(&d_U0,   A(nxx * N)));
        CHECK(cudaMalloc(&d_rhsu, A(nxx * N)));
        CHECK(cudaMalloc(&d_pvar, A(nxx * N)));
        CHECK(cudaMalloc(&d_sr,   A(nxx)));
        CHECK(cudaMalloc(&d_h,    A(nxx)));
        CHECK(cudaMalloc(&d_Leig, A(nxx * NN)));
        CHECK(cudaMalloc(&d_Reig, A(nxx * NN)));
        CHECK(cudaMalloc(&d_uxl,  A(nxx * N)));
        CHECK(cudaMalloc(&d_uxr,  A(nxx * N)));
        CHECK(cudaMalloc(&d_fx,   A(nxx * N)));
        CHECK(cudaMalloc(&d_smax, A(1)));
        cudaMemset(d_U, 0, A(nxx * N));
        h_x = (double*)malloc(A(nxx));
        h_exact = (double*)calloc(nxx, sizeof(double));
        for (int i = 0; i < nxx; ++i)
            h_x[i] = ((double)i - (double)k + 0.5) * dx + xl;
        return err_msg().empty() ? 0 : 1;
    }

    ~SolverTpl() {
        cudaFree(d_U); cudaFree(d_U0); cudaFree(d_rhsu); cudaFree(d_pvar);
        cudaFree(d_sr); cudaFree(d_h); cudaFree(d_Leig); cudaFree(d_Reig);
        cudaFree(d_uxl); cudaFree(d_uxr); cudaFree(d_fx); cudaFree(d_smax);
        free(h_x); free(h_exact);
    }

    // Launch the full RHS pipeline writing d_rhsu (assumes BC already applied).
    void eval_rhs() {
        int nxx = this->nxx, k = this->k, s = this->s;
        CHECK(cudaMemset(d_smax, 0, sizeof(double)));
        if (cfg.bc == SHOCK_BC_PERIODIC)
            k_bc_periodic<Eq><<<grid1(k), k>>>(nxx, nx, k, d_U);
        else
            k_bc_zerograd<Eq><<<grid1(k), k>>>(nxx, k, d_U);
        k_primitive<Eq><<<grid1(nxx), BLK>>>(nxx, k, ep, d_U, d_pvar, d_sr, d_h, d_smax);
        k_eigen    <Eq><<<grid1(nxx), BLK>>>(nxx, ep, d_pvar, d_sr, d_h, d_Leig, d_Reig);
        k_recon    <Eq><<<grid1(nxx), BLK>>>(nxx, s, cfg.scheme, d_U, d_Leig, d_Reig, d_uxl, d_uxr);
        k_flux     <Eq><<<grid1(nxx), BLK>>>(nxx, k, ep, d_uxl, d_uxr, d_Leig, d_Reig, d_fx);
        k_div      <Eq><<<grid1(nxx), BLK>>>(nxx, k, area, d_fx, d_rhsu);
    }

    int init() {
        int nxx = this->nxx, k = this->k;
        int problem = cfg.problem;
        std::vector<double> U(nxx * N, 0.0);
        for (int i = 0; i < nxx; ++i) {
            Vec<N> q;
            for (int c = 0; c < N; ++c) q[c] = 0.0;
            if (Eq::smooth_ic(problem)) {
                for (int qq = 0; qq < NQ; ++qq) {
                    Vec<N> c = Eq::conservative(
                        Eq::primitive_ic(problem, h_x[i] + dx * GQ_X[qq] / 2.0, ep), ep);
                    for (int c2 = 0; c2 < N; ++c2) q[c2] += GQ_W[qq] * c[c2] / 2.0;
                }
            } else {
                q = Eq::conservative(Eq::primitive_ic(problem, h_x[i], ep), ep);
            }
            for (int c = 0; c < N; ++c) U[i * N + c] = q[c];
        }
        CHECK(cudaMemcpy(d_U, U.data(), sizeof(double) * nxx * N, cudaMemcpyHostToDevice));

        if (Eq::has_exact(problem)) {
            double tf = cfg.tmax;
            for (int i = k; i < nxx - k; ++i) {
                Vec<N> q;
                for (int c = 0; c < N; ++c) q[c] = 0.0;
                for (int qq = 0; qq < NQ; ++qq) {
                    Vec<N> c = Eq::conservative(
                        Eq::exact_primitive(problem, h_x[i] + dx * GQ_X[qq] / 2.0, tf, ep), ep);
                    for (int c2 = 0; c2 < N; ++c2) q[c2] += GQ_W[qq] * c[c2] / 2.0;
                }
                Vec<N> w = Eq::primitive(q, ep);
                h_exact[i] = w[0];
            }
        }
        t = 0.0;
        return 0;
    }

    double get_dt() {
        eval_rhs();
        double smax = 0.0;
        CHECK(cudaMemcpy(&smax, d_smax, sizeof(double), cudaMemcpyDeviceToHost));
        if (smax <= 0.0) smax = 1e-14;
        double dt = cfg.cfl * dx / smax;
        if (t + dt > cfg.tmax) dt = cfg.tmax - t;
        return dt;
    }

    int do_step() {
        eval_rhs();   // stage-1 RHS passes as the max-speed pass for this step's dt
        double smax = 0.0;
        CHECK(cudaMemcpy(&smax, d_smax, sizeof(double), cudaMemcpyDeviceToHost));
        if (smax <= 0.0) smax = 1e-14;
        double dt = cfg.cfl * dx / smax;
        if (t + dt > cfg.tmax) dt = cfg.tmax - t;

        CHECK(cudaMemcpy(d_U0, d_U, sizeof(double) * nxx * N, cudaMemcpyDeviceToDevice));
        k_rk<Eq><<<grid1(nxx), BLK>>>(nxx, k, 1, dt, d_U0, d_rhsu, d_U);
        eval_rhs();
        k_rk<Eq><<<grid1(nxx), BLK>>>(nxx, k, 2, dt, d_U0, d_rhsu, d_U);
        eval_rhs();
        k_rk<Eq><<<grid1(nxx), BLK>>>(nxx, k, 3, dt, d_U0, d_rhsu, d_U);
        // Output invariant: refresh primitive (and sr/h) from final state
        k_primitive<Eq><<<grid1(nxx), BLK>>>(nxx, k, ep, d_U, d_pvar, d_sr, d_h, d_smax);
        t += dt;
        return (t >= cfg.tmax - 1e-12) ? 1 : 0;
    }

    void sync_out(std::vector<double>& pv) const {
        pv.assign(nxx * N, 0.0);
        CHECK(cudaMemcpy(pv.data(), d_pvar, sizeof(double) * nxx * N, cudaMemcpyDeviceToHost));
    }

    // Euler-shaped output: rho/u/p from primitive component 0/1/2.
    void state_1d(double* x, double* rho, double* u, double* p) const {
        std::vector<double> pv; sync_out(pv);
        for (int i = 0; i < nx; ++i) {
            int j = k + i;
            if (x)   x[i]   = h_x[j];
            if (rho) rho[i] = pv[j * N + 0];
            if (u)   u[i]   = pv[j * N + 1];
            if (p)   p[i]   = pv[j * N + 2];
        }
    }
    // Scalar output: the single component.
    void state_scalar(double* x, double* u) const {
        std::vector<double> pv; sync_out(pv);
        for (int i = 0; i < nx; ++i) {
            int j = k + i;
            if (x) x[i] = h_x[j];
            if (u) u[i] = pv[j * N + 0];
        }
    }

    double error() const {
        if (!Eq::has_exact(cfg.problem)) return -1.0;
        std::vector<double> pv; sync_out(pv);
        double e = 0.0;
        for (int i = 0; i < nx; ++i) { int j = k + i; e += fabs(pv[j * N + 0] - h_exact[j]); }
        return e / nx;
    }
};
