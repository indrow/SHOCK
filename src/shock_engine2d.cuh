// shock_engine2d.cuh — 2-D GPU solver templates and kernels.
// Included inside the anonymous namespace of shock_engine.cu.
#pragma once

// ==================== 2-D engine ====================

// 3-point Gauss-Legendre weights for the transverse face quadrature, scaled to
// the cell (CPU reference: gaussLegendre3Weights / 2 = {5/18, 4/9, 5/18}).
__device__ __constant__ double GW3[3] = {5.0/18.0, 4.0/9.0, 5.0/18.0};

// State layout: U[(j*nxx + i)*N + c], ghosted grid nxx × nyy with k=6 ghosts/side.

template<class Eq>
__global__ void k_bc2d_x(int nxx, int nyy, int nx, int k, int periodic, double* U) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 2 * k * nyy;
    if (m >= total) return;
    int j = m / (2 * k);
    int off = m % (2 * k);
    int gc, sc;
    if (off < k) { gc = k - 1 - off;       sc = periodic ? nx + k - 1 - off : k; }
    else         { int d = off - k; gc = nxx - 1 - d; sc = periodic ? k + k - 1 - d : nxx - k - 1; }
    for (int c = 0; c < Eq::N; ++c)
        U[(j * nxx + gc) * Eq::N + c] = U[(j * nxx + sc) * Eq::N + c];
}

template<class Eq>
__global__ void k_bc2d_y(int nxx, int nyy, int ny, int k, int periodic, double* U) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nxx * 2 * k;
    if (m >= total) return;
    int i = m / (2 * k);
    int off = m % (2 * k);
    int gr, sr;
    if (off < k) { gr = k - 1 - off;       sr = periodic ? ny + k - 1 - off : k; }
    else         { int d = off - k; gr = nyy - 1 - d; sr = periodic ? k + k - 1 - d : nyy - k - 1; }
    for (int c = 0; c < Eq::N; ++c)
        U[(gr * nxx + i) * Eq::N + c] = U[(sr * nxx + i) * Eq::N + c];
}

template<class Eq>
__global__ void k_primitive2d(int nxx, int nyy, int k, typename Eq::Params ep,
                               const double* U, double* pvar, double* sr, double* h,
                               double* smax) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= nxx * nyy) return;
    int i = m % nxx, j = m / nxx;
    Vec<Eq::N> q;
    for (int c = 0; c < Eq::N; ++c) q[c] = U[m * Eq::N + c];
    Vec<Eq::N> w = Eq::primitive(q, ep);
    for (int c = 0; c < Eq::N; ++c) pvar[m * Eq::N + c] = w[c];
    double sri = 0.0, hi = 0.0;
    Eq::roe_aux(q, w, sri, hi);
    sr[m] = sri; h[m] = hi;
    if (i >= k && i < nxx - k && j >= k && j < nyy - k)
        atomicMaxDouble(smax, Eq::max_speed(w, ep));
}

// X-face Roe eigensystem: face between (i,j) and (i+1,j), for i in [0,nxx-1), j in [0,nyy).
template<class Eq>
__global__ void k_eigen_x(int nxx, int nyy, typename Eq::Params ep,
                           const double* pvar, const double* sr, const double* h,
                           double* Leig, double* Reig) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (nxx - 1) * nyy;
    if (m >= total) return;
    int i = m % (nxx - 1), j = m / (nxx - 1);
    int idx0 = j * nxx + i, idx1 = j * nxx + (i + 1);
    Vec<Eq::N> wl, wr;
    for (int c = 0; c < Eq::N; ++c) { wl[c] = pvar[idx0 * Eq::N + c]; wr[c] = pvar[idx1 * Eq::N + c]; }
    Mat<Eq::N> L, R;
    Eq::roe_face_x(wl, wr, sr[idx0], sr[idx1], h[idx0], h[idx1], ep, L, R);
    int nn = Eq::N * Eq::N;
    store_mat(L, Leig + m * nn);
    store_mat(R, Reig + m * nn);
}

// Y-face Roe eigensystem: face between (i,j) and (i,j+1).
template<class Eq>
__global__ void k_eigen_y(int nxx, int nyy, typename Eq::Params ep,
                           const double* pvar, const double* sr, const double* h,
                           double* Leig, double* Reig) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nxx * (nyy - 1);
    if (m >= total) return;
    int i = m % nxx, j = m / nxx;
    int idx0 = j * nxx + i, idx1 = (j + 1) * nxx + i;
    Vec<Eq::N> wl, wr;
    for (int c = 0; c < Eq::N; ++c) { wl[c] = pvar[idx0 * Eq::N + c]; wr[c] = pvar[idx1 * Eq::N + c]; }
    Mat<Eq::N> L, R;
    Eq::roe_face_y(wl, wr, sr[idx0], sr[idx1], h[idx0], h[idx1], ep, L, R);
    int nn = Eq::N * Eq::N;
    store_mat(L, Leig + m * nn);
    store_mat(R, Reig + m * nn);
}

// Longitudinal x-recon: cell (i,j), 6-cell stencil along x, projected to characteristic
// space with L_x at face (i,j). Stores CHARACTERISTIC face values.
template<class Eq>
__global__ void k_recon_x(int nxx, int nyy, int s, int scheme, const double* U,
                           const double* Leig, const double* Reig,
                           double* uxl, double* uxr) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nxx * nyy;
    if (m >= total) return;
    int i = m % nxx, j = m / nxx;
    if (i < s || i >= nxx - s - 1) return;
    int eidx = j * (nxx - 1) + i;   // face index for eigensystem at (i,j)-(i+1,j)
    int nn = Eq::N * Eq::N;
    Mat<Eq::N> L = load_mat<Eq::N>(Leig + eidx * nn);
    Mat<Eq::N> R = load_mat<Eq::N>(Reig + eidx * nn);
    bool improved = (scheme == SHOCK_SCHEME_TENO5I);
    double vc[6][Eq::N];
    for (int t = 0; t < 6; ++t) {
        Vec<Eq::N> q;
        int si = j * nxx + (i - 2 + t);
        for (int c = 0; c < Eq::N; ++c) q[c] = U[si * Eq::N + c];
        Vec<Eq::N> p = L * q;
        for (int c = 0; c < Eq::N; ++c) vc[t][c] = p[c];
    }
    // ponytail: back-transform to conservative in recon, project locally in flux to restore 5th order consistency
    Vec<Eq::N> lo, hi;
    for (int c = 0; c < Eq::N; ++c) {
        double st[6] = {vc[0][c], vc[1][c], vc[2][c], vc[3][c], vc[4][c], vc[5][c]};
        double o0, o1;
        recon::teno5(st, o0, o1, improved);
        lo[c] = o0;
        hi[c] = o1;
    }
    Vec<Eq::N> cl = R * lo, cr = R * hi;
    for (int c = 0; c < Eq::N; ++c) {
        uxl[m * Eq::N + c] = cl[c];
        uxr[m * Eq::N + c] = cr[c];
    }
}

// Longitudinal y-recon (symmetric to k_recon_x).
template<class Eq>
__global__ void k_recon_y(int nxx, int nyy, int s, int scheme, const double* U,
                           const double* Leig, const double* Reig,
                           double* uyl, double* uyr) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nxx * nyy;
    if (m >= total) return;
    int i = m % nxx, j = m / nxx;
    if (j < s || j >= nyy - s - 1) return;
    int eidx = j * nxx + i;   // face index for eigensystem at (i,j)-(i,j+1)
    int nn = Eq::N * Eq::N;
    Mat<Eq::N> L = load_mat<Eq::N>(Leig + eidx * nn);
    Mat<Eq::N> R = load_mat<Eq::N>(Reig + eidx * nn);
    bool improved = (scheme == SHOCK_SCHEME_TENO5I);
    double vc[6][Eq::N];
    for (int t = 0; t < 6; ++t) {
        Vec<Eq::N> q;
        int si = (j - 2 + t) * nxx + i;
        for (int c = 0; c < Eq::N; ++c) q[c] = U[si * Eq::N + c];
        Vec<Eq::N> p = L * q;
        for (int c = 0; c < Eq::N; ++c) vc[t][c] = p[c];
    }
    // ponytail: back-transform to conservative in recon, project locally in flux to restore 5th order consistency
    Vec<Eq::N> lo, hi;
    for (int c = 0; c < Eq::N; ++c) {
        double st[6] = {vc[0][c], vc[1][c], vc[2][c], vc[3][c], vc[4][c], vc[5][c]};
        double o0, o1;
        recon::teno5(st, o0, o1, improved);
        lo[c] = o0;
        hi[c] = o1;
    }
    Vec<Eq::N> cl = R * lo, cr = R * hi;
    for (int c = 0; c < Eq::N; ++c) {
        uyl[m * Eq::N + c] = cl[c];
        uyr[m * Eq::N + c] = cr[c];
    }
}

// Fused transverse recon + back-transform + Rusanov flux for x-faces.
template<class Eq>
__global__ void k_flux_x(int nxx, int nyy, int k, typename Eq::Params ep,
                          const double* uxl, const double* uxr,
                          const double* Leig, const double* Reig, double* fx) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (nxx - 1) * nyy;
    if (m >= total) return;
    int i = m % (nxx - 1), j = m / (nxx - 1);
    if (i < k - 1 || i >= nxx - k || j < k - 1 || j >= nyy - k) return;
    int eidx = m;  // eigensystem stored at face index m
    int nn = Eq::N * Eq::N;
    Mat<Eq::N> L = load_mat<Eq::N>(Leig + eidx * nn);
    Mat<Eq::N> R = load_mat<Eq::N>(Reig + eidx * nn);

    // Gather 5 conservative face values along y (j-2 .. j+2) and project locally to characteristic space.
    double stl[Eq::N][5], str[Eq::N][5];
    for (int t = 0; t < 5; ++t) {
        int si = (j - 2 + t) * nxx + i;  // cell index of face-value storage at (i, j-2+t)
        Vec<Eq::N> ql, qr;
        for (int c = 0; c < Eq::N; ++c) {
            ql[c] = uxl[si * Eq::N + c];
            qr[c] = uxr[si * Eq::N + c];
        }
        Vec<Eq::N> cl = L * ql;
        Vec<Eq::N> cr = L * qr;
        for (int c = 0; c < Eq::N; ++c) {
            stl[c][t] = cl[c];
            str[c][t] = cr[c];
        }
    }
    // Transverse recon per characteristic → 3 Gauss-point char values for l and r.
    double gpl[3][Eq::N], gpr[3][Eq::N];
    for (int c = 0; c < Eq::N; ++c) {
        double gl[3], gr[3];
        recon::teno5_face3(stl[c], gl);
        recon::teno5_face3(str[c], gr);
        for (int g = 0; g < 3; ++g) { gpl[g][c] = gl[g]; gpr[g][c] = gr[g]; }
    }
    // Back-transform + Rusanov per Gauss point, weighted sum.
    Vec<Eq::N> fsum; for (int c = 0; c < Eq::N; ++c) fsum[c] = 0.0;
    for (int g = 0; g < 3; ++g) {
        Vec<Eq::N> cl, cr, ql, qr;
        for (int c = 0; c < Eq::N; ++c) { cl[c] = gpl[g][c]; cr[c] = gpr[g][c]; }
        ql = R * cl; qr = R * cr;   // characteristic → conservative
        Vec<Eq::N> wl = Eq::primitive(ql, ep), wr = Eq::primitive(qr, ep);
        Vec<Eq::N> fl = Eq::flux(ql, wl, ep), fr = Eq::flux(qr, wr, ep);
        Vec<Eq::N> a = Eq::max_local_wave_speed(wl, wr, ep, 1);
        Vec<Eq::N> fg = rusanov_flux(ql, qr, fl, fr, L, R, a);
        for (int c = 0; c < Eq::N; ++c) fsum[c] += GW3[g] * fg[c];
    }
    for (int c = 0; c < Eq::N; ++c) fx[m * Eq::N + c] = fsum[c];
}

// Fused transverse recon + Rusanov flux for y-faces (symmetric to k_flux_x).
template<class Eq>
__global__ void k_flux_y(int nxx, int nyy, int k, typename Eq::Params ep,
                          const double* uyl, const double* uyr,
                          const double* Leig, const double* Reig, double* fy) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nxx * (nyy - 1);
    if (m >= total) return;
    int i = m % nxx, j = m / nxx;
    if (i < k - 1 || i >= nxx - k || j < k - 1 || j >= nyy - k) return;
    int eidx = m;
    int nn = Eq::N * Eq::N;
    Mat<Eq::N> L = load_mat<Eq::N>(Leig + eidx * nn);
    Mat<Eq::N> R = load_mat<Eq::N>(Reig + eidx * nn);

    // Gather 5 conservative face values along x (i-2 .. i+2) and project locally to characteristic space.
    double stl[Eq::N][5], str[Eq::N][5];
    for (int t = 0; t < 5; ++t) {
        int si = j * nxx + (i - 2 + t);
        Vec<Eq::N> ql, qr;
        for (int c = 0; c < Eq::N; ++c) {
            ql[c] = uyl[si * Eq::N + c];
            qr[c] = uyr[si * Eq::N + c];
        }
        Vec<Eq::N> cl = L * ql;
        Vec<Eq::N> cr = L * qr;
        for (int c = 0; c < Eq::N; ++c) {
            stl[c][t] = cl[c];
            str[c][t] = cr[c];
        }
    }
    double gpl[3][Eq::N], gpr[3][Eq::N];
    for (int c = 0; c < Eq::N; ++c) {
        double gl[3], gr[3];
        recon::teno5_face3(stl[c], gl);
        recon::teno5_face3(str[c], gr);
        for (int g = 0; g < 3; ++g) { gpl[g][c] = gl[g]; gpr[g][c] = gr[g]; }
    }
    Vec<Eq::N> fsum; for (int c = 0; c < Eq::N; ++c) fsum[c] = 0.0;
    for (int g = 0; g < 3; ++g) {
        Vec<Eq::N> cl, cr, ql, qr;
        for (int c = 0; c < Eq::N; ++c) { cl[c] = gpl[g][c]; cr[c] = gpr[g][c]; }
        ql = R * cl; qr = R * cr;
        Vec<Eq::N> wl = Eq::primitive(ql, ep), wr = Eq::primitive(qr, ep);
        Vec<Eq::N> gl = Eq::flux_y(ql, wl, ep), gr = Eq::flux_y(qr, wr, ep);
        Vec<Eq::N> a = Eq::max_local_wave_speed(wl, wr, ep, 2);
        Vec<Eq::N> fg = rusanov_flux(ql, qr, gl, gr, L, R, a);
        for (int c = 0; c < Eq::N; ++c) fsum[c] += GW3[g] * fg[c];
    }
    for (int c = 0; c < Eq::N; ++c) fy[m * Eq::N + c] = fsum[c];
}

template<class Eq>
__global__ void k_div2d(int nxx, int nyy, int k, double dx, double dy,
                         const double* fx, const double* fy, double* rhsu) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= nxx * nyy) return;
    int i = m % nxx, j = m / nxx;
    if (i < k || i >= nxx - k || j < k || j >= nyy - k) return;
    // fx face index = j*(nxx-1)+i, fy face index = j*nxx+i
    int fxi  = j * (nxx - 1) + i;      // right x-face of cell (i,j)
    int fxim = j * (nxx - 1) + (i-1);  // left x-face
    int fyj  = j * nxx + i;            // top y-face of cell (i,j)
    int fyjm = (j-1) * nxx + i;        // bottom y-face
    for (int c = 0; c < Eq::N; ++c)
        rhsu[m * Eq::N + c] = (fx[fxim * Eq::N + c] - fx[fxi * Eq::N + c]) / dx
                            + (fy[fyjm * Eq::N + c] - fy[fyj * Eq::N + c]) / dy;
}

template<class Eq>
__global__ void k_rk2d(int nxx, int nyy, int k, int stage, double dt,
                        const double* U0, const double* rhsu, double* U) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= nxx * nyy) return;
    int i = m % nxx, j = m / nxx;
    if (i < k || i >= nxx - k || j < k || j >= nyy - k) return;
    for (int c = 0; c < Eq::N; ++c) {
        double u0 = U0[m * Eq::N + c], qn = U[m * Eq::N + c], r = rhsu[m * Eq::N + c], un;
        if (stage == 1)      un = u0 + dt * r;
        else if (stage == 2) un = 0.75 * u0 + 0.25 * (qn + dt * r);
        else                 un = (u0 + 2.0 * (qn + dt * r)) / 3.0;
        U[m * Eq::N + c] = un;
    }
}

template<class Eq>
struct SolverTpl2D {
    static constexpr int N = Eq::N;
    ShockConfig cfg;
    typename Eq::Params ep;
    int nx, ny, nxx, nyy, k = 6, s = 2;
    double dx, dy, xl, xr, yb, yt;
    double t = 0.0;

    double *d_U = nullptr, *d_U0 = nullptr, *d_rhsu = nullptr;
    double *d_pvar = nullptr, *d_sr = nullptr, *d_h = nullptr;
    double *d_Lex = nullptr, *d_Rex = nullptr;   // x-face eigensystems
    double *d_Ley = nullptr, *d_Rey = nullptr;   // y-face eigensystems
    double *d_uxl = nullptr, *d_uxr = nullptr;   // characteristic x-face values
    double *d_uyl = nullptr, *d_uyr = nullptr;   // characteristic y-face values
    double *d_fx = nullptr, *d_fy = nullptr;
    double *d_smax = nullptr;

    double *h_x = nullptr, *h_y = nullptr;
    double *h_exact = nullptr;   // exact component-0 (rho), size nxx*nyy

    int n_cells()   const { return nxx * nyy; }
    int n_xfaces()  const { return (nxx - 1) * nyy; }
    int n_yfaces()  const { return nxx * (nyy - 1); }

    int setup() {
        nx = cfg.nx; ny = cfg.ny; k = 6; s = 2;
        nxx = nx + 2 * k; nyy = ny + 2 * k;
        xl = cfg.xl; xr = cfg.xr; yb = cfg.yb; yt = cfg.yt;
        dx = (xr - xl) / nx; dy = (yt - yb) / ny;
        t = 0.0;
        int NN = N * N;
        auto A = [&](int cnt) { return cnt * sizeof(double); };
        int nc = n_cells();
        CHECK(cudaMalloc(&d_U,    A(nc * N)));
        CHECK(cudaMalloc(&d_U0,   A(nc * N)));
        CHECK(cudaMalloc(&d_rhsu, A(nc * N)));
        CHECK(cudaMalloc(&d_pvar, A(nc * N)));
        CHECK(cudaMalloc(&d_sr,   A(nc)));
        CHECK(cudaMalloc(&d_h,    A(nc)));
        CHECK(cudaMalloc(&d_Lex,  A(n_xfaces() * NN)));
        CHECK(cudaMalloc(&d_Rex,  A(n_xfaces() * NN)));
        CHECK(cudaMalloc(&d_Ley,  A(n_yfaces() * NN)));
        CHECK(cudaMalloc(&d_Rey,  A(n_yfaces() * NN)));
        CHECK(cudaMalloc(&d_uxl,  A(nc * N)));
        CHECK(cudaMalloc(&d_uxr,  A(nc * N)));
        CHECK(cudaMalloc(&d_uyl,  A(nc * N)));
        CHECK(cudaMalloc(&d_uyr,  A(nc * N)));
        CHECK(cudaMalloc(&d_fx,   A(n_xfaces() * N)));
        CHECK(cudaMalloc(&d_fy,   A(n_yfaces() * N)));
        CHECK(cudaMalloc(&d_smax, A(1)));
        cudaMemset(d_U, 0, A(nc * N));
        h_x = (double*)malloc(A(nxx));
        h_y = (double*)malloc(A(nyy));
        h_exact = (double*)calloc(nc, sizeof(double));
        for (int i = 0; i < nxx; ++i) h_x[i] = ((double)i - (double)k + 0.5) * dx + xl;
        for (int j = 0; j < nyy; ++j) h_y[j] = ((double)j - (double)k + 0.5) * dy + yb;
        return err_msg().empty() ? 0 : 1;
    }

    ~SolverTpl2D() {
        cudaFree(d_U); cudaFree(d_U0); cudaFree(d_rhsu); cudaFree(d_pvar);
        cudaFree(d_sr); cudaFree(d_h); cudaFree(d_Lex); cudaFree(d_Rex);
        cudaFree(d_Ley); cudaFree(d_Rey); cudaFree(d_uxl); cudaFree(d_uxr);
        cudaFree(d_uyl); cudaFree(d_uyr); cudaFree(d_fx); cudaFree(d_fy);
        cudaFree(d_smax); free(h_x); free(h_y); free(h_exact);
    }

    void apply_bc() {
        int per = (cfg.bc == SHOCK_BC_PERIODIC) ? 1 : 0;
        k_bc2d_x<Eq><<<grid1(2*k*nyy), BLK>>>(nxx, nyy, nx, k, per, d_U);
        k_bc2d_y<Eq><<<grid1(nxx*2*k), BLK>>>(nxx, nyy, ny, k, per, d_U);
    }

    void eval_rhs() {
        int nc = n_cells();
        CHECK(cudaMemset(d_smax, 0, sizeof(double)));
        apply_bc();
        k_primitive2d<Eq><<<grid1(nc), BLK>>>(nxx, nyy, k, ep, d_U, d_pvar, d_sr, d_h, d_smax);
        k_eigen_x  <Eq><<<grid1(n_xfaces()), BLK>>>(nxx, nyy, ep, d_pvar, d_sr, d_h, d_Lex, d_Rex);
        k_eigen_y  <Eq><<<grid1(n_yfaces()), BLK>>>(nxx, nyy, ep, d_pvar, d_sr, d_h, d_Ley, d_Rey);
        k_recon_x  <Eq><<<grid1(nc), BLK>>>(nxx, nyy, s, cfg.scheme, d_U, d_Lex, d_Rex, d_uxl, d_uxr);
        k_recon_y  <Eq><<<grid1(nc), BLK>>>(nxx, nyy, s, cfg.scheme, d_U, d_Ley, d_Rey, d_uyl, d_uyr);
        k_flux_x   <Eq><<<grid1(n_xfaces()), BLK>>>(nxx, nyy, k, ep, d_uxl, d_uxr, d_Lex, d_Rex, d_fx);
        k_flux_y   <Eq><<<grid1(n_yfaces()), BLK>>>(nxx, nyy, k, ep, d_uyl, d_uyr, d_Ley, d_Rey, d_fy);
        k_div2d    <Eq><<<grid1(nc), BLK>>>(nxx, nyy, k, dx, dy, d_fx, d_fy, d_rhsu);
    }

    int init() {
        int problem = cfg.problem;
        int nc = n_cells();
        std::vector<double> U(nc * N, 0.0);
        for (int j = 0; j < nyy; ++j) {
            for (int i = 0; i < nxx; ++i) {
                Vec<N> q; for (int c = 0; c < N; ++c) q[c] = 0.0;
                if (Eq::smooth_ic(problem)) {
                    // 9×9 tensor-product Gauss rule for the cell average.
                    for (int qx = 0; qx < NQ; ++qx)
                    for (int qy = 0; qy < NQ; ++qy) {
                        double x = h_x[i] + dx * GQ_X[qx] / 2.0;
                        double y = h_y[j] + dy * GQ_X[qy] / 2.0;
                        Vec<N> c = Eq::conservative(Eq::primitive_ic(problem, x, y, ep), ep);
                        double w = GQ_W[qx] * GQ_W[qy] / 4.0;
                        for (int c2 = 0; c2 < N; ++c2) q[c2] += w * c[c2];
                    }
                } else {
                    q = Eq::conservative(Eq::primitive_ic(problem, h_x[i], h_y[j], ep), ep);
                }
                int idx = j * nxx + i;
                for (int c = 0; c < N; ++c) U[idx * N + c] = q[c];
            }
        }
        CHECK(cudaMemcpy(d_U, U.data(), sizeof(double) * nc * N, cudaMemcpyHostToDevice));

        if (Eq::has_exact(problem)) {
            double tf = cfg.tmax;
            for (int j = k; j < nyy - k; ++j) {
                for (int i = k; i < nxx - k; ++i) {
                    Vec<N> q; for (int c = 0; c < N; ++c) q[c] = 0.0;
                    for (int qx = 0; qx < NQ; ++qx)
                    for (int qy = 0; qy < NQ; ++qy) {
                        double x = h_x[i] + dx * GQ_X[qx] / 2.0;
                        double y = h_y[j] + dy * GQ_X[qy] / 2.0;
                        Vec<N> c = Eq::conservative(Eq::exact_primitive(problem, x, y, tf, ep), ep);
                        double w = GQ_W[qx] * GQ_W[qy] / 4.0;
                        for (int c2 = 0; c2 < N; ++c2) q[c2] += w * c[c2];
                    }
                    Vec<N> w = Eq::primitive(q, ep);
                    h_exact[j * nxx + i] = w[0];
                }
            }
        }
        t = 0.0;
        return 0;
    }

    double compute_dt() const {
        double smax = 0.0;
        CHECK(cudaMemcpy(&smax, d_smax, sizeof(double), cudaMemcpyDeviceToHost));
        if (smax <= 0.0) smax = 1e-14;
        double dt = cfg.cfl * fmin(dx, dy) / smax;
        if (t + dt > cfg.tmax) dt = cfg.tmax - t;
        return dt;
    }

    double get_dt() {
        eval_rhs();
        return compute_dt();
    }

    int do_step() {
        int nc = n_cells();
        eval_rhs();
        double dt = compute_dt();
        CHECK(cudaMemcpy(d_U0, d_U, sizeof(double) * nc * N, cudaMemcpyDeviceToDevice));
        k_rk2d<Eq><<<grid1(nc), BLK>>>(nxx, nyy, k, 1, dt, d_U0, d_rhsu, d_U);
        eval_rhs();
        k_rk2d<Eq><<<grid1(nc), BLK>>>(nxx, nyy, k, 2, dt, d_U0, d_rhsu, d_U);
        eval_rhs();
        k_rk2d<Eq><<<grid1(nc), BLK>>>(nxx, nyy, k, 3, dt, d_U0, d_rhsu, d_U);
        // Output invariant: refresh primitive from final state
        k_primitive2d<Eq><<<grid1(nc), BLK>>>(nxx, nyy, k, ep, d_U, d_pvar, d_sr, d_h, d_smax);
        t += dt;
        return (t >= cfg.tmax - 1e-12) ? 1 : 0;
    }

    void sync_out(std::vector<double>& pv) const {
        pv.assign(n_cells() * N, 0.0);
        CHECK(cudaMemcpy(pv.data(), d_pvar, sizeof(double) * n_cells() * N, cudaMemcpyDeviceToHost));
    }

    void state_2d(double* x, double* y, double* rho, double* ux, double* uy, double* p) const {
        std::vector<double> pv; sync_out(pv);
        for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            int gi = k + i, gj = k + j;
            int idx_out = j * nx + i;
            int idx_in  = gj * nxx + gi;
            if (x)   x[idx_out]   = h_x[gi];
            if (y)   y[idx_out]   = h_y[gj];
            if (rho) rho[idx_out] = pv[idx_in * N + 0];
            if (ux)  ux[idx_out]  = pv[idx_in * N + 1];
            if (uy)  uy[idx_out]  = pv[idx_in * N + 2];
            if (p)   p[idx_out]   = pv[idx_in * N + 3];
        }
    }

    double error() const {
        if (!Eq::has_exact(cfg.problem)) return -1.0;
        std::vector<double> pv; sync_out(pv);
        double e = 0.0;
        for (int j = k; j < nyy - k; ++j)
        for (int i = k; i < nxx - k; ++i) {
            int idx = j * nxx + i;
            e += fabs(pv[idx * N + 0] - h_exact[idx]);
        }
        return e / (nx * ny);
    }
};
