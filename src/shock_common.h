// shock_common.h — minimal fixed-size linear algebra, host+device safe.
// No Eigen: the kernels keep their own tiny types so they are GPU-safe and
// dependency-free. All functions are inline and usable from __device__ code.
#pragma once
#include <cmath>

// Compiler-agnostic host/device annotation.
#ifdef __CUDACC__
#define SHOCK_HD __host__ __device__
#else
#define SHOCK_HD
#endif

namespace shock {

// Fixed-size vector. No heap, trivially copyable -> usable in device memory.
template <int N>
struct Vec {
    double d[N];
    SHOCK_HD double  operator[](int i) const { return d[i]; }
    SHOCK_HD double& operator[](int i)       { return d[i]; }
};

template <int N>
SHOCK_HD Vec<N> operator+(const Vec<N>& a, const Vec<N>& b) {
    Vec<N> r;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
    return r;
}
template <int N>
SHOCK_HD Vec<N> operator-(const Vec<N>& a, const Vec<N>& b) {
    Vec<N> r;
    for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
    return r;
}
template <int N>
SHOCK_HD Vec<N> operator*(double s, const Vec<N>& a) {
    Vec<N> r;
    for (int i = 0; i < N; ++i) r.d[i] = s * a.d[i];
    return r;
}
template <int N>
SHOCK_HD Vec<N> operator*(const Vec<N>& a, double s) { return s * a; }

template <int N>
SHOCK_HD double dot(const Vec<N>& a, const Vec<N>& b) {
    double s = 0.0;
    for (int i = 0; i < N; ++i) s += a.d[i] * b.d[i];
    return s;
}

// Square matrices stored as rows; only mat-vec is needed for the eigensystems.
// Generic Mat<N> so the engine can template on the equation's component count;
// Mat3/Mat4 kept as aliases so existing code is unchanged.
template <int N>
struct Mat { Vec<N> row[N]; };

template <int N>
SHOCK_HD inline Vec<N> operator*(const Mat<N>& A, const Vec<N>& v) {
    Vec<N> r;
    for (int i = 0; i < N; ++i) r.d[i] = dot(A.row[i], v);
    return r;
}

using Mat3 = Mat<3>;
using Mat4 = Mat<4>;

// Pack/unpack a row-major Mat<N> to/from a flat double array (eigensystem buffers).
template <int N>
SHOCK_HD inline Mat<N> load_mat(const double* a) {
    Mat<N> M;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) M.row[r][c] = a[r * N + c];
    return M;
}
template <int N>
SHOCK_HD inline void store_mat(Mat<N> M, double* a) {
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) a[r * N + c] = M.row[r][c];
}

SHOCK_HD inline double fmax3(double a, double b, double c) { return fmax(a, fmax(b, c)); }

// Characteristic-wise Rusanov flux from precomputed physical fluxes fl/fr and a
// Roe-averaged eigensystem (L, R) with per-characteristic max wave speed a.
// The same formula serves every equation: at N=1 (scalar) L=R=I and it reduces
// to the scalar Rusanov flux. Centralized here so each policy need only supply
// flux() + max_local_wave_speed() + roe_face().
template <int N>
SHOCK_HD inline Vec<N> rusanov_flux(const Vec<N>& ql, const Vec<N>& qr,
                                    const Vec<N>& fl, const Vec<N>& fr,
                                    const Mat<N>& L, const Mat<N>& R, const Vec<N>& a) {
    Vec<N> ldq = L * (qr - ql);
    Vec<N> diss;
    for (int i = 0; i < N; ++i) diss[i] = a[i] * ldq[i];
    return 0.5 * (fl + fr) - R * diss;
}

} // namespace shock
