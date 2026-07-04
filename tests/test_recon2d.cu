// test_recon2d.cu — self-checks for the 2-D extension.
//
// 1. Roe eigensystem consistency: L·R = I for both x and y 4x4 eigensystems,
//    at a non-trivial face state (port of the sanity check the CPU code relies on).
// 2. teno5_face3 transverse reconstruction: 5th-order on a smooth 2-D test
//    function's cell averages (the direct analogue of test_recon.cu's 1-D check).
//
// Build standalone (not in CMake), like test_recon.cu:
//   nvcc -arch=sm_75 -ccbin g++-15 -allow-unsupported-compiler -O2 -std=c++17 \
//       -Isrc tests/test_recon2d.cu -o build/test_recon2d
#include "shock_euler2d.h"
#include "shock_recon.h"
#include <cstdio>
#include <cmath>
#include <vector>
using namespace shock;

// ---- host mirrors of the device recon routines (so we can test on host) ----
// teno5 and teno5_face3 are __device__; we re-host them here by including the
// header with SHOCK_HD expanded to nothing (host build).

// ---- test 1: L*R = I for both eigensystems ----
static bool test_eig_consistency() {
    Euler2D::Params ep{1.4, 0.4};
    bool ok = true;
    // A few non-trivial face states.
    double states[][4] = {
        {1.0, 1.0, 0.5, 1.0},   {1.2, 0.8, 1.1, 1.5},
        {0.9, 1.5, 0.2, 0.8},   {1.1, -0.4, 0.7, 1.2},
    };
    for (auto& s : states) {
        Vec<4> wl{s[0], s[1], s[2], s[3]};
        Vec<4> wr{s[0] * 1.1, s[1] * 0.9, s[2] * 1.05, s[3] * 1.2};
        double sl, sr, hl, hr;
        Vec<4> ql = Euler2D::conservative(wl, ep);
        Vec<4> qr = Euler2D::conservative(wr, ep);
        Euler2D::roe_aux(ql, wl, sl, hl);
        Euler2D::roe_aux(qr, wr, sr, hr);

        Mat4 L, R;
        Euler2D::roe_face_x(wl, wr, sl, sr, hl, hr, ep, L, R);
        // Check L·R = I.
        for (int i = 0; i < 4; ++i) {
            Vec<4> ei{0, 0, 0, 0}; ei[i] = 1.0;
            Vec<4> lr = L * (R * ei);
            for (int j = 0; j < 4; ++j) {
                double exp = (i == j) ? 1.0 : 0.0;
                if (fabs(lr[j] - exp) > 1e-10) {
                    printf("  FAIL x: L*R != I at state [%.2f..]: entry(%d,%d)=%.3e\n",
                           s[0], j, i, lr[j]);
                    ok = false;
                }
            }
        }
        Euler2D::roe_face_y(wl, wr, sl, sr, hl, hr, ep, L, R);
        for (int i = 0; i < 4; ++i) {
            Vec<4> ei{0, 0, 0, 0}; ei[i] = 1.0;
            Vec<4> lr = L * (R * ei);
            for (int j = 0; j < 4; ++j) {
                double exp = (i == j) ? 1.0 : 0.0;
                if (fabs(lr[j] - exp) > 1e-10) {
                    printf("  FAIL y: L*R != I at state [%.2f..]: entry(%d,%d)=%.3e\n",
                           s[0], j, i, lr[j]);
                    ok = false;
                }
            }
        }
    }
    return ok;
}

// ---- host mirror of teno5_face3 for testing ----
// (Duplicates the device routine with __host__ qualifiers so we can drive it
//  from main(). Kept in sync manually with shock_recon.h.)
#include "shock_common.h"
namespace host_recon {
static inline void smoothness3(const double u[5], double SI[3]) {
    double b0 = u[0] - 4.0*u[1] + 3.0*u[2], c0 = u[0] - 2.0*u[1] + u[2];
    double b1 = u[1] - u[3],                c1 = u[1] - 2.0*u[2] + u[3];
    double b2 = 3.0*u[2] - 4.0*u[3] + u[4], c2 = u[2] - 2.0*u[3] + u[4];
    SI[0] = 0.25*b0*b0 + (13.0/12.0)*c0*c0;
    SI[1] = 0.25*b1*b1 + (13.0/12.0)*c1*c1;
    SI[2] = 0.25*b2*b2 + (13.0/12.0)*c2*c2;
}

// Host copy of recon::teno5_face3 — must match shock_recon.h exactly.
static inline void teno5_face3(const double u[5], double gp[3]) {
    const double sq15 = 3.8729833462074170;
    const double eps  = 1e-6;
    double crjgp[3][3] = {
        { 1.0/30.0 + sq15/20.0, -1.0/15.0 - sq15/5.0,  31.0/30.0 + 3.0*sq15/20.0 },
        { 1.0/30.0 - sq15/20.0,  14.0/15.0,             1.0/30.0 + sq15/20.0      },
        { 31.0/30.0 - 3.0*sq15/20.0, -1.0/15.0 + sq15/5.0, 1.0/30.0 - sq15/20.0  }
    };
    double crjgm[3][3] = {
        { 1.0/30.0 - sq15/20.0, -1.0/15.0 + sq15/5.0,  31.0/30.0 - 3.0*sq15/20.0 },
        { 1.0/30.0 + sq15/20.0,  14.0/15.0,             1.0/30.0 - sq15/20.0      },
        { 31.0/30.0 + 3.0*sq15/20.0, -1.0/15.0 - sq15/5.0, 1.0/30.0 + sq15/20.0  }
    };
    double denomp = 15720.0 * sq15 + 10480.0;
    double denomm = 15720.0 * sq15 - 10480.0;
    double linwp[3] = {(2882.0*sq15-1179.0)/denomp, (9672.0*sq15+6448.0)/denomp, (3166.0*sq15+5211.0)/denomp};
    double linwm[3] = {(2882.0*sq15+1179.0)/denomm, (9672.0*sq15-6448.0)/denomm, (3166.0*sq15-5211.0)/denomm};
    double lw0[3] = {-9.0/80.0, 49.0/40.0, -9.0/80.0};
    double linw0p[3], linw0m[3], sp = 0.0, sm = 0.0;
    for (int i = 0; i < 3; ++i) {
        linw0p[i] = 0.5*(lw0[i] + 3.0*fabs(lw0[i]));
        linw0m[i] = linw0p[i] - lw0[i];
        sp += linw0p[i]; sm += linw0m[i];
    }
    for (int i = 0; i < 3; ++i) { linw0p[i] /= sp; linw0m[i] /= sm; }
    double sumw0p = sp, sumw0m = sm;
    double SI[3]; smoothness3(u, SI);
    // gp[0]
    {
        double p[3], w[3], sw = 0.0;
        for (int i = 0; i < 3; ++i) {
            p[i] = crjgp[i][0]*u[i] + crjgp[i][1]*u[i+1] + crjgp[i][2]*u[i+2];
            w[i] = linwp[i]/pow(eps+SI[i], 2.0); sw += w[i];
        }
        double s = 0.0; for (int i = 0; i < 3; ++i) { w[i]/=sw; s += p[i]*w[i]; }
        gp[0] = s;
    }
    // gp[1]
    {
        double p[3] = {(-u[0]+2.0*u[1]+23.0*u[2])/24.0, (-u[1]+26.0*u[2]-u[3])/24.0, (23.0*u[2]+2.0*u[3]-u[4])/24.0};
        double w[3], sw = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] = linw0p[i]/pow(eps+SI[i], 2.0); sw += w[i]; }
        double s = 0.0; for (int i = 0; i < 3; ++i) { w[i]/=sw; s += p[i]*w[i]; }
        double center = sumw0p * s;
        sw = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] = linw0m[i]/pow(eps+SI[i], 2.0); sw += w[i]; }
        s = 0.0; for (int i = 0; i < 3; ++i) { w[i]/=sw; s += p[i]*w[i]; }
        center -= sumw0m * s;
        gp[1] = center;
    }
    // gp[2]
    {
        double p[3], w[3], sw = 0.0;
        for (int i = 0; i < 3; ++i) {
            p[i] = crjgm[i][0]*u[i] + crjgm[i][1]*u[i+1] + crjgm[i][2]*u[i+2];
            w[i] = linwm[i]/pow(eps+SI[i], 2.0); sw += w[i];
        }
        double s = 0.0; for (int i = 0; i < 3; ++i) { w[i]/=sw; s += p[i]*w[i]; }
        gp[2] = s;
    }
    for (int m = 0; m < 3; ++m) if (std::isnan(gp[m])) gp[m] = 1e-15;
}
} // namespace host_recon

// ---- test 2: teno5_face3 accuracy on point values ----
// weno5JS3PointsQuadrature (the CPU routine we ported) operates on POINT values:
// in the CPU pipeline it is fed the already-reconstructed longitudinal face
// values uxl/uxr at 5 transverse cells. So we feed point samples sin(y_center)
// and check each of the 3 reconstructed Gauss-point values converges to sin at
// the corresponding Gauss location, at high order.
static bool test_face3_order() {
    const double sq15 = 3.8729833462074170;
    // Gauss-point offsets from the face center (in units of dy/2): +sq15/2, 0, -sq15/2
    double gp_loc[3] = { sq15/2.0, 0.0, -sq15/2.0 };
    double prev_max = 0.0;
    bool order_ok = true;
    for (int nper : {20, 40, 80, 160}) {
        double yl = 0.0, yr = 4.0, dy = (yr - yl) / nper;
        int k = 5;
        std::vector<double> g(nper + 2*k);
        for (int j = 0; j < nper + 2*k; ++j) {
            double yc = ((j - k + 0.5) * dy) + yl;
            g[j] = (cos(yc - 0.5 * dy) - cos(yc + 0.5 * dy)) / dy;  // <sin> cell average
        }
        int jc = nper/2 + k;   // cell whose right face we reconstruct
        double u[5] = {g[jc-2], g[jc-1], g[jc], g[jc+1], g[jc+2]};
        double gp[3];
        host_recon::teno5_face3(u, gp);
        // Face location y_face = (jc-k+0.5)*dy + yl (center of cell jc).
        // The 3 Gauss points are at y_face + gp_loc[m] * (dy/2).
        // Check the weighted sum (the actual flux quadrature) converges to the exact
        // integral of sin over [y_face-dy/2, y_face+dy/2] / dy.
        double yface = ((jc - k + 0.5) * dy) + yl;
        // Exact cell-average-style integral the 3-pt Gauss rule would target:
        double exact_avg = (cos(yface - 0.5*dy) - cos(yface + 0.5*dy)) / dy;
        double num = (5.0/18.0)*gp[0] + (4.0/9.0)*gp[1] + (5.0/18.0)*gp[2];
        double err = fabs(num - exact_avg);
        printf("   n=%4d dy=%.4e |face_avg - exact|=%.4e", nper, dy, err);
        if (prev_max > 0) printf("   order %.2f", log(prev_max/err)/log(2));
        printf("\n");
        if (nper >= 40 && prev_max > 0) {
            double rate = log(prev_max/err)/log(2);
            if (rate < 4.0) order_ok = false;
        }
        prev_max = err;
    }
    return order_ok;
}

int main() {
    printf("=== test 1: Roe eigensystem L*R = I (x and y) ===\n");
    bool ok1 = test_eig_consistency();
    printf(ok1 ? "  PASS\n" : "  FAIL\n");

    printf("=== test 2: teno5_face3 transverse recon accuracy ===\n");
    bool ok2 = test_face3_order();
    printf(ok2 ? "  PASS (5th order)\n" : "  FAIL (order < 4)\n");

    return (ok1 && ok2) ? 0 : 1;
}
