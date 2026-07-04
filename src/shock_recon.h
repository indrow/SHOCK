// shock_recon.h — Lagrange/WENO/TENO reconstruction, device-only.
// This header is the single extension point for new reconstruction schemes:
// add a function here and wire a SCHEME_* enum in shock_engine.cu.
//
// Only the schemes actually used by the solvers are kept (teno5/teno5i face
// reconstruction); unused experimental WENO variants are intentionally absent.
#pragma once
#include "shock_common.h"

namespace shock { namespace recon {

// Classical WENO5 smoothness indicators from a 5-point stencil u[0..4].
__device__ inline void smoothness(const double u[5], double SI[3]) {
    const double k = 13.0 / 12.0;
    double c0 = u[2] - 2.0 * u[3] + u[4], b0 = 3.0 * u[2] - 4.0 * u[3] + u[4];
    double c1 = u[1] - 2.0 * u[2] + u[3], b1 = u[1] - u[3];
    double c2 = u[0] - 2.0 * u[1] + u[2], b2 = u[0] - 4.0 * u[1] + 3.0 * u[2];
    b0 *= 0.5; b1 *= 0.5; b2 *= 0.5;
    SI[0] = b0 * b0 + k * c0 * c0;
    SI[1] = b1 * b1 + k * c1 * c1;
    SI[2] = b2 * b2 + k * c2 * c2;
}

// Full-stencil (5-point) smoothness used by TENO's tau.
__device__ inline double fullpoints(const double u[5]) {
    double b = u[4] * (6908.0*u[4] - 51001.0*u[3] + 67923.0*u[2] - 38947.0*u[1] + 8209.0*u[0])
             + u[3] * (104963.0*u[3] - 299076.0*u[2] + 179098.0*u[1] - 38947.0*u[0])
             + u[2] * (231153.0*u[2] - 299076.0*u[1] + 67923.0*u[0])
             + u[1] * (104963.0*u[1] - 51001.0*u[0])
             + 6908.0 * u[0] * u[0];
    return b / 5040.0;
}

// TENO-5 face reconstruction from a 6-point stencil u[0..5].
// Outputs o0 = left face value, o1 = right face value (both in the same
// variable as the stencil). improved=true selects TENO5-i (tau = max SI),
// false selects TENO5 (tau from the full-stencil smoothness). One function,
// because the two differ only in how tau is formed.
__device__ inline void teno5(const double u[6], double& o0, double& o1, bool improved) {
    const double epsz = 1e-40, ct = 5e-4;
    const double dkm[3] = {0.3, 0.6, 0.1};
    const double dkp[3] = {0.1, 0.6, 0.3};

    double SI[3];
    // ---- left face value o0 (stencil u[0..4]) ----
    smoothness(u, SI);
    double tauL = improved ? fmax3(SI[0], SI[1], SI[2])
                           : fabs(fullpoints(u) - (SI[0] + SI[2] + 4.0 * SI[1]) / 6.0);
    double wL[3], sL = 0.0;
    for (int i = 0; i < 3; ++i) { wL[i] = pow(1.0 + tauL / (SI[i] + epsz), 6.0); sL += wL[i]; }
    double sigL[3];
    for (int i = 0; i < 3; ++i) { wL[i] /= sL; sigL[i] = wL[i] < ct ? 0.0 : 1.0; }
    double pL[3] = {
        (1.0/3.0)*u[2] + (5.0/6.0)*u[3] - (1.0/6.0)*u[4],
       -(1.0/6.0)*u[1] + (5.0/6.0)*u[2] + (1.0/3.0)*u[3],
        (1.0/3.0)*u[0] - (7.0/6.0)*u[1] + (11.0/6.0)*u[2]
    };
    double fwL = 0.0, fvL = 0.0;
    for (int i = 0; i < 3; ++i) { double c = sigL[i] * dkm[i]; fwL += c; fvL += pL[i] * c; }
    o0 = fvL / fwL;

    // ---- right face value o1 (stencil u[1..5]) ----
    smoothness(u + 1, SI);
    double tauR = improved ? fmax3(SI[0], SI[1], SI[2])
                           : fabs(fullpoints(u + 1) - (SI[0] + SI[2] + 4.0 * SI[1]) / 6.0);
    double wR[3], sR = 0.0;
    for (int i = 0; i < 3; ++i) { wR[i] = pow(1.0 + tauR / (SI[i] + epsz), 6.0); sR += wR[i]; }
    double sigR[3];
    for (int i = 0; i < 3; ++i) { wR[i] /= sR; sigR[i] = wR[i] < ct ? 0.0 : 1.0; }
    double pR[3] = {
        (11.0/6.0)*u[3] - (7.0/6.0)*u[4] + (1.0/3.0)*u[5],
        (1.0/3.0)*u[2] + (5.0/6.0)*u[3] - (1.0/6.0)*u[4],
       -(1.0/6.0)*u[1] + (5.0/6.0)*u[2] + (1.0/3.0)*u[3]
    };
    double fwR = 0.0, fvR = 0.0;
    for (int i = 0; i < 3; ++i) { double c = sigR[i] * dkp[i]; fwR += c; fvR += pR[i] * c; }
    o1 = fvR / fwR;

    if (isnan(o0)) o0 = 1e-15;
    if (isnan(o1)) o1 = 1e-15;
}

// ---- transverse 3-point Gauss quadrature face reconstruction (2-D accuracy piece) ----
//
// The 2-D unsplit flux needs the *face* state at 3 transverse Gauss points, not just the
// cell-centered face value. This is the second recon pass: from a 5-point stencil of
// already-reconstructed face values along the transverse direction, produce the 3
// Gauss-point values (gp[0..2]) at that face. A direct port of the CPU reference's
// weno5JS3PointsQuadrature (Schemes_Lagrange.cpp) — WENO5-JS smoothness + the
// crjgp3L/crjgm3L/linw*_3L coefficient tables. Together with longitudinal teno5 this
// yields the full 5th-order 2-D reconstruction.
//
// Input u[0..4] = 5 transverse face values centered on the face's transverse index.
// Output gp[0..2] = reconstructed face state at the 3 Gauss points (+sq15/2, 0, -sq15/2),
// to be summed by the caller with Gauss weights 5/9, 8/9, 5/9.
//
// Mapping to the reference (Schemes_Lagrange.cpp:1171):
//   gp[0] = out(0)  "+" Gauss point : each candidate poly_i = crjgp3L.col(i) . u[i:i+3]
//   gp[1] = out(1)  center point   : center polys (the 24ths), linw0p sum minus linw0m sum
//   gp[2] = out(2)  "-" Gauss point: each candidate poly_i = crjgm3L.col(i) . u[i:i+3]
__device__ inline void teno5_face3(const double u[5], double gp[3]) {
    const double sq15 = 3.8729833462074170;     // sqrt(15)
    const double eps  = 1e-6;

    // crjgp3L / crjgm3L: rows = 3 candidate stencils (segments u[0:3], u[1:4], u[2:5]),
    // cols = the 3 coefficients to dot with that segment. Indexed [stencil][coef].
    // (In the CPU these are 3x3 matrices stored column-major; crjg[i][k] = crjg3L(k,i).)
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
    // Ideal linear weights (linwp_3L / linwm_3L).
    double denomp = 15720.0 * sq15 + 10480.0;
    double denomm = 15720.0 * sq15 - 10480.0;
    double linwp[3] = {
        (2882.0*sq15 - 1179.0) / denomp,
        (9672.0*sq15 + 6448.0) / denomp,
        (3166.0*sq15 + 5211.0) / denomp
    };
    double linwm[3] = {
        (2882.0*sq15 + 1179.0) / denomm,
        (9672.0*sq15 - 6448.0) / denomm,
        (3166.0*sq15 - 5211.0) / denomm
    };
    // Center-point ideal weights and their positive/negative split (linw0p_3L / linw0m_3L).
    double lw0[3] = {-9.0/80.0, 49.0/40.0, -9.0/80.0};
    double linw0p[3], linw0m[3];
    double sp = 0.0, sm = 0.0;
    for (int i = 0; i < 3; ++i) {
        linw0p[i] = 0.5 * (lw0[i] + 3.0 * fabs(lw0[i]));
        linw0m[i] = linw0p[i] - lw0[i];
        sp += linw0p[i]; sm += linw0m[i];
    }
    for (int i = 0; i < 3; ++i) { linw0p[i] /= sp; linw0m[i] /= sm; }
    double sumw0p = sp, sumw0m = sm;

    // Smoothness indicators (smoothnessMeasure3L): one per candidate stencil.
    double SI[3];
    {
        double b0 = u[0] - 4.0 * u[1] + 3.0 * u[2];
        double c0 = u[0] - 2.0 * u[1] + u[2];
        double b1 = u[1] - u[3];
        double c1 = u[1] - 2.0 * u[2] + u[3];
        double b2 = 3.0 * u[2] - 4.0 * u[3] + u[4];
        double c2 = u[2] - 2.0 * u[3] + u[4];
        SI[0] = 0.25 * b0 * b0 + (13.0/12.0) * c0 * c0;
        SI[1] = 0.25 * b1 * b1 + (13.0/12.0) * c1 * c1;
        SI[2] = 0.25 * b2 * b2 + (13.0/12.0) * c2 * c2;
    }

    // gp[0]: "+" Gauss point. Candidate poly_i = crjgp3L.col(i) . u[i:i+3].
    {
        double p[3], w[3], sw = 0.0;
        for (int i = 0; i < 3; ++i) {
            p[i] = crjgp[i][0]*u[i] + crjgp[i][1]*u[i+1] + crjgp[i][2]*u[i+2];
            w[i] = linwp[i] / pow(eps + SI[i], 2.0); sw += w[i];
        }
        double s = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] /= sw; s += p[i] * w[i]; }
        gp[0] = s;
    }
    // gp[1]: center Gauss point. Center polys + (linw0p sum) - (linw0m sum).
    {
        double p[3] = {
            (-u[0] + 2.0*u[1] + 23.0*u[2]) / 24.0,
            (-u[1] + 26.0*u[2] - u[3])      / 24.0,
            ( 23.0*u[2] + 2.0*u[3] - u[4])  / 24.0
        };
        double w[3], sw = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] = linw0p[i] / pow(eps + SI[i], 2.0); sw += w[i]; }
        double s = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] /= sw; s += p[i] * w[i]; }
        double center = sumw0p * s;
        sw = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] = linw0m[i] / pow(eps + SI[i], 2.0); sw += w[i]; }
        s = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] /= sw; s += p[i] * w[i]; }
        center -= sumw0m * s;
        gp[1] = center;
    }
    // gp[2]: "-" Gauss point. Candidate poly_i = crjgm3L.col(i) . u[i:i+3].
    {
        double p[3], w[3], sw = 0.0;
        for (int i = 0; i < 3; ++i) {
            p[i] = crjgm[i][0]*u[i] + crjgm[i][1]*u[i+1] + crjgm[i][2]*u[i+2];
            w[i] = linwm[i] / pow(eps + SI[i], 2.0); sw += w[i];
        }
        double s = 0.0;
        for (int i = 0; i < 3; ++i) { w[i] /= sw; s += p[i] * w[i]; }
        gp[2] = s;
    }

    for (int m = 0; m < 3; ++m) if (isnan(gp[m])) gp[m] = 1e-15;
}

}} // namespace shock::recon
