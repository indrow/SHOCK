// shock_euler1d.h — 1-D compressible Euler equations as an equation policy.
//
// One of the pluggable equations behind the generic engine (shock_engine.cu).
// The policy exposes a uniform interface (N, Params, primitive/conservative/
// flux/max_speed/roe_face/rusanov + host IC helpers) so the engine is written
// once, template<class Eq>. Stateless apart from Params (gamma).
#pragma once
#include "shock_common.h"
#include "shock_api.h"   // ShockProblem enum (SHOCK_PROB_*)

namespace shock {

struct Euler1D {
    static constexpr int N = 3;
    static constexpr double PI = 3.14159265358979323846;
    struct Params { double gamma, gm1; };

    // conservative q = [rho, rho*u, E]; primitive w = [rho, u, p]
    SHOCK_HD static Vec<3> primitive(const Vec<3>& q, Params p) {
        Vec<3> w;
        w[0] = q[0];
        w[1] = q[1] / q[0];
        w[2] = (q[2] - 0.5 * q[1] * w[1]) * p.gm1;
        return w;
    }
    SHOCK_HD static Vec<3> conservative(const Vec<3>& w, Params p) {
        Vec<3> q;
        q[0] = w[0];
        q[1] = w[0] * w[1];
        q[2] = w[2] / p.gm1 + 0.5 * q[1] * w[1];
        return q;
    }
    SHOCK_HD static Vec<3> flux(const Vec<3>& q, const Vec<3>& w, Params) {
        Vec<3> f;
        f[0] = q[1];
        f[1] = q[1] * w[1] + w[2];
        f[2] = w[1] * (q[2] + w[2]);
        return f;
    }
    SHOCK_HD static double sound_speed(const Vec<3>& w, Params p) {
        return sqrt(fabs(p.gamma * w[2] / w[0]));
    }
    SHOCK_HD static double max_speed(const Vec<3>& w, Params p) {
        double c = sound_speed(w, p);
        return fmax(fabs(w[1] - c), fabs(w[1] + c));
    }
    // Per-characteristic maximum local wave speed across left/right states.
    SHOCK_HD static Vec<3> max_local_wave_speed(const Vec<3>& wl, const Vec<3>& wr, Params p) {
        double cl = sound_speed(wl, p), cr = sound_speed(wr, p);
        Vec<3> a;
        a[0] = fmax(fabs(wl[1] - cl), fabs(wr[1] - cr));
        a[1] = fmax(fabs(wl[1]),       fabs(wr[1]));
        a[2] = fmax(fabs(wl[1] + cl), fabs(wr[1] + cr));
        return a;
    }
    // Roe averages consumed by roe_face: sr = sqrt(rho), h = (E+p)/rho enthalpy.
    SHOCK_HD static void roe_aux(const Vec<3>& q, const Vec<3>& w, double& sr, double& h) {
        sr = sqrt(fabs(w[0]));
        h  = (q[2] + w[2]) / w[0];
    }
    SHOCK_HD static Mat3 right_eig(double vxm, double hm, double qm, double cm, double t0) {
        Mat3 R;
        R.row[0] = {1.0,    1.0, 1.0};
        R.row[1] = {vxm-cm, vxm, vxm+cm};
        R.row[2] = {hm-t0,  qm,  hm+t0};
        return R;
    }
    SHOCK_HD static Mat3 left_eig(double rcm, double b1, double b2, double t0, double t1, double t2) {
        Mat3 L;
        L.row[0] = {0.5*(b2+t0), -0.5*(t1+rcm), t2};
        L.row[1] = {1.0-b2,      t1,           -b1};
        L.row[2] = {0.5*(b2-t0), -0.5*(t1-rcm), t2};
        return L;
    }
    // Roe-averaged eigensystem at the face between cells l and r.
    SHOCK_HD static void roe_face(const Vec<3>& wl, const Vec<3>& wr,
                                  double sr_l, double sr_r, double h_l, double h_r,
                                  Params p, Mat3& L, Mat3& R) {
        double t0 = sr_l / (sr_l + sr_r);
        double t1 = 1.0 - t0;
        double vxm = t0 * wl[1] + t1 * wr[1];
        double hm  = t0 * h_l   + t1 * h_r;
        double qm  = 0.5 * vxm * vxm;
        double cm  = sqrt(fabs(p.gm1 * (hm - qm)));
        double tt  = vxm * cm;
        R = right_eig(vxm, hm, qm, cm, tt);

        double rcm = 1.0 / cm;
        double b1  = p.gm1 * rcm * rcm;
        double b2  = qm * b1;
        double u0 = vxm * rcm, u1 = b1 * vxm, u2 = 0.5 * b1;
        L = left_eig(rcm, b1, b2, u0, u1, u2);
    }
    // Characterwise Rusanov flux is equation-agnostic; see shock::rusanov_flux.

    // ---- host: initial-condition primitives per problem ----
    static Vec<3> wave_primitive(double x) {        // entropy wave primitive state
        Vec<3> w; w[0] = 1.0 + 0.2 * sin(PI * x); w[1] = 1.0; w[2] = 1.0; return w;
    }
    static Vec<3> primitive_ic(int problem, double x, Params) {
        Vec<3> w;
        switch (problem) {
            case SHOCK_PROB_ENTROPY_WAVE: return wave_primitive(x);
            case SHOCK_PROB_SOD:
                if (x < 0.5) { w[0] = 1.0;   w[1] = 0.0; w[2] = 1.0; }
                else         { w[0] = 0.125; w[1] = 0.0; w[2] = 0.1; }
                return w;
            case SHOCK_PROB_SHU_Osher:
                if (x < -4.0) { w[0] = 3.857143; w[1] = 2.629369; w[2] = 10.333333; }
                else          { w[0] = 1.0 + 0.2 * sin(5.0 * x); w[1] = 0.0; w[2] = 1.0; }
                return w;
            case SHOCK_PROB_BLAST:
                w[1] = 0.0;
                if (x < 0.1)      { w[0] = 1.0; w[2] = 1000.0; }
                else if (x < 0.9) { w[0] = 1.0; w[2] = 0.01; }
                else              { w[0] = 1.0; w[2] = 100.0; }
                return w;
            default:              return wave_primitive(x);
        }
    }
    // Cell-average the smooth ICs (entropy wave); discontinuous ICs use the point value.
    static bool smooth_ic(int problem) { return problem == SHOCK_PROB_ENTROPY_WAVE; }

    // Exact primitive state at point x, time t (for the L1 error diagnostic).
    // Entropy wave: passive advection at u=1. Others: none.
    static bool has_exact(int problem) { return problem == SHOCK_PROB_ENTROPY_WAVE; }
    static Vec<3> exact_primitive(int problem, double x, double t, Params) {
        if (problem == SHOCK_PROB_ENTROPY_WAVE) return wave_primitive(x - 1.0 * t);
        return Vec<3>{0, 0, 0};
    }
};

} // namespace shock
