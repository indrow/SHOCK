// shock_scalar1d.h — 1-D scalar equations as equation policies.
//
// Same uniform interface as Euler1D (shock_euler1d.h), so the generic engine
// treats them identically. N=1: primitive/conservative are identity and the
// Roe "eigensystem" is the 1x1 identity, so characteristic Rusanov (see
// shock::rusanov_flux) collapses to the scalar Rusanov flux
//   0.5*(fL+fR) - max|f'|*(r-l).
#pragma once
#include "shock_common.h"
#include "shock_api.h"   // ShockProblem enum (SHOCK_PROB_SINE)

namespace shock {

// Linear advection  u_t + a*u_x = 0  (f = a*u, df = a).
struct Advect1D {
    static constexpr int N = 1;
    static constexpr double PI = 3.14159265358979323846;
    struct Params { double a; };   // advection velocity

    SHOCK_HD static Vec<1> primitive(const Vec<1>& q, Params) { return q; }
    SHOCK_HD static Vec<1> conservative(const Vec<1>& w, Params) { return w; }
    SHOCK_HD static Vec<1> flux(const Vec<1>& q, const Vec<1>&, Params p) {
        return Vec<1>{ p.a * q[0] };
    }
    SHOCK_HD static double max_speed(const Vec<1>&, Params p) { return fabs(p.a); }
    SHOCK_HD static Vec<1> max_local_wave_speed(const Vec<1>&, const Vec<1>&, Params p) {
        return Vec<1>{ fabs(p.a) };
    }
    SHOCK_HD static void roe_aux(const Vec<1>&, const Vec<1>&, double& sr, double& h) { sr = h = 0.0; }
    SHOCK_HD static void roe_face(const Vec<1>&, const Vec<1>&, double, double, double, double,
                                  Params, Mat<1>& L, Mat<1>& R) {
        L.row[0] = Vec<1>{1.0};   // identity eigensystem
        R.row[0] = Vec<1>{1.0};
    }

    // Smooth periodic sine wave u = 0.5 + sin(pi*x); exact at time t = advected sine.
    static Vec<1> primitive_ic(int, double x, Params) { return Vec<1>{ 0.5 + sin(PI * x) }; }
    static bool smooth_ic(int) { return true; }
    static bool has_exact(int problem) { return problem == SHOCK_PROB_SINE; }
    static Vec<1> exact_primitive(int problem, double x, double t, Params p) {
        if (problem == SHOCK_PROB_SINE) return Vec<1>{ 0.5 + sin(PI * (x - p.a * t)) };
        return Vec<1>{ 0.0 };
    }
};

// Burgers  u_t + (u^2/2)_x = 0  (f = u^2/2, df = u).
struct Burgers1D {
    static constexpr int N = 1;
    static constexpr double PI = 3.14159265358979323846;
    // ponytail: Burgers has no coefficients, but a zero-size struct is hazardous
    // as a by-value CUDA kernel parameter, so carry a unused placeholder double.
    struct Params { double _unused = 0.0; };

    SHOCK_HD static Vec<1> primitive(const Vec<1>& q, Params) { return q; }
    SHOCK_HD static Vec<1> conservative(const Vec<1>& w, Params) { return w; }
    SHOCK_HD static Vec<1> flux(const Vec<1>& q, const Vec<1>&, Params) {
        return Vec<1>{ 0.5 * q[0] * q[0] };
    }
    SHOCK_HD static double max_speed(const Vec<1>& w, Params) { return fabs(w[0]); }
    SHOCK_HD static Vec<1> max_local_wave_speed(const Vec<1>& wl, const Vec<1>& wr, Params) {
        return Vec<1>{ fmax(fabs(wl[0]), fabs(wr[0])) };
    }
    SHOCK_HD static void roe_aux(const Vec<1>&, const Vec<1>&, double& sr, double& h) { sr = h = 0.0; }
    SHOCK_HD static void roe_face(const Vec<1>&, const Vec<1>&, double, double, double, double,
                                  Params, Mat<1>& L, Mat<1>& R) {
        L.row[0] = Vec<1>{1.0};
        R.row[0] = Vec<1>{1.0};
    }

    // Same smooth sine IC; shocks form from compression. No closed-form exact solution.
    static Vec<1> primitive_ic(int, double x, Params) { return Vec<1>{ 0.5 + sin(PI * x) }; }
    static bool smooth_ic(int) { return true; }
    static bool has_exact(int) { return false; }
    static Vec<1> exact_primitive(int, double, double, Params) { return Vec<1>{ 0.0 }; }
};

} // namespace shock
