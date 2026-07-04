// shock_euler2d.h — 2-D compressible Euler equations as an equation policy.
//
// Mirrors Euler1D's interface (so it slots into the generic 2-D engine), with
// N=4 and a second flux direction. State: q = [rho, rho*u, rho*v, E],
// primitive w = [rho, u, v, p]. Two Roe-averaged 4x4 eigensystems (x and y),
// ported verbatim from the CPU reference Equations_Euler2D::right/leftEigenVectorx/y
// (which were derived and unit-checked L*R = I in the original code).
//
// Stateless apart from Params (gamma). Direction convention: dir=1 -> x, dir=2 -> y,
// matching the CPU's `wl(dir)` indexing into [rho,u,v,p].
#pragma once
#include "shock_common.h"
#include "shock_api.h"   // ShockProblem enum

namespace shock {

struct Euler2D {
    static constexpr int N = 4;
    static constexpr double PI = 3.14159265358979323846;
    struct Params { double gamma, gm1; };

    // conservative q = [rho, rho*u, rho*v, E]; primitive w = [rho, u, v, p]
    SHOCK_HD static Vec<4> primitive(const Vec<4>& q, Params p) {
        Vec<4> w;
        w[0] = q[0];
        w[1] = q[1] / q[0];
        w[2] = q[2] / q[0];
        w[3] = (q[3] - 0.5 * (q[1] * w[1] + q[2] * w[2])) * p.gm1;
        return w;
    }
    SHOCK_HD static Vec<4> conservative(const Vec<4>& w, Params p) {
        Vec<4> q;
        q[0] = w[0];
        q[1] = w[0] * w[1];
        q[2] = w[0] * w[2];
        q[3] = w[3] / p.gm1 + 0.5 * (q[1] * w[1] + q[2] * w[2]);
        return q;
    }
    // x-direction flux F(q).
    SHOCK_HD static Vec<4> flux(const Vec<4>& q, const Vec<4>& w, Params) {
        Vec<4> f;
        f[0] = q[1];
        f[1] = q[1] * w[1] + w[3];
        f[2] = q[1] * w[2];
        f[3] = w[1] * (q[3] + w[3]);
        return f;
    }
    // y-direction flux G(q).
    SHOCK_HD static Vec<4> flux_y(const Vec<4>& q, const Vec<4>& w, Params) {
        Vec<4> g;
        g[0] = q[2];
        g[1] = q[2] * w[1];
        g[2] = q[2] * w[2] + w[3];
        g[3] = w[2] * (q[3] + w[3]);
        return g;
    }
    SHOCK_HD static double sound_speed(const Vec<4>& w, Params p) {
        return sqrt(fabs(p.gamma * w[3] / w[0]));
    }
    // Max |wave speed| in direction dir (1=x, 2=y): max(|v_dir|+c) over the cell.
    SHOCK_HD static double max_speed(const Vec<4>& w, Params p, int dir) {
        double c = sound_speed(w, p);
        double vn = w[dir];   // w[1]=u for dir=1, w[2]=v for dir=2
        return fmax(fabs(vn - c), fabs(vn + c));
    }
    // Overall max signal speed (both directions) for the CFL estimate.
    SHOCK_HD static double max_speed(const Vec<4>& w, Params p) {
        double c = sound_speed(w, p);
        double sx = fmax(fabs(w[1] - c), fabs(w[1] + c));
        double sy = fmax(fabs(w[2] - c), fabs(w[2] + c));
        return fmax(sx, sy);
    }
    // Per-characteristic local wave speed across left/right states, in direction dir.
    // Returns [|vn-c|, |vn|, |vn|, |vn|+c|] max'd across l/r.
    SHOCK_HD static Vec<4> max_local_wave_speed(const Vec<4>& wl, const Vec<4>& wr, Params p, int dir) {
        double cl = sound_speed(wl, p), cr = sound_speed(wr, p);
        double vnl = wl[dir], vnr = wr[dir];
        Vec<4> a;
        a[0] = fmax(fabs(vnl - cl), fabs(vnr - cr));
        a[1] = fmax(fabs(vnl),       fabs(vnr));
        a[2] = a[1];
        a[3] = fmax(fabs(vnl + cl), fabs(vnr + cr));
        return a;
    }
    // Roe averages: sr = sqrt(rho), h = (E+p)/rho enthalpy.
    SHOCK_HD static void roe_aux(const Vec<4>& q, const Vec<4>& w, double& sr, double& h) {
        sr = sqrt(fabs(w[0]));
        h  = (q[3] + w[3]) / w[0];
    }

    // ---- x-direction Roe eigensystem (dF/dU) ----
    SHOCK_HD static Mat4 right_eig_x(double vxm, double vym, double hm, double qm, double cm, double t0) {
        // t0 = vxm*cm
        Mat4 R;
        R.row[0] = {1.0,    0.0, 1.0,    1.0};
        R.row[1] = {vxm-cm, 0.0, vxm,    vxm+cm};
        R.row[2] = {vym,    1.0, vym,    vym};
        R.row[3] = {hm-t0,  vym, qm,     hm+t0};
        return R;
    }
    SHOCK_HD static Mat4 left_eig_x(double rcm, double vym, double b1, double b2,
                                    double t0, double t1, double t2) {
        // t0=vxm*rcm, t1=b1*vxm, t2=0.5*b1
        Mat4 L;
        L.row[0] = {0.5*(b2+t0),  -0.5*(t1+rcm), -t2*vym, t2};
        L.row[1] = {-vym,         0.0,           1.0,    0.0};
        L.row[2] = {1.0-b2,       t1,            b1*vym, -b1};
        L.row[3] = {0.5*(b2-t0),  -0.5*(t1-rcm), -t2*vym, t2};
        return L;
    }
    SHOCK_HD static void roe_face_x(const Vec<4>& wl, const Vec<4>& wr,
                                    double sr_l, double sr_r, double h_l, double h_r,
                                    Params p, Mat4& L, Mat4& R) {
        double t0 = sr_l / (sr_l + sr_r);
        double t1 = 1.0 - t0;
        double vxm = t0 * wl[1] + t1 * wr[1];
        double vym = t0 * wl[2] + t1 * wr[2];
        double hm  = t0 * h_l   + t1 * h_r;
        double qm  = 0.5 * (vxm * vxm + vym * vym);
        double cm  = sqrt(fabs(p.gm1 * (hm - qm)));
        double tt  = vxm * cm;
        R = right_eig_x(vxm, vym, hm, qm, cm, tt);
        double rcm = 1.0 / cm;
        double b1  = p.gm1 * rcm * rcm;
        double b2  = qm * b1;
        L = left_eig_x(rcm, vym, b1, b2, vxm * rcm, b1 * vxm, 0.5 * b1);
    }
    // ---- y-direction Roe eigensystem (dG/dU) ----
    SHOCK_HD static Mat4 right_eig_y(double vxm, double vym, double hm, double qm, double cm, double t0) {
        // t0 = vym*cm. Rows = components, cols = eigenvectors (acoustic-, shear, entropy, acoustic+).
        Mat4 R;
        R.row[0] = {1.0,    0.0, 1.0,    1.0};
        R.row[1] = {vxm,    1.0, vxm,    vxm};
        R.row[2] = {vym-cm, 0.0, vym,    vym+cm};
        R.row[3] = {hm-t0,  vxm, qm,     hm+t0};
        return R;
    }
    SHOCK_HD static Mat4 left_eig_y(double rcm, double vxm, double b1, double b2,
                                    double t0, double t1, double t2) {
        // t0=vym*rcm, t1=b1*vym, t2=0.5*b1
        Mat4 L;
        L.row[0] = {0.5*(b2+t0),  -t2*vxm, -0.5*(t1+rcm), t2};
        L.row[1] = {-vxm,         1.0,     0.0,           0.0};
        L.row[2] = {1.0-b2,       b1*vxm,  t1,            -b1};
        L.row[3] = {0.5*(b2-t0),  -t2*vxm, -0.5*(t1-rcm), t2};
        return L;
    }
    SHOCK_HD static void roe_face_y(const Vec<4>& wl, const Vec<4>& wr,
                                    double sr_l, double sr_r, double h_l, double h_r,
                                    Params p, Mat4& L, Mat4& R) {
        double t0 = sr_l / (sr_l + sr_r);
        double t1 = 1.0 - t0;
        double vxm = t0 * wl[1] + t1 * wr[1];
        double vym = t0 * wl[2] + t1 * wr[2];
        double hm  = t0 * h_l   + t1 * h_r;
        double qm  = 0.5 * (vxm * vxm + vym * vym);
        double cm  = sqrt(fabs(p.gm1 * (hm - qm)));
        double tt  = vym * cm;
        R = right_eig_y(vxm, vym, hm, qm, cm, tt);
        double rcm = 1.0 / cm;
        double b1  = p.gm1 * rcm * rcm;
        double b2  = qm * b1;
        L = left_eig_y(rcm, vxm, b1, b2, vym * rcm, b1 * vym, 0.5 * b1);
    }
    // Characterwise Rusanov flux is equation-agnostic; see shock::rusanov_flux.

    // ---- host: initial-condition primitives per problem ----
    // 2-D diagonal entropy wave: passive advection at (u,v)=(1,1).
    static Vec<4> wave_primitive(double x, double y) {
        Vec<4> w;
        w[0] = 1.0 + 0.5 * sin(PI * (x + y));
        w[1] = 1.0; w[2] = 1.0; w[3] = 1.0;
        return w;
    }
    // 2-D x-only entropy wave: y-uniform, (u,v)=(1,0).  Amplitude matches
    // the 1-D Euler1D::wave_primitive so L1 errors are directly comparable.
    static Vec<4> wave_primitive_x(double x) {
        Vec<4> w;
        w[0] = 1.0 + 0.2 * sin(PI * x);
        w[1] = 1.0; w[2] = 0.0; w[3] = 1.0;
        return w;
    }
    static Vec<4> primitive_ic(int problem, double x, double y, Params p) {
        Vec<4> w;
        switch (problem) {
            case SHOCK_PROB_ENTROPY_WAVE:   return wave_primitive(x, y);
            case SHOCK_PROB_ENTROPY_WAVE_X: return wave_primitive_x(x);
            case SHOCK_PROB_VORTEX2D: {
                // Isentropic vortex centered at origin (CPU conservativeOfIsentropicVortex).
                double b = 5.0, g = p.gamma;
                double r = x * x + y * y;
                double bb = 1.0 - (g - 1.0) * b * b / (8.0 * g * PI * PI) * exp(1.0 - r);
                w[0] = pow(bb, 1.0 / (g - 1.0));
                w[1] = 1.0 - b * y / (2.0 * PI) * exp(0.5 * (1.0 - r));
                w[2] = 1.0 + b * x / (2.0 * PI) * exp(0.5 * (1.0 - r));
                w[3] = pow(w[0], g);
                return w;
            }
            case SHOCK_PROB_RIEMANN2D: {
                // 4-quadrant Riemann, config 5 (CPU conservativeOfRiemann2D).
                if      (x > 0.5 && y > 0.5) { w[0]=1.0;  w[1]= 0.75; w[2]=-0.5; w[3]=1.0; }
                else if (x < 0.5 && y > 0.5) { w[0]=2.0;  w[1]= 0.75; w[2]= 0.5; w[3]=1.0; }
                else if (x < 0.5 && y < 0.5) { w[0]=1.0;  w[1]=-0.75; w[2]= 0.5; w[3]=1.0; }
                else                         { w[0]=3.0;  w[1]=-0.75; w[2]=-0.5; w[3]=1.0; }
                return w;
            }
            default: return wave_primitive(x, y);
        }
    }
    // Cell-average the smooth ICs; discontinuous ICs use the point value.
    static bool smooth_ic(int problem) {
        return problem == SHOCK_PROB_ENTROPY_WAVE
            || problem == SHOCK_PROB_ENTROPY_WAVE_X
            || problem == SHOCK_PROB_VORTEX2D;
    }

    // Exact primitive state at (x,y,t).
    //   ENTROPY_WAVE:   diagonal advection at (1,1).
    //   ENTROPY_WAVE_X: x-only advection at (1,0) — y-uniform, reduces to 1-D.
    //   VORTEX2D:       steady (exact at any t).
    static bool has_exact(int problem) {
        return problem == SHOCK_PROB_ENTROPY_WAVE
            || problem == SHOCK_PROB_ENTROPY_WAVE_X
            || problem == SHOCK_PROB_VORTEX2D;
    }
    static Vec<4> exact_primitive(int problem, double x, double y, double t, Params p) {
        if (problem == SHOCK_PROB_ENTROPY_WAVE)   return wave_primitive(x - t, y - t);
        if (problem == SHOCK_PROB_ENTROPY_WAVE_X) return wave_primitive_x(x - t);
        if (problem == SHOCK_PROB_VORTEX2D)       return primitive_ic(problem, x, y, p);
        return Vec<4>{0, 0, 0, 0};
    }
};

} // namespace shock
