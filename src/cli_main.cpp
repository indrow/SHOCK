// cli_main.cpp — command-line driver over the GPU engine. Used for testing and
// for dumping solutions. Supports the equation families the engine is built
// around (Euler system / linear advection / Burgers scalar).
#include "shock_api.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static void usage(const char* prog) {
    fprintf(stderr,
        "usage: %s [--equation euler|advection|burgers|euler2d] [options]\n"
        "  --problem p   entropy_wave|sod|shu|blast (euler) | sine (scalar)\n"
        "                | riemann2d | vortex2d (euler2d; entropy_wave also works in 2-D)\n"
        "  --nx N        interior cells        (default 320)\n"
        "  --ny N        interior cells in y   (2-D only; default = nx)\n"
        "  --cfl X       CFL number            (default 0.4)\n"
        "  --tmax T      final time            (default 0.5)\n"
        "  --scheme s    teno5 | teno5i        (default teno5i)\n"
        "  --bc b        periodic | zerograd   (default: periodic for waves, else zerograd)\n"
        "  --velocity A  advection velocity    (default 1.0)\n"
        "  --xl X --xr X domain bounds         (default -1 1)\n"
        "  --yb Y --yt Y y domain bounds       (2-D only; default 0 1)\n"
        "  --gamma G     spec. heat ratio      (default 1.4)\n"
        "  --dump FILE   write solution to FILE (bare name -> output/FILE)\n", prog);
}

int main(int argc, char** argv) {
    ShockConfig cfg{};
    cfg.dim = 1;
    cfg.equation = SHOCK_EQ_EULER1D;
    cfg.problem = SHOCK_PROB_ENTROPY_WAVE;
    cfg.scheme = SHOCK_SCHEME_TENO5I;
    cfg.flux = SHOCK_FLUX_RUSANOV;
    cfg.bc = SHOCK_BC_PERIODIC;
    cfg.nx = 320; cfg.ny = 1;
    cfg.xl = -1.0; cfg.xr = 1.0; cfg.yb = 0; cfg.yt = 1;
    cfg.cfl = 0.4; cfg.tmax = 0.5; cfg.gamma = 1.4; cfg.velocity = 1.0;
    std::string dump;
    bool problem_set = false;
    bool ny_set = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* d){ return (i+1<argc) ? argv[++i] : d; };
        if (a == "--equation") {
            std::string e = next("euler");
            if      (e == "advection") { cfg.equation = SHOCK_EQ_ADVECTION1D; cfg.dim = 1; }
            else if (e == "burgers")   { cfg.equation = SHOCK_EQ_BURGERS1D;   cfg.dim = 1; }
            else if (e == "euler2d")   { cfg.equation = SHOCK_EQ_EULER2D;     cfg.dim = 2; }
            else                       { cfg.equation = SHOCK_EQ_EULER1D;     cfg.dim = 1; }
            if (!problem_set) {  // equation-specific default IC
                if (cfg.dim == 2) {
                    cfg.problem = SHOCK_PROB_ENTROPY_WAVE;
                    cfg.bc = SHOCK_BC_PERIODIC;
                    cfg.yb = -1.0;
                    cfg.yt = 1.0;
                }
                else {
                    cfg.problem = (cfg.equation == SHOCK_EQ_EULER1D) ? SHOCK_PROB_ENTROPY_WAVE
                                                                     : SHOCK_PROB_SINE;
                    cfg.bc = SHOCK_BC_PERIODIC;
                }
            }
        }
        else if (a == "--problem") {
            std::string p = next("");
            problem_set = true;
            if      (p == "sod")            { cfg.problem = SHOCK_PROB_SOD; cfg.bc = SHOCK_BC_ZEROGRAD; }
            else if (p == "shu")            { cfg.problem = SHOCK_PROB_SHU_Osher; cfg.xl=-5; cfg.xr=5; cfg.tmax=1.8; cfg.nx=300; cfg.bc = SHOCK_BC_ZEROGRAD; }
            else if (p == "blast")          { cfg.problem = SHOCK_PROB_BLAST; cfg.tmax=0.038; cfg.nx=400; cfg.bc = SHOCK_BC_ZEROGRAD; }
            else if (p == "sine")           { cfg.problem = SHOCK_PROB_SINE; cfg.bc = SHOCK_BC_PERIODIC; }
            else if (p == "riemann2d")      { cfg.problem = SHOCK_PROB_RIEMANN2D; cfg.dim=2; cfg.equation=SHOCK_EQ_EULER2D; cfg.xl=0; cfg.xr=1; cfg.yb=0; cfg.yt=1; cfg.tmax=0.8; cfg.bc = SHOCK_BC_ZEROGRAD; }
            else if (p == "vortex2d")       { cfg.problem = SHOCK_PROB_VORTEX2D; cfg.dim=2; cfg.equation=SHOCK_EQ_EULER2D; cfg.xl=-5; cfg.xr=5; cfg.yb=-5; cfg.yt=5; cfg.tmax=1.0; cfg.bc = SHOCK_BC_PERIODIC; }
            else if (p == "entropy_wave_x") { cfg.problem = SHOCK_PROB_ENTROPY_WAVE_X; cfg.dim=2; cfg.equation=SHOCK_EQ_EULER2D; cfg.xl=-1; cfg.xr=1; cfg.yb=-1; cfg.yt=1; cfg.bc = SHOCK_BC_PERIODIC; }
            else                            { cfg.problem = SHOCK_PROB_ENTROPY_WAVE; cfg.bc = SHOCK_BC_PERIODIC; }
        }
        else if (a == "--nx")       cfg.nx = atoi(next("320"));
        else if (a == "--ny")       { cfg.ny = atoi(next("-1")); ny_set = true; }
        else if (a == "--cfl")      cfg.cfl = atof(next("0.4"));
        else if (a == "--tmax")     cfg.tmax = atof(next("0.5"));
        else if (a == "--scheme"){ std::string s=next("teno5i"); cfg.scheme = (s=="teno5")?SHOCK_SCHEME_TENO5:SHOCK_SCHEME_TENO5I; }
        else if (a == "--bc")       { std::string s=next("periodic"); cfg.bc = (s=="periodic")?SHOCK_BC_PERIODIC:SHOCK_BC_ZEROGRAD; }
        else if (a == "--velocity") cfg.velocity = atof(next("1.0"));
        else if (a == "--xl")       cfg.xl = atof(next("-1"));
        else if (a == "--xr")       cfg.xr = atof(next("1"));
        else if (a == "--yb")       cfg.yb = atof(next("0"));
        else if (a == "--yt")       cfg.yt = atof(next("1"));
        else if (a == "--gamma")    cfg.gamma = atof(next("1.4"));
        else if (a == "--dump")     dump = next("");
        else { usage(argv[0]); return 1; }
    }

    if (cfg.dim == 2 && !ny_set) cfg.ny = cfg.nx;

    // Validate equation/problem compatibility up front for a clear message.
    if (cfg.equation != SHOCK_EQ_EULER1D &&
        (cfg.problem == SHOCK_PROB_SOD || cfg.problem == SHOCK_PROB_SHU_Osher ||
         cfg.problem == SHOCK_PROB_BLAST)) {
        fprintf(stderr, "problem '%d' is Euler-only; use --problem sine for scalar equations\n",
                cfg.problem);
        return 1;
    }
    if (cfg.equation == SHOCK_EQ_EULER1D && cfg.problem == SHOCK_PROB_SINE) {
        fprintf(stderr, "sine is a scalar-only problem; use --equation advection|burgers\n");
        return 1;
    }

    ShockSolver* s = shock_create(&cfg);
    if (!s) { fprintf(stderr, "create failed: %s\n", shock_last_error()); return 1; }
    if (shock_initialize(s)) { fprintf(stderr, "init failed: %s\n", shock_last_error()); shock_destroy(s); return 1; }
    long steps = 0;
    while (!shock_step(s)) ++steps;
    ++steps;

    // Resolve the dump path: a bare filename lands under output/ (created on
    // demand); a path containing a separator is used verbatim.
    if (!dump.empty()) {
        if (dump.find('/') == std::string::npos) dump = "output/" + dump;
        std::filesystem::path fp(dump);
        if (fp.has_parent_path())
            std::filesystem::create_directories(fp.parent_path());
    }

    if (cfg.dim == 2) {
        std::vector<double> x(cfg.nx*cfg.ny), y(cfg.nx*cfg.ny),
            rho(cfg.nx*cfg.ny), ux(cfg.nx*cfg.ny), uy(cfg.nx*cfg.ny), p(cfg.nx*cfg.ny);
        shock_state_2d(s, x.data(), y.data(), rho.data(), ux.data(), uy.data(), p.data());
        const char* pname = (cfg.problem == SHOCK_PROB_RIEMANN2D)      ? "riemann2d"
                          : (cfg.problem == SHOCK_PROB_VORTEX2D)        ? "vortex2d"
                          : (cfg.problem == SHOCK_PROB_ENTROPY_WAVE_X)  ? "entropy_wave_x"
                          :                                                "entropy_wave";
        if (shock_error(s) >= 0.0)
            printf("%s  nx=%d ny=%d  L1(rho)=%.6e  steps=%ld  t=%.4f\n",
                   pname, cfg.nx, cfg.ny, shock_error(s), steps, shock_time(s));
        else
            printf("%s  nx=%d ny=%d  steps=%ld  t=%.4f\n",
                   pname, cfg.nx, cfg.ny, steps, shock_time(s));
        if (!dump.empty()) {
            FILE* f = fopen(dump.c_str(), "w");
            if (f) {
                fprintf(f, "# x y rho ux uy p   t=%.6f\n", shock_time(s));
                for (int idx = 0; idx < cfg.nx * cfg.ny; ++idx)
                    fprintf(f, "%.10e %.10e %.10e %.10e %.10e %.10e\n",
                            x[idx], y[idx], rho[idx], ux[idx], uy[idx], p[idx]);
                fclose(f);
                printf("dumped -> %s\n", dump.c_str());
            }
        }
    } else if (cfg.equation == SHOCK_EQ_EULER1D) {
        std::vector<double> x(cfg.nx), rho(cfg.nx), u(cfg.nx), p(cfg.nx);
        shock_state_1d(s, x.data(), rho.data(), u.data(), p.data());
        if (cfg.problem == SHOCK_PROB_ENTROPY_WAVE)
            printf("entropy wave  nx=%d  L1(rho)=%.6e  steps=%ld  t=%.4f\n",
                   cfg.nx, shock_error(s), steps, shock_time(s));
        else
            printf("euler  nx=%d  steps=%ld  t=%.4f\n", cfg.nx, steps, shock_time(s));
        if (!dump.empty()) {
            FILE* f = fopen(dump.c_str(), "w");
            if (f) {
                fprintf(f, "# x rho u p   t=%.6f\n", shock_time(s));
                for (int i = 0; i < cfg.nx; ++i)
                    fprintf(f, "%.10e %.10e %.10e %.10e\n", x[i], rho[i], u[i], p[i]);
                fclose(f);
                printf("dumped -> %s\n", dump.c_str());
            }
        }
    } else {
        std::vector<double> x(cfg.nx), u(cfg.nx);
        shock_state_scalar(s, x.data(), u.data());
        const char* eqname = (cfg.equation == SHOCK_EQ_ADVECTION1D) ? "advection" : "burgers";
        if (shock_error(s) >= 0.0)
            printf("%s  nx=%d  L1(u)=%.6e  steps=%ld  t=%.4f\n",
                   eqname, cfg.nx, shock_error(s), steps, shock_time(s));
        else
            printf("%s  nx=%d  steps=%ld  t=%.4f\n", eqname, cfg.nx, steps, shock_time(s));
        if (!dump.empty()) {
            FILE* f = fopen(dump.c_str(), "w");
            if (f) {
                fprintf(f, "# x u   t=%.6f\n", shock_time(s));
                for (int i = 0; i < cfg.nx; ++i)
                    fprintf(f, "%.10e %.10e\n", x[i], u[i]);
                fclose(f);
                printf("dumped -> %s\n", dump.c_str());
            }
        }
    }
    shock_destroy(s);
    return 0;
}
