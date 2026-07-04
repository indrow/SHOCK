// test_recon.cu — isolate the TENO5 reconstruction accuracy.
// The solver is finite-volume: state arrays hold CELL AVERAGES, and recon::teno5
// is a finite-volume face reconstruction (the combined optimal-weight stencil
// (2,-13,47,27,-3)/60 is 5th-order on cell averages but only 2nd-order on point
// samples). So we feed exact cell averages of sin and check o0 converges to
// f(x_{i+1/2}) at ~5th order (exact for degree <= 4).
#include "shock_recon.h"
#include <cstdio>
#include <cmath>
using namespace shock;

__global__ void recon_test(const double* grid, int i, double* o0, double* o1, double* lin) {
    double u[6];
    for (int m = 0; m < 6; ++m) u[m] = grid[i - 2 + m];
    recon::teno5(u, *o0, *o1, true);   // improved = teno5i
    // Reference 5th-order upwind value at face i+1/2 from {u0..u4}.
    *lin = (2.0*u[0] - 13.0*u[1] + 47.0*u[2] + 27.0*u[3] - 3.0*u[4]) / 60.0;
}

int main() {
    // f(x) = sin(x); test around x = 1.0, cell index far from boundaries.
    double prevlin = 0;
    auto run = [&](int nper)->double {
        double xl = 0.0, xr = 4.0;
        double dx = (xr - xl) / nper;
        int k = 5, nxx = nper + 2 * k;
        double* g; cudaMallocManaged(&g, sizeof(double) * nxx);
        for (int j = 0; j < nxx; ++j) {
            double xc = ((j - k + 0.5) * dx + xl);            // cell center
            g[j] = (cos(xc - 0.5 * dx) - cos(xc + 0.5 * dx)) / dx;  // <sin> cell average
        }
        int icell = nper / 2 + k;                 // an interior cell
        double face = ((icell - k + 0.5) * dx + xl) + dx / 2.0;  // x_{i+1/2}
        double *o0, *o1, *lin; cudaMallocManaged(&o0, 8); cudaMallocManaged(&o1, 8); cudaMallocManaged(&lin, 8);
        recon_test<<<1,1>>>(g, icell, o0, o1, lin); cudaDeviceSynchronize();
        double exact = sin(face);
        double err = fabs(*o0 - exact);
        double linerr = fabs(*lin - exact);
        printf("   [lin ref |err|=%.3e order~%.2f]\n", linerr, prevlin>0? log(prevlin/linerr)/log(2):0);
        prevlin = linerr;
        cudaFree(g); cudaFree(o0); cudaFree(o1); cudaFree(lin);
        return err;
    };
    double prev = 0;
    for (int nper : {40, 80, 160, 320, 640}) {
        double e = run(nper);
        printf("n=%4d  dx=%.4e  |o0 - f(x_{i+1/2})|=%.4e", nper, 4.0/nper, e);
        if (prev > 0) printf("   order %.2f", log(prev/e)/log(2));
        printf("\n");
        prev = e;
    }
    return 0;
}
