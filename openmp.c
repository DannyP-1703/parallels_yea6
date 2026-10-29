
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

#ifndef M_PI
    #define M_PI 3.14159265358979323846
#endif

typedef struct vec3 {
    double x;
    double y;
    double z;
} Vec3;

static size_t index3(int i, int j, int k, int N)
{
    size_t M = (size_t)N + 1;
    return ((size_t)i * M + (size_t)j) * M + (size_t)k;
}

/* Analytical solution `u(x, y, z, t)`. If `t=0`, calculates initial condition `phi(x, y, z)` */
static double analytical(double x, double y, double z, double t, Vec3 *L)
{
    double a_t = M_PI * sqrt(1.0 / (L->x * L->x) + 4.0 / (L->y * L->y) + 9.0 / (L->z * L->z));
    return sin(M_PI * x / L->x) * sin(2.0 * M_PI * y / L->y) * sin(3.0 * M_PI * z / L->z) * cos(a_t * t);
}

static void apply_boundary_conditions(double *u, int N)
{
    // no need because of calloc

    // for (int j = 0; j <= N; ++j) {
    //     for (int k = 0; k <= N; ++k) {
    //         u[index3(0, j, k, N)] = 0.0;
    //         u[index3(N, j, k, N)] = 0.0;
    //     }
    // }
    // for (int i = 0; i <= N; ++i) {
    //     for (int j = 0; j <= N; ++j) {
    //         u[index3(i, j, 0, N)] = 0.0;
    //         u[index3(i, j, N, N)] = 0.0;
    //     }
    // }
    
    // periodic boundary condition `u(x, 0, z, t) = u(x, L_y, z, t)`. u[i, N, k] is implicitly calculated
    #pragma omp parallel for
    for (int i = 0; i <= N; ++i) {
        for (int k = 0; k <= N; ++k) {
            u[index3(i, 0, k, N)] = u[index3(i, N, k, N)];
        }
    }

}

/* Discrete Laplacian. Allows i, z = 1..N-1, and j = 1..N because periodic */
static double laplacian(const double *u, int i, int j, int k, int N, Vec3 *h)
{
    // u[i, N+1, k] == u[i, 1, k]
    int j_right = (j == N) ? 1 : j + 1;

    double center = u[index3(i, j, k, N)];

    double dxx = (u[index3(i - 1, j, k, N)] - 2.0 * center + u[index3(i + 1, j, k, N)]) / (h->x * h->x);
    double dyy = (u[index3(i, j - 1, k, N)] - 2.0 * center + u[index3(i, j_right, k, N)]) / (h->y * h->y);
    double dzz = (u[index3(i, j, k - 1, N)] - 2.0 * center + u[index3(i, j, k + 1, N)]) / (h->z * h->z);

    return dxx + dyy + dzz;
}


/* Layer `u^0 = phi(x,y,z)` */
static void calculate_u0(double *u, int N, Vec3 *h, Vec3 *L)
{
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < N; ++i) {
        for (int j = 1; j <= N; ++j) {      // periodic; using analytical for j=N
            double x = i * h->x;
            double y = j * h->y;
            for (int k = 1; k < N; ++k) {
                double z = k * h->z;
                u[index3(i, j, k, N)] = analytical(x, y, z, 0.0, L);
            }
        }
    }

    apply_boundary_conditions(u, N);
}

/* Layer `u^1 = u^0 + 0.5 * tau^2 * laplacian(u^0)` */
static void calculate_u1(double *u1, const double *u0, int N, Vec3 *h, double tau)
{
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < N; ++i) {
        for (int j = 1; j <= N; ++j) {      // periodic
            for (int k = 1; k < N; ++k) {
                size_t node_idx = index3(i, j, k, N);
                u1[node_idx] = u0[node_idx] + 0.5 * tau * tau * laplacian(u0, i, j, k, N, h);
            }
        }
    }

    apply_boundary_conditions(u1, N);
}


/* Layer `u^(n+1) = 2 * u^n - u^(n-1) + tau^2 * laplacian(u^n)` */
static void calculate_u_next(double *next, const double *curr, const double *prev, int N, Vec3 *h, double tau)
{
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < N; ++i) {
        for (int j = 1; j <= N; ++j) {          // periodic
            for (int k = 1; k < N; ++k) {
                size_t node_idx = index3(i, j, k, N);
                next[node_idx] = 2.0 * curr[node_idx] - prev[node_idx] + tau * tau * laplacian(curr, i, j, k, N, h);
            }
        }
    }

    apply_boundary_conditions(next, N);
}


static double compute_max_error(const double *u, int N, Vec3 *h, Vec3 *L, double t)
{
    double max_error = 0.0;
    #pragma omp parallel for collapse(2) reduction(max:max_error)
    for (int i = 0; i <= N; ++i) {
        for (int j = 0; j <= N; ++j) {
            double x = i * h->x;
            double y = j * h->y;
            for (int k = 0; k <= N; ++k) {
                double z = k * h->z;
                double error = fabs(u[index3(i, j, k, N)] - analytical(x, y, z, t, L));
                if (error > max_error)
                    max_error = error;
            }
        }
    }
    return max_error;
}


int main(int argc, char **argv)
{
    int N = 128;
    int K = 20;
    double T = 0.01;
    Vec3 L = { M_PI, M_PI, M_PI};

    if (argc > 7) {
        fprintf(stderr, "Usage: %s [N=128] [Lx=pi Ly=pi Lz=pi] [K=20] [T=0.01] \n", argv[0]);
        return EXIT_FAILURE;
    }

    if (argc > 1) N  = atoi(argv[1]);
    if (argc > 2) L.x = atof(argv[2]);
    if (argc > 3) L.y = atof(argv[3]);
    if (argc > 4) L.z = atof(argv[4]);
    if (argc > 5) K  = atoi(argv[5]);
    if (argc > 6) T  = atof(argv[6]);

    if (N < 2 || K < 1 || L.x <= 0.0 || L.y <= 0.0 || L.z <= 0.0 || T <= 0.0) {
        fprintf(stderr, "Invalid parameters.\n");
        return EXIT_FAILURE;
    }

    Vec3 h = { L.x / N, L.y / N, L.z / N };
    double tau = T / K;

    /* CFL stability condition `tau^2 * (1 / hx^2 + 1 / hy^2 + 1 / hz^2) <= 1` */
    double cfl = tau * tau * (1.0 / (h.x * h.x) + 1.0 / (h.y * h.y) + 1.0 / (h.z * h.z));
    if (cfl > 1.0) {
        fprintf(stderr, "Unstable time step: CFL value = %.6g > 1.\nIncrease K or reduce T.\n", cfl);
        return EXIT_FAILURE;
    }

    size_t M = (size_t)N + 1;
    size_t total = M * M * M;

    double *prev = calloc(total, sizeof(double));
    double *curr = calloc(total, sizeof(double));
    double *next = calloc(total, sizeof(double));

    if (!prev || !curr || !next) {
        fprintf(stderr, "Memory allocation failed.\n");
        free(prev);
        free(curr);
        free(next);
        return EXIT_FAILURE;
    }
    
    
    printf("Starting calculations.\n\n");
    printf("Number of OpenMP threads : %d\n\n", omp_get_max_threads());
    printf("Grid intervals N  : %d\n", N);
    printf("Domain            : %.6g x %.6g x %.6g\n", L.x, L.y, L.z);
    printf("Grid step h       : %.6g x %.6g x %.6g\n", h.x, h.y, h.z);
    printf("Simulation time T : %.6g\n", T);
    printf("Time intervals K  : %d\n", K);
    printf("Time step tau     : %.8g\n", tau);
    printf("Courant number    : %.8g\n\n", cfl);

    double start = omp_get_wtime();
    double max_error = 0.0;
    double max_layer_error = 0.0;

    calculate_u0(prev, N, &h, &L);
    // printf("Layer   0. Current max error: %.8e\n", max_layer_error);
    
    calculate_u1(curr, prev, N, &h, tau);
    max_layer_error = compute_max_error(curr, N, &h, &L, tau);
    // printf("Layer   1. Current max error: %.8e\n", max_layer_error);

    for (int n = 1; n < K; ++n) {
        calculate_u_next(next, curr, prev, N, &h, tau);
        double tn = tau * (n + 1);
        max_layer_error = compute_max_error(next, N, &h, &L, tn);
        // printf("Layer %3d. Current max error: %.8e\n", n + 1, max_layer_error);
        if (max_layer_error > max_error) {
            max_error = max_layer_error;
        }

        // shift the grid
        double *tmp = prev;
        prev = curr;
        curr = next;
        next = tmp;
    }

    double finish = omp_get_wtime();
    double elapsed = finish - start;

    printf("\nSimulation completed.\n\n");
    printf("Execution time   : %.6f seconds\n", elapsed);
    printf("Maximum error    : %.8e\n", max_error);

    free(prev);
    free(curr);
    free(next);

    return EXIT_SUCCESS;
}
