#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct vec3 {
    double x, y, z;
} Vec3;

typedef struct grid_meta {
    int proc_grid_dims[3];
    int proc_coords[3];
    int neighbours_ranks[3][2];         // axis: x, y, z; direction: low, high
    
    int local_N[3];                     // local owned sizes
    int global_start_index[3];          // global start indices
    
    int N;
    Vec3 h, L;
    
    MPI_Comm comm;
} GridMeta;

typedef struct halo_types {
    MPI_Datatype send[3][2];
    MPI_Datatype recv[3][2];
} HaloTypes;

static size_t index3(int i, int j, int k, int ny, int nz)
{
    return ((size_t)i * (size_t)ny + (size_t)j) * (size_t)nz + (size_t)k;
}

/* Analytical solution `u(x, y, z, t)`. If `t=0`, calculates initial condition `phi(x, y, z)` */
static double analytical(double x, double y, double z, double t, Vec3 *L)
{
    double a_t = M_PI * sqrt(1.0 / (L->x * L->x) + 4.0 / (L->y * L->y) + 9.0 / (L->z * L->z));
    return sin(M_PI * x / L->x) * sin(2.0 * M_PI * y / L->y) * sin(3.0 * M_PI * z / L->z) * cos(a_t * t);
}

static void grid_partition(int total, int parts, int coord, int *local_N, int *start)
{
    int base = total / parts;
    int rem = total % parts;

    *local_N = base + (coord < rem ? 1 : 0);
    *start = 1 + coord * base + (coord < rem ? coord : rem);    // +1 to skip boundary cells
}

static void create_halos_types(HaloTypes *halos, GridMeta *gm)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    int sizes[3] = {nx + 2, ny + 2, nz + 2};

    int subsizes[3][3] = {
        {1, ny, nz},
        {nx, 1, nz},
        {nx, ny, 1}
    };

    int send_starts[3][2][3] = {
        {{1, 1, 1}, {nx, 1, 1}},
        {{1, 1, 1}, {1, ny, 1}},
        {{1, 1, 1}, {1, 1, nz}}
    };

    int recv_starts[3][2][3] = {
        {{0, 1, 1}, {nx+1, 1, 1}},
        {{1, 0, 1}, {1, ny+1, 1}},
        {{1, 1, 0}, {1, 1, nz+1}}
    };

    for (int axis = 0; axis < 3; ++axis) {
        for (int direction = 0; direction < 2; ++direction) {

            MPI_Type_create_subarray(3, sizes, subsizes[axis], send_starts[axis][direction], MPI_ORDER_C, MPI_DOUBLE, &halos->send[axis][direction]);
            MPI_Type_commit(&halos->send[axis][direction]);

            MPI_Type_create_subarray(3, sizes, subsizes[axis], recv_starts[axis][direction], MPI_ORDER_C, MPI_DOUBLE, &halos->recv[axis][direction]);
            MPI_Type_commit(&halos->recv[axis][direction]);
        }
    }
}

static void free_halos_types(HaloTypes *halos)
{
    for (int axis = 0; axis < 3; ++axis) {
        for (int direction = 0; direction < 2; ++direction) {
            MPI_Type_free(&halos->send[axis][direction]);
            MPI_Type_free(&halos->recv[axis][direction]);
        }
    }
}

static void exchange_start(double *u, GridMeta *gm, HaloTypes *halos, MPI_Request req[12])
{
    for (int axis = 0; axis < 3; ++axis) {
        int rank_low  = gm->neighbours_ranks[axis][0];
        int rank_high = gm->neighbours_ranks[axis][1];

        int tag_low  = 100 + axis * 2;
        int tag_high = tag_low + 1;

        int offset = axis * 4;

        MPI_Irecv(
            u, 1, halos->recv[axis][1], rank_high, tag_low,
            gm->comm, &req[offset + 0]
        );
        MPI_Irecv(
            u, 1, halos->recv[axis][0], rank_low, tag_high,
            gm->comm, &req[offset + 2]
        );
        MPI_Isend(
            u, 1, halos->send[axis][0], rank_low, tag_low,
            gm->comm, &req[offset + 1]
        );
        MPI_Isend(
            u, 1, halos->send[axis][1], rank_high, tag_high,
            gm->comm, &req[offset + 3]
        );
    }
}

static double laplacian(const double *u, int i, int j, int k, GridMeta *gm)
{
    int ny = gm->local_N[1] + 2;
    int nz = gm->local_N[2] + 2;

    double center = u[index3(i, j, k, ny, nz)];

    double dxx = (u[index3(i - 1, j, k, ny, nz)] - 2.0 * center + u[index3(i + 1, j, k, ny, nz)]) / (gm->h.x * gm->h.x);
    double dyy = (u[index3(i, j - 1, k, ny, nz)] - 2.0 * center + u[index3(i, j + 1, k, ny, nz)]) / (gm->h.y * gm->h.y);
    double dzz = (u[index3(i, j, k - 1, ny, nz)] - 2.0 * center + u[index3(i, j, k + 1, ny, nz)]) / (gm->h.z * gm->h.z);

    return dxx + dyy + dzz;
}

/* Layer `u^1 = u^0 + 0.5 * tau^2 * laplacian(u^0)` */
/* Layer `u^(n+1) = 2 * u^n - u^(n-1) + tau^2 * laplacian(u^n)` */
static void calculate_u_next_cell(double *next, const double *curr, const double *prev, int i, int j, int k, GridMeta *gm, double tau, int first_layer)
{
    int ny = gm->local_N[1] + 2;
    int nz = gm->local_N[2] + 2;

    size_t cell_idx = index3(i, j, k, ny, nz);
    double lap = laplacian(curr, i, j, k, gm);

    if (first_layer) {
        next[cell_idx] = curr[cell_idx] + 0.5 * tau * tau * lap;
    }
    else {
        next[cell_idx] = 2.0 * curr[cell_idx] - prev[cell_idx] + tau * tau * lap;
    }
}


static void calculate_u_next_interior(double *next, const double *curr, const double *prev, GridMeta *gm, double tau, int first_layer)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    #pragma omp parallel for collapse(2)
    for (int i = 2; i < nx; ++i)
        for (int j = 2; j < ny; ++j)
            for (int k = 2; k < nz; ++k)
                calculate_u_next_cell(next, curr, prev, i, j, k, gm, tau, first_layer);
}


static void calculate_u_next_face(double *next, const double *curr, const double *prev, GridMeta *gm, double tau, int first_layer)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j)
            for (int k = 1; k <= nz; ++k) {
                int is_interior = (i > 1 && i < nx && j > 1 && j < ny && k > 1 && k < nz);
                if (!is_interior)
                    calculate_u_next_cell(next, curr, prev, i, j, k, gm, tau, first_layer);
            }
}

/* Layer `u^0 = phi(x,y,z)` */
static void calculate_u0(double *u, GridMeta *gm)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            double x = (gm->global_start_index[0] + i - 1) * gm->h.x;
            double y = (gm->global_start_index[1] + j - 1) * gm->h.y;
            for (int k = 1; k <= nz; ++k) {
                double z = (gm->global_start_index[2] + k - 1) * gm->h.z;
                u[index3(i, j, k, ny + 2, nz + 2)] = analytical(x, y, z, 0.0, &gm->L);
            }
        }
    }
}

static double compute_local_max_error(const double *u, GridMeta *gm, double t)
{
    double max_error = 0.0;

    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    #pragma omp parallel for collapse(2) reduction(max:max_error)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            double x = (gm->global_start_index[0] + i - 1) * gm->h.x;
            double y = (gm->global_start_index[1] + j - 1) * gm->h.y;
            for (int k = 1; k <= nz; ++k) {
                double z = (gm->global_start_index[2] + k - 1) * gm->h.z;
                double error = fabs(u[index3(i, j, k, ny + 2, nz + 2)] - analytical(x, y, z, t, &gm->L));
                if (error > max_error)
                    max_error = error;
            }
        }
    }

    return max_error;
}



int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int N = 128;
    int K = 20;
    double T = 0.01;
    Vec3 L = { M_PI, M_PI, M_PI };

    if (argc > 7) {
        if (world_rank == 0)
            fprintf(stderr, "Usage: %s [N=128] [Lx=pi Ly=pi Lz=pi] [K=20] [T=0.01] \n", argv[0]);

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) L.x = atof(argv[2]);
    if (argc > 3) L.y = atof(argv[3]);
    if (argc > 4) L.z = atof(argv[4]);
    if (argc > 5) K = atoi(argv[5]);
    if (argc > 6) T = atof(argv[6]);

    if (N < 2 || K < 1 || L.x <= 0.0 || L.y <= 0.0 || L.z <= 0.0 || T <= 0.0) {
        if (world_rank == 0)
            fprintf(stderr, "Invalid parameters.\n");

        MPI_Finalize();
        return EXIT_FAILURE;
    }

    Vec3 h = { L.x / N, L.y / N, L.z / N };
    double tau = T / K;

    /* CFL stability condition `tau^2 * (1 / hx^2 + 1 / hy^2 + 1 / hz^2) <= 1` */
    double cfl = tau * tau * (1.0 / (h.x * h.x) + 1.0 / (h.y * h.y) + 1.0 / (h.z * h.z));

    if (cfl > 1.0) {
        if (world_rank == 0)
            fprintf(stderr, "Unstable time step: CFL value = %.6g > 1.\nIncrease K or reduce T.\n", cfl);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    GridMeta grid = {0};
    MPI_Dims_create(world_size, 3, grid.proc_grid_dims);
    
    if (grid.proc_grid_dims[0] > N - 1 || grid.proc_grid_dims[1] > N || grid.proc_grid_dims[2] > N - 1) {
        if (world_rank == 0)
            fprintf(stderr, "Too many MPI processes for grid N=%d with dims %d x %d x %d.\n", N, grid.proc_grid_dims[0], grid.proc_grid_dims[1], grid.proc_grid_dims[2]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    int periods[3] = { 0, 1, 0 };
    MPI_Cart_create(MPI_COMM_WORLD, 3, grid.proc_grid_dims, periods, 0, &grid.comm);

    int rank;
    MPI_Comm_rank(grid.comm, &rank);
    MPI_Cart_coords(grid.comm, rank, 3, grid.proc_coords);

    for (int axis = 0; axis < 3; ++axis) {
        MPI_Cart_shift(grid.comm, axis, 1, &grid.neighbours_ranks[axis][0], &grid.neighbours_ranks[axis][1]);
    }

    grid_partition(N - 1, grid.proc_grid_dims[0], grid.proc_coords[0], &grid.local_N[0], &grid.global_start_index[0]);
    grid_partition(N, grid.proc_grid_dims[1], grid.proc_coords[1], &grid.local_N[1], &grid.global_start_index[1]);
    grid_partition(N - 1, grid.proc_grid_dims[2], grid.proc_coords[2], &grid.local_N[2], &grid.global_start_index[2]);

    grid.N = N;
    grid.h = h;
    grid.L = L;

    int nx = grid.local_N[0];
    int ny = grid.local_N[1];
    int nz = grid.local_N[2];
    size_t total = (size_t)(nx + 2) * (size_t)(ny + 2) * (size_t)(nz + 2);

    double *prev = calloc(total, sizeof(double));
    double *curr = calloc(total, sizeof(double));
    double *next = calloc(total, sizeof(double));

    if (!prev || !curr || !next) {
        fprintf(stderr, "Rank %d: memory allocation failed.\n", rank);
        MPI_Abort(grid.comm, EXIT_FAILURE);
    }

    HaloTypes halos;
    create_halos_types(&halos, &grid);

    if (rank == 0) {
        printf("Starting calculations.\n\n");
        
        printf("Number of MPI processes : %d\n", world_size);
        printf("MPI topology grid       : %d x %d x %d\n\n", grid.proc_grid_dims[0], grid.proc_grid_dims[1], grid.proc_grid_dims[2]);

        printf("Threads per process     : %d\n\n", omp_get_max_threads());
        
        printf("Grid intervals N        : %d\n", N);
        printf("Domain                  : %.6g x %.6g x %.6g\n", L.x, L.y, L.z);
        printf("Grid step h             : %.6g x %.6g x %.6g\n",h.x, h.y, h.z);
        printf("Simulation time T       : %.6g\n", T);
        printf("Time intervals K        : %d\n", K);
        printf("Time step tau           : %.8g\n", tau);
        printf("Courant number          : %.8g\n\n", cfl);
    }

    MPI_Barrier(grid.comm);
    double start_time = MPI_Wtime();

    calculate_u0(prev, &grid);

    MPI_Request req[12];
    exchange_start(prev, &grid, &halos, req);
    calculate_u_next_interior(curr, prev, prev, &grid, tau, 1);
    MPI_Waitall(12, req, MPI_STATUSES_IGNORE);
    calculate_u_next_face(curr, prev, prev, &grid, tau, 1);

    double local_max_layer_error = compute_local_max_error(curr, &grid, tau);
    double local_max_error = local_max_layer_error;

    for (int n = 1; n < K; ++n) {
        exchange_start(curr, &grid, &halos, req);
        calculate_u_next_interior(next, curr, prev, &grid, tau, 0);
        MPI_Waitall(12, req, MPI_STATUSES_IGNORE);
        calculate_u_next_face(next, curr, prev, &grid, tau, 0);

        double tn = tau * (n + 1);
        local_max_layer_error = compute_local_max_error(next, &grid, tn);
        if (local_max_layer_error > local_max_error)
            local_max_error = local_max_layer_error;
        
        // shift the grid
        double *tmp = prev;
        prev = curr;
        curr = next;
        next = tmp;
    }
    
    double max_error;
    MPI_Reduce(&local_max_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, grid.comm);

    double local_elapsed = MPI_Wtime() - start_time;
    double elapsed;
    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, grid.comm);

    if (rank == 0) {
        printf("\nSimulation completed.\n\n");
        printf("Execution time   : %.6f seconds\n", elapsed);
        printf("Maximum error    : %.8e\n", max_error);
    }

    free(prev);
    free(curr);
    free(next);
    free_halos_types(&halos);

    MPI_Comm_free(&grid.comm);
    MPI_Finalize();

    return EXIT_SUCCESS;
}