#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <mpi.h>
#include <cuda_runtime.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n",                   \
                    __FILE__, __LINE__, cudaGetErrorString(_err), #call);       \
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);                            \
        }                                                                       \
    } while (0)

#define BLOCK_1D 256            // <= 1024
#define BLOCK_3D 8

typedef struct vec3 {
    double x, y, z;
} Vec3;

typedef struct grid_meta {
    int proc_grid_dims[3];
    int proc_coords[3];
    int neighbours_ranks[3][2];         /* axis: x, y, z; direction: low, high */

    int local_N[3];                     /* local owned sizes */
    int global_start_index[3];          /* global start indices */

    int N;
    Vec3 h, L;

    MPI_Comm comm;
} GridMeta;

typedef struct gpu_buffers {
    double *prev;
    double *curr;
    double *next;

    /* Staging buffers for the halo faces: {low face, high face}. */
    double *d_send[3];
    double *d_recv[3];
    double *h_send[3];
    double *h_recv[3];
    int face_size[3];

    double *d_max_error;
    double *h_max_error;

    MPI_Request req[12];
} GpuBuffers;

/* ------------------------------------------------------------------------- */
/* Device helpers and kernels                                                */
/* ------------------------------------------------------------------------- */

__device__ __forceinline__ size_t didx3(int i, int j, int k, int ny2, int nz2)
{
    return ((size_t)i * (size_t)ny2 + (size_t)j) * (size_t)nz2 + (size_t)k;
}

__device__ __forceinline__ double analytical_dev(double x, double y, double z, double kx, double ky, double kz, double ct)
{
    return sin(kx * x) * sin(ky * y) * sin(kz * z) * ct;
}

__device__ __forceinline__ double laplacian_dev(const double *__restrict__ u,
                                                double center,
                                                int i, int j, int k,
                                                int ny2, int nz2,
                                                double axx, double ayy, double azz)
{
    return axx * (u[didx3(i - 1, j, k, ny2, nz2)] - 2.0 * center +
                  u[didx3(i + 1, j, k, ny2, nz2)])
         + ayy * (u[didx3(i, j - 1, k, ny2, nz2)] - 2.0 * center +
                  u[didx3(i, j + 1, k, ny2, nz2)])
         + azz * (u[didx3(i, j, k - 1, ny2, nz2)] - 2.0 * center +
                  u[didx3(i, j, k + 1, ny2, nz2)]);
}

// Maximum of non-negative doubles in global memory using atomicCAS.
__device__ __forceinline__ double atomic_max_double(double *address, double value)
{
    unsigned long long *addr = (unsigned long long *)address;
    unsigned long long old = *addr;

    while (value > __longlong_as_double(old)) {
        unsigned long long assumed = old;
        old = atomicCAS(addr, assumed, __double_as_longlong(value));
        if (old == assumed)
            break;
    }

    return __longlong_as_double(old);
}

/* u^0 = phi(x, y, z) on the owned part of the local grid. */
__global__ void init_u0_kernel(double *__restrict__ u,
                               int nx, int ny, int nz,
                               int gsx, int gsy, int gsz,
                               double hx, double hy, double hz,
                               double kx, double ky, double kz,
                               double ct)
{
    const int ny2 = ny + 2;
    const int nz2 = nz + 2;
    const long long total = (long long)nx * ny * nz;
    const long long stride = (long long)gridDim.x * blockDim.x;

    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         t < total; t += stride) {
        int k = (int)(t % nz);
        long long r = t / nz;
        int j = (int)(r % ny);
        int i = (int)(r / ny) + 1;

        int jj = j + 1;
        int kk = k + 1;

        double x = (gsx + (i - 1)) * hx;
        double y = (gsy + (jj - 1)) * hy;
        double z = (gsz + (kk - 1)) * hz;

        u[didx3(i, jj, kk, ny2, nz2)] = analytical_dev(x, y, z, kx, ky, kz, ct);
    }
}

// Interior cells: i = 2..nx-1, j = 2..ny-1, k = 2..nz-1.
__global__ void step_interior_kernel(const double *__restrict__ curr,
                                     const double *__restrict__ prev,
                                     double *__restrict__ next,
                                     int nx, int ny, int nz,
                                     double axx, double ayy, double azz,
                                     double tau2, int first_layer)
{
    int k = 2 + blockIdx.x * blockDim.x + threadIdx.x;
    int j = 2 + blockIdx.y * blockDim.y + threadIdx.y;
    int i = 2 + blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= nx || j >= ny || k >= nz)
        return;

    const int ny2 = ny + 2;
    const int nz2 = nz + 2;

    size_t c = didx3(i, j, k, ny2, nz2);
    double center = curr[c];
    double lap = laplacian_dev(curr, center, i, j, k, ny2, nz2, axx, ayy, azz);

    next[c] = first_layer ? (center + 0.5 * tau2 * lap) : (2.0 * center - prev[c] + tau2 * lap);
}

// One plane of boundary cells. `axis` selects the plane normal (0 = X, 1 = Y, 2 = Z) and `plane` is the local index (1 or local_N[axis]).
__global__ void step_plane_kernel(const double *__restrict__ curr,
                                  const double *__restrict__ prev,
                                  double *__restrict__ next,
                                  int nx, int ny, int nz,
                                  int axis, int plane,
                                  double axx, double ayy, double azz,
                                  double tau2, int first_layer)
{
    const int ny2 = ny + 2;
    const int nz2 = nz + 2;

    int d1, d2;
    if (axis == 0) {
        d1 = ny;
        d2 = nz;
    } else if (axis == 1) {
        d1 = nx;
        d2 = nz;
    } else {
        d1 = nx;
        d2 = ny;
    }

    const long long total = (long long)d1 * d2;
    const long long stride = (long long)gridDim.x * blockDim.x;

    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         t < total; t += stride) {
        int a = (int)(t / d2);
        int b = (int)(t % d2);
        int i, j, k;

        if (axis == 0) {
            i = plane;
            j = a + 1;
            k = b + 1;
        } else if (axis == 1) {
            i = a + 1;
            j = plane;
            k = b + 1;
        } else {
            i = a + 1;
            j = b + 1;
            k = plane;
        }

        size_t c = didx3(i, j, k, ny2, nz2);
        double center = curr[c];
        double lap = laplacian_dev(curr, center, i, j, k, ny2, nz2, axx, ayy, azz);

        next[c] = first_layer ? (center + 0.5 * tau2 * lap)
                              : (2.0 * center - prev[c] + tau2 * lap);
    }
}

// Pack both faces (low and high) of one axis into a contiguous buffer:
//   buf[0 .. face)      - low face
//   buf[face .. 2*face) - high face
__global__ void pack_faces_kernel(const double *__restrict__ u,
                                  double *__restrict__ buf,
                                  int nx, int ny, int nz, int axis)
{
    const int ny2 = ny + 2;
    const int nz2 = nz + 2;

    int face;
    if (axis == 0)
        face = ny * nz;
    else if (axis == 1)
        face = nx * nz;
    else
        face = nx * ny;

    const int total = 2 * face;
    const int stride = gridDim.x * blockDim.x;

    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride) {
        int dir = (t >= face);
        int s = dir ? (t - face) : t;
        int i, j, k;

        if (axis == 0) {
            j = 1 + s / nz;
            k = 1 + s % nz;
            i = dir ? nx : 1;
        } else if (axis == 1) {
            i = 1 + s / nz;
            k = 1 + s % nz;
            j = dir ? ny : 1;
        } else {
            i = 1 + s / ny;
            j = 1 + s % ny;
            k = dir ? nz : 1;
        }

        buf[t] = u[didx3(i, j, k, ny2, nz2)];
    }
}

// Unpack the received faces into halo cells. 
__global__ void unpack_faces_kernel(double *__restrict__ u,
                                    const double *__restrict__ buf,
                                    int nx, int ny, int nz, int axis,
                                    int valid_low, int valid_high)
{
    const int ny2 = ny + 2;
    const int nz2 = nz + 2;

    int face;
    if (axis == 0)
        face = ny * nz;
    else if (axis == 1)
        face = nx * nz;
    else
        face = nx * ny;

    const int total = 2 * face;
    const int stride = gridDim.x * blockDim.x;

    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride) {
        int dir = (t >= face);
        if (dir ? !valid_high : !valid_low)
            continue;

        int s = dir ? (t - face) : t;
        int i, j, k;

        if (axis == 0) {
            j = 1 + s / nz;
            k = 1 + s % nz;
            i = dir ? (nx + 1) : 0;
        } else if (axis == 1) {
            i = 1 + s / nz;
            k = 1 + s % nz;
            j = dir ? (ny + 1) : 0;
        } else {
            i = 1 + s / ny;
            j = 1 + s % ny;
            k = dir ? (nz + 1) : 0;
        }

        u[didx3(i, j, k, ny2, nz2)] = buf[t];
    }
}

// Maximum error over the owned part of the local grid. 
// Every thread keeps a register maximum over a grid-stride range and performs a single global atomic maximum at the end.
__global__ void error_kernel(const double *__restrict__ u,
                             int nx, int ny, int nz,
                             int gsx, int gsy, int gsz,
                             double hx, double hy, double hz,
                             double kx, double ky, double kz,
                             double ct,
                             double *__restrict__ d_max_error)
{
    const int ny2 = ny + 2;
    const int nz2 = nz + 2;
    const long long total = (long long)nx * ny * nz;
    const long long stride = (long long)gridDim.x * blockDim.x;

    double local_max = 0.0;

    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         t < total; t += stride) {
        int k = (int)(t % nz);
        long long r = t / nz;
        int j = (int)(r % ny);
        int i = (int)(r / ny) + 1;

        int jj = j + 1;
        int kk = k + 1;

        double x = (gsx + (i - 1)) * hx;
        double y = (gsy + (jj - 1)) * hy;
        double z = (gsz + (kk - 1)) * hz;
        double ref = analytical_dev(x, y, z, kx, ky, kz, ct);
        double err = fabs(u[didx3(i, jj, kk, ny2, nz2)] - ref);

        if (err > local_max)
            local_max = err;
    }

    if (local_max > 0.0)
        atomic_max_double(d_max_error, local_max);
}

/* ------------------------------------------------------------------------- */
/* Host helpers                                                              */
/* ------------------------------------------------------------------------- */

static void grid_partition(int total, int parts, int coord, int *local_N, int *start)
{
    int base = total / parts;
    int rem = total % parts;

    *local_N = base + (coord < rem ? 1 : 0);
    *start = 1 + coord * base + (coord < rem ? coord : rem);    /* +1 to skip boundary cells */
}

static int blocks_for(long long total)
{
    long long blocks = (total + BLOCK_1D - 1) / BLOCK_1D;
    if (blocks < 1)
        blocks = 1;
    if (blocks > 65535)
        blocks = 65535;
    return (int)blocks;
}

static double event_delta(cudaEvent_t start, cudaEvent_t end)
{
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, start, end) != cudaSuccess)
        return 0.0;
    return (double)ms * 1e-3;
}

static void gpu_buffers_alloc(GpuBuffers *gb, GridMeta *gm, cudaStream_t stream)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    size_t total = (size_t)(nx + 2) * (size_t)(ny + 2) * (size_t)(nz + 2);
    size_t bytes = total * sizeof(double);

    CUDA_CHECK(cudaMalloc((void **)&gb->prev, bytes));
    CUDA_CHECK(cudaMalloc((void **)&gb->curr, bytes));
    CUDA_CHECK(cudaMalloc((void **)&gb->next, bytes));

    /* Zero everything: this also gives zero Dirichlet halos in X and Z. */
    CUDA_CHECK(cudaMemsetAsync(gb->prev, 0, bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(gb->curr, 0, bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(gb->next, 0, bytes, stream));

    gb->face_size[0] = ny * nz;
    gb->face_size[1] = nx * nz;
    gb->face_size[2] = nx * ny;

    for (int axis = 0; axis < 3; ++axis) {
        size_t face_bytes = (size_t)2 * (size_t)gb->face_size[axis] * sizeof(double);

        CUDA_CHECK(cudaMalloc((void **)&gb->d_send[axis], face_bytes));
        CUDA_CHECK(cudaMalloc((void **)&gb->d_recv[axis], face_bytes));
        CUDA_CHECK(cudaHostAlloc((void **)&gb->h_send[axis], face_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void **)&gb->h_recv[axis], face_bytes, cudaHostAllocDefault));
    }

    CUDA_CHECK(cudaMalloc((void **)&gb->d_max_error, sizeof(double)));
    CUDA_CHECK(cudaMemsetAsync(gb->d_max_error, 0, sizeof(double), stream));
    CUDA_CHECK(cudaHostAlloc((void **)&gb->h_max_error, sizeof(double), cudaHostAllocDefault));
    *gb->h_max_error = 0.0;

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static void gpu_buffers_free(GpuBuffers *gb)
{
    for (int axis = 0; axis < 3; ++axis) {
        cudaFree(gb->d_send[axis]);
        cudaFree(gb->d_recv[axis]);
        cudaFreeHost(gb->h_send[axis]);
        cudaFreeHost(gb->h_recv[axis]);
    }

    cudaFree(gb->d_max_error);
    cudaFreeHost(gb->h_max_error);

    cudaFree(gb->prev);
    cudaFree(gb->curr);
    cudaFree(gb->next);
}

static void exchange_start(GpuBuffers *gb, GridMeta *gm, double *d_u,
                           cudaStream_t stream, cudaEvent_t *events, int base)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    cudaEventRecord(events[base + 0], stream);

    for (int axis = 0; axis < 3; ++axis) {
        if (gm->neighbours_ranks[axis][0] == MPI_PROC_NULL &&
            gm->neighbours_ranks[axis][1] == MPI_PROC_NULL)
            continue;

        int blocks = blocks_for(2LL * gb->face_size[axis]);
        pack_faces_kernel<<<blocks, BLOCK_1D, 0, stream>>>(d_u, gb->d_send[axis],
                                                          nx, ny, nz, axis);
    }

    cudaEventRecord(events[base + 1], stream);

    for (int axis = 0; axis < 3; ++axis) {
        if (gm->neighbours_ranks[axis][0] == MPI_PROC_NULL &&
            gm->neighbours_ranks[axis][1] == MPI_PROC_NULL)
            continue;

        size_t bytes = (size_t)2 * (size_t)gb->face_size[axis] * sizeof(double);
        CUDA_CHECK(cudaMemcpyAsync(gb->h_send[axis], gb->d_send[axis], bytes,
                                   cudaMemcpyDeviceToHost, stream));
    }

    cudaEventRecord(events[base + 2], stream);

    /* MPI needs the host buffers, so this synchronization is mandatory. */
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int axis = 0; axis < 3; ++axis) {
        int rank_low = gm->neighbours_ranks[axis][0];
        int rank_high = gm->neighbours_ranks[axis][1];

        int tag_low = 100 + axis * 2;
        int tag_high = tag_low + 1;
        int face = gb->face_size[axis];
        int offset = axis * 4;

        MPI_Irecv(gb->h_recv[axis] + face, face, MPI_DOUBLE, rank_high, tag_low,
                  gm->comm, &gb->req[offset + 0]);
        MPI_Irecv(gb->h_recv[axis], face, MPI_DOUBLE, rank_low, tag_high,
                  gm->comm, &gb->req[offset + 2]);
        MPI_Isend(gb->h_send[axis], face, MPI_DOUBLE, rank_low, tag_low,
                  gm->comm, &gb->req[offset + 1]);
        MPI_Isend(gb->h_send[axis] + face, face, MPI_DOUBLE, rank_high, tag_high,
                  gm->comm, &gb->req[offset + 3]);
    }
}

static double exchange_finish(GpuBuffers *gb, GridMeta *gm, double *d_u,
                              cudaStream_t stream, cudaEvent_t *events, int base)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    double wait_start = MPI_Wtime();
    MPI_Waitall(12, gb->req, MPI_STATUSES_IGNORE);
    double wait_time = MPI_Wtime() - wait_start;

    // Recorded after the interior kernel and right before the H2D copy.
    cudaEventRecord(events[base + 4], stream);

    for (int axis = 0; axis < 3; ++axis) {
        if (gm->neighbours_ranks[axis][0] == MPI_PROC_NULL &&
            gm->neighbours_ranks[axis][1] == MPI_PROC_NULL)
            continue;

        size_t bytes = (size_t)2 * (size_t)gb->face_size[axis] * sizeof(double);
        CUDA_CHECK(cudaMemcpyAsync(gb->d_recv[axis], gb->h_recv[axis], bytes,
                                   cudaMemcpyHostToDevice, stream));
    }

    cudaEventRecord(events[base + 5], stream);

    for (int axis = 0; axis < 3; ++axis) {
        int valid_low = (gm->neighbours_ranks[axis][0] != MPI_PROC_NULL);
        int valid_high = (gm->neighbours_ranks[axis][1] != MPI_PROC_NULL);

        if (!valid_low && !valid_high)
            continue;

        int blocks = blocks_for(2LL * gb->face_size[axis]);
        unpack_faces_kernel<<<blocks, BLOCK_1D, 0, stream>>>(d_u, gb->d_recv[axis],
                                                             nx, ny, nz, axis,
                                                             valid_low, valid_high);
    }

    return wait_time;
}

static void launch_interior(double *next, const double *curr, const double *prev,
                            GridMeta *gm, double axx, double ayy, double azz,
                            double tau2, int first_layer, cudaStream_t stream)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    if (nx <= 2 || ny <= 2 || nz <= 2)
        return;

    dim3 block(BLOCK_3D, BLOCK_3D, BLOCK_3D);
    dim3 grid((nz - 2 + BLOCK_3D - 1) / BLOCK_3D,
              (ny - 2 + BLOCK_3D - 1) / BLOCK_3D,
              (nx - 2 + BLOCK_3D - 1) / BLOCK_3D);

    step_interior_kernel<<<grid, block, 0, stream>>>(curr, prev, next,
                                                     nx, ny, nz,
                                                     axx, ayy, azz,
                                                     tau2, first_layer);
}

static void launch_boundary(double *next, const double *curr, const double *prev,
                            GridMeta *gm, double axx, double ayy, double azz,
                            double tau2, int first_layer, cudaStream_t stream)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    for (int axis = 0; axis < 3; ++axis) {
        int total;
        if (axis == 0)
            total = ny * nz;
        else if (axis == 1)
            total = nx * nz;
        else
            total = nx * ny;

        int blocks = blocks_for(total);
        int low_plane = 1;
        int high_plane = gm->local_N[axis];

        step_plane_kernel<<<blocks, BLOCK_1D, 0, stream>>>(curr, prev, next,
                                                           nx, ny, nz,
                                                           axis, low_plane,
                                                           axx, ayy, azz,
                                                           tau2, first_layer);
        step_plane_kernel<<<blocks, BLOCK_1D, 0, stream>>>(curr, prev, next,
                                                           nx, ny, nz,
                                                           axis, high_plane,
                                                           axx, ayy, azz,
                                                           tau2, first_layer);
    }
}

static double compute_layer_error(GpuBuffers *gb, GridMeta *gm,
                                  double kx, double ky, double kz,
                                  double ct, cudaStream_t stream,
                                  cudaEvent_t *events, int base)
{
    int nx = gm->local_N[0];
    int ny = gm->local_N[1];
    int nz = gm->local_N[2];

    CUDA_CHECK(cudaMemsetAsync(gb->d_max_error, 0, sizeof(double), stream));
    error_kernel<<<256, BLOCK_1D, 0, stream>>>(gb->next,
                                               nx, ny, nz,
                                               gm->global_start_index[0],
                                               gm->global_start_index[1],
                                               gm->global_start_index[2],
                                               gm->h.x, gm->h.y, gm->h.z,
                                               kx, ky, kz, ct,
                                               gb->d_max_error);

    cudaEventRecord(events[base + 7], stream);

    CUDA_CHECK(cudaMemcpyAsync(gb->h_max_error, gb->d_max_error, sizeof(double),
                               cudaMemcpyDeviceToHost, stream));
    cudaEventRecord(events[base + 8], stream);

    /* The host value is needed for the reduction, so wait here. */
    CUDA_CHECK(cudaStreamSynchronize(stream));

    return *gb->h_max_error;
}

/* ------------------------------------------------------------------------- */
/* main                                                                      */
/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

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

    GridMeta grid;
    memset(&grid, 0, sizeof(grid));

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

    /* --- GPU setup ------------------------------------------------------- */

    int device_count = 0;
    cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count <= 0) {
        fprintf(stderr, "Rank %d: no CUDA device available (%s).\n",
                world_rank, cudaGetErrorString(dev_err));
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    int device = world_rank % device_count;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    GpuBuffers gb;
    memset(&gb, 0, sizeof(gb));

    double setup_start = MPI_Wtime();

    gpu_buffers_alloc(&gb, &grid, stream);

    /* Nine timing events per time step. */
    size_t event_count = (size_t)9 * (size_t)K;
    cudaEvent_t *events = (cudaEvent_t *)malloc(event_count * sizeof(cudaEvent_t));
    if (!events) {
        fprintf(stderr, "Rank %d: event allocation failed.\n", world_rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    for (size_t i = 0; i < event_count; ++i)
        CUDA_CHECK(cudaEventCreate(&events[i]));

    double setup_time = MPI_Wtime() - setup_start;

    double at_coeff = M_PI * sqrt(1.0 / (L.x * L.x) + 4.0 / (L.y * L.y) + 9.0 / (L.z * L.z));
    double kx = M_PI / L.x;
    double ky = 2.0 * M_PI / L.y;
    double kz = 3.0 * M_PI / L.z;

    double axx = 1.0 / (h.x * h.x);
    double ayy = 1.0 / (h.y * h.y);
    double azz = 1.0 / (h.z * h.z);
    double tau2 = tau * tau;

    if (rank == 0) {
        printf("Starting calculations.\n\n");

        printf("Number of MPI processes : %d\n", world_size);
        printf("MPI topology grid       : %d x %d x %d\n", grid.proc_grid_dims[0], grid.proc_grid_dims[1], grid.proc_grid_dims[2]);
        printf("CUDA devices            : %d\n", device_count);
        printf("CUDA device (rank 0)    : %s (CC %d.%d)\n\n", prop.name, prop.major, prop.minor);

        printf("Grid intervals N        : %d\n", N);
        printf("Domain                  : %.6g x %.6g x %.6g\n", L.x, L.y, L.z);
        printf("Grid step h             : %.6g x %.6g x %.6g\n", h.x, h.y, h.z);
        printf("Simulation time T       : %.6g\n", T);
        printf("Time intervals K        : %d\n", K);
        printf("Time step tau           : %.8g\n", tau);
        printf("Courant number          : %.8g\n\n", cfl);
    }

    MPI_Barrier(grid.comm);
    double start_time = MPI_Wtime();

    /* --- u^0 = phi(x, y, z) ---------------------------------------------- */

    double init_start = MPI_Wtime();
    {
        long long cells = (long long)grid.local_N[0] * grid.local_N[1] * grid.local_N[2];
        int blocks = blocks_for(cells);
        init_u0_kernel<<<blocks, BLOCK_1D, 0, stream>>>(gb.curr,
                                                        grid.local_N[0], grid.local_N[1], grid.local_N[2],
                                                        grid.global_start_index[0],
                                                        grid.global_start_index[1],
                                                        grid.global_start_index[2],
                                                        h.x, h.y, h.z,
                                                        kx, ky, kz, 1.0);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double init_time = MPI_Wtime() - init_start;

    /* --- time integration ------------------------------------------------ */

    double local_max_error = 0.0;
    double comm_time = 0.0;

    for (int n = 0; n < K; ++n) {
        int first_layer = (n == 0);
        int base = n * 9;

        double *src = gb.curr;  /* layer to advance */
        double *old = gb.prev;  /* u^(n-1), unused for u^1 */

        exchange_start(&gb, &grid, src, stream, events, base);
        launch_interior(gb.next, src, old, &grid, axx, ayy, azz, tau2, first_layer, stream);
        
        cudaEventRecord(events[base + 3], stream);

        comm_time += exchange_finish(&gb, &grid, src, stream, events, base);

        launch_boundary(gb.next, src, old, &grid, axx, ayy, azz, tau2, first_layer, stream);
        cudaEventRecord(events[base + 6], stream);

        double tn = tau * (n + 1);
        double ct = cos(at_coeff * tn);
        double layer_error = compute_layer_error(&gb, &grid, kx, ky, kz, ct, stream, events, base);

        if (layer_error > local_max_error)
            local_max_error = layer_error;

        double *tmp = gb.prev;
        gb.prev = gb.curr;
        gb.curr = gb.next;
        gb.next = tmp;
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    double max_error;
    MPI_Reduce(&local_max_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, grid.comm);

    double local_elapsed = MPI_Wtime() - start_time;
    double elapsed;
    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, grid.comm);

    /* --- timing breakdown ------------------------------------------------ */

    double t_pack = 0.0, t_d2h = 0.0, t_interior = 0.0;
    double t_idle = 0.0, t_h2d = 0.0, t_tail = 0.0;
    double t_error = 0.0, t_error_copy = 0.0;

    for (int n = 0; n < K; ++n) {
        int base = n * 9;
        t_pack       += event_delta(events[base + 0], events[base + 1]);
        t_d2h        += event_delta(events[base + 1], events[base + 2]);
        t_interior   += event_delta(events[base + 2], events[base + 3]);
        t_idle       += event_delta(events[base + 3], events[base + 4]);
        t_h2d        += event_delta(events[base + 4], events[base + 5]);
        t_tail       += event_delta(events[base + 5], events[base + 6]);
        t_error      += event_delta(events[base + 6], events[base + 7]);
        t_error_copy += event_delta(events[base + 7], events[base + 8]);
    }

    /* --- finalization ---------------------------------------------------- */

    double finalize_start = MPI_Wtime();

    for (size_t i = 0; i < event_count; ++i)
        cudaEventDestroy(events[i]);
    free(events);

    gpu_buffers_free(&gb);
    CUDA_CHECK(cudaStreamDestroy(stream));

    double finalize_time = MPI_Wtime() - finalize_start;

    if (rank == 0) {
        printf("\nSimulation completed.\n\n");
        printf("Execution time   : %.6f seconds\n", elapsed);
        printf("Maximum error    : %.8e\n", max_error);

        printf("\nTiming breakdown (rank 0):\n");
        printf("  Setup (alloc/events)    : %.6f s\n", setup_time);
        printf("  Initialization (u^0)    : %.6f s\n", init_time);
        printf("  Halo pack               : %.6f s\n", t_pack);
        printf("  Device to host copies   : %.6f s\n", t_d2h);
        printf("  Interior compute        : %.6f s\n", t_interior);
        printf("  Host to device copies   : %.6f s\n", t_h2d);
        printf("  Unpack + boundary       : %.6f s\n", t_tail);
        printf("  MPI exchange (Waitall)  : %.6f s\n", comm_time);
        printf("  Error check (compute)   : %.6f s\n", t_error);
        printf("  Error check (copy)      : %.6f s\n", t_error_copy);
        printf("  GPU idle while waiting  : %.6f s\n", t_idle);
        printf("  Finalization            : %.6f s\n", finalize_time);
        printf("\nNote: the MPI wait is overlapped with the interior compute;\n");
        printf("      GPU idle time is the part of the wait not hidden by compute.\n");
    }

    MPI_Comm_free(&grid.comm);
    MPI_Finalize();

    return EXIT_SUCCESS;
}
