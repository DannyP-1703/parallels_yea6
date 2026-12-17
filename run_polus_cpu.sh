#!/usr/bin/env bash

mkdir -p logs

grids=(128 256 512 768 960)

for L_label in 1 pi; do
    if [[ "${L_label}" == "1" ]]; then
        L_ARGS="1 1 1"
    else
        L_ARGS=""
    fi

    # OpenMP: 160 threads on 20 physical cores.
    bsub <<EOF
#BSUB -J "openmp_L${L_label}_threads_160"
#BSUB -q short
#BSUB -W 00:15
#BSUB -x
#BSUB -R "affinity[core(20)]"
#BSUB -o "logs/openmp_L${L_label}_threads_160.%J.out"
#BSUB -e "logs/openmp_L${L_label}_threads_160.%J.err"

OMP_NUM_THREADS=160
for N in ${grids[*]}; do
    /polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp "\${N}" ${L_ARGS}
done
EOF

    # MPI: 20 processes, one per physical core.
    bsub <<EOF
#BSUB -J "mpi_L${L_label}_procs_20"
#BSUB -q short
#BSUB -W 00:15
#BSUB -n 20
#BSUB -x
#BSUB -R "span[hosts=1]"
#BSUB -R "affinity[core(1)]"
#BSUB -o "logs/mpi_L${L_label}_procs_20.%J.out"
#BSUB -e "logs/mpi_L${L_label}_procs_20.%J.err"

module load SpectrumMPI

for N in ${grids[*]}; do
    mpiexec -n 20 --report-bindings ./bin/mpi "\${N}" ${L_ARGS}
done
EOF

    # Hybrid MPI+OpenMP: 20 processes x 8 threads = 160 threads.
    bsub <<EOF
#BSUB -J "hybrid_L${L_label}_procs_20_threads_8"
#BSUB -q short
#BSUB -W 00:15
#BSUB -n 20
#BSUB -x
#BSUB -R "span[hosts=1]"
#BSUB -R "affinity[core(1)]"
#BSUB -o "logs/hybrid_L${L_label}_procs_20_threads_8.%J.out"
#BSUB -e "logs/hybrid_L${L_label}_procs_20_threads_8.%J.err"

module load SpectrumMPI

export OMP_NUM_THREADS=8
export OMP_PROC_BIND=close
export OMP_PLACES=threads
for N in ${grids[*]}; do
    mpiexec -n 20 --report-bindings ./bin/hybrid "\${N}" ${L_ARGS}
done
EOF
done
