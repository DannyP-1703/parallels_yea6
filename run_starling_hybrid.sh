#!/usr/bin/env bash

mkdir -p logs

# MPI process counts to test
processes=(1 2 4 6 8 12 16 24 48)
threads=(1 2 4 6 8 12 16 24 48)

# Grid sizes
grids=(128 256 512)

# L = 1
echo "Domain length: L=1"
for np in "${processes[@]}"; do
    for nt in "${threads[@]}"; do
        if (( np * nt < 4 || np * nt > 48 )); then
            continue
        fi
        echo "MPI processes: ${np}"
        echo "OMP threads: ${nt}"

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=hybrid_L1_procs_${np}_threads_${nt}
#SBATCH --partition=high
#SBATCH --time=00:02:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${np}
#SBATCH --cpus-per-task=${nt}
#SBATCH --threads-per-core=1
#SBATCH --output=logs/hybrid_L1_procs_${np}_threads_${nt}.%j.out
#SBATCH --error=logs/hybrid_L1_procs_${np}_threads_${nt}.%j.err

set -e

export OMP_NUM_THREADS=${nt}
export OMP_PROC_BIND=close
export OMP_PLACES=cores

for N in ${grids[*]}; do
    srun --ntasks=${np} --cpus-per-task=${nt} --cpu-bind=cores ./bin/hybrid "\${N}" 1 1 1
done
EOF

    done
done

# L = pi
echo "Domain length: L=pi"
for np in "${processes[@]}"; do
    for nt in "${threads[@]}"; do
        if (( np * nt < 4 || np * nt > 48 )); then
            continue
        fi
        echo "MPI processes: ${np}"
        echo "OMP threads: ${nt}"

        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=hybrid_Lpi_procs_${np}_threads_${nt}
#SBATCH --partition=high
#SBATCH --time=00:02:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${np}
#SBATCH --cpus-per-task=${nt}
#SBATCH --threads-per-core=1
#SBATCH --output=logs/hybrid_Lpi_procs_${np}_threads_${nt}.%j.out
#SBATCH --error=logs/hybrid_Lpi_procs_${np}_threads_${nt}.%j.err

set -e

export OMP_NUM_THREADS=${nt}
export OMP_PROC_BIND=close
export OMP_PLACES=cores

for N in ${grids[*]}; do
    srun --ntasks=${np} --cpus-per-task=${nt} --cpu-bind=cores ./bin/hybrid "\${N}"
done
EOF

    done
done