#!/usr/bin/env bash

mkdir -p logs

# MPI process counts to test
processes=(1 4 8 16 32 48)

# Grid sizes
grids=(128 256 512)

# L = 1
echo "Domain length: L=1"
for np in "${processes[@]}"; do
    echo "MPI processes: ${np}"

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=mpi_L1_procs_${np}
#SBATCH --partition=high
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${np}
#SBATCH --threads-per-core=1
#SBATCH --output=logs/mpi_L1_procs_${np}.%j.out
#SBATCH --error=logs/mpi_L1_procs_${np}.%j.err

set -e

for N in ${grids[*]}; do
    srun --ntasks=${np} ./bin/mpi "\${N}" 1 1 1
done
EOF

done


# L = pi
echo "Domain length: L=pi"
for np in "${processes[@]}"; do
    echo "MPI processes: ${np}"

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=mpi_Lpi_procs_${np}
#SBATCH --partition=high
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${np}
#SBATCH --threads-per-core=1
#SBATCH --output=logs/mpi_Lpi_procs_${np}.%j.out
#SBATCH --error=logs/mpi_Lpi_procs_${np}.%j.err

set -e

for N in ${grids[*]}; do
    srun --ntasks=${np} ./bin/mpi "\${N}"
done
EOF

done