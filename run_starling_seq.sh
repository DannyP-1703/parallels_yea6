#!/usr/bin/env bash

mkdir -p logs

# Grid sizes
grids=(128 256 512)

# L = 1

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=seq_L1
#SBATCH --partition=high
#SBATCH --time=00:02:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --output=logs/seq_starl_L1.%j.out
#SBATCH --error=logs/seq_starl_L1.%j.err

set -e

for N in ${grids[*]}; do
    srun ./bin/sequential "\${N}" 1 1 1
done
EOF


# L = pi
sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=seq_Lpi
#SBATCH --partition=high
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --output=logs/seq_starl_Lpi.%j.out
#SBATCH --error=logs/seq_starl_Lpi.%j.err

set -e

for N in ${grids[*]}; do
    srun ./bin/sequential "\${N}"
done
EOF
