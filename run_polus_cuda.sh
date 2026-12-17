#!/usr/bin/env bash

mkdir -p logs

for L_label in 1 pi; do
    if [[ "${L_label}" == "1" ]]; then
        L_ARGS="1 1 1"
    else
        L_ARGS=""
    fi

    for gpus in 1 2; do
        if [[ "${gpus}" == "1" ]]; then
            cuda_grids=(128 256 512 768)
        else
            cuda_grids=(128 256 512 768 960)
        fi

        bsub <<EOF
#BSUB -J "cuda_L${L_label}_gpus_${gpus}"
#BSUB -q short
#BSUB -W 00:15
#BSUB -n ${gpus}
#BSUB -gpu "num=${gpus}:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -o "logs/cuda_L${L_label}_gpus_${gpus}.%J.out"
#BSUB -e "logs/cuda_L${L_label}_gpus_${gpus}.%J.err"

module load SpectrumMPI

for N in ${cuda_grids[*]}; do
    mpiexec -n ${gpus} ./bin/cuda "\${N}" ${L_ARGS}
done
EOF
    done
done
