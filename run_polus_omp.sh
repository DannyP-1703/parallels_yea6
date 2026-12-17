mkdir -p logs

bsub <<EOF
#BSUB -J "seq_L1"
#BSUB -q short
#BSUB -m "polus-c4-ib"
#BSUB -W 00:15
#BSUB -o "logs/seq_L1.%J.out"
#BSUB -e "logs/seq_L1.%J.err"
./bin/sequential 128 1 1 1
./bin/sequential 256 1 1 1
./bin/sequential 512 1 1 1
EOF

bsub <<EOF
#BSUB -J "seq_Lpi"
#BSUB -q short
#BSUB -m "polus-c4-ib"
#BSUB -W 00:15
#BSUB -o "logs/seq_Lpi.%J.out"
#BSUB -e "logs/seq_Lpi.%J.err"
./bin/sequential 128
./bin/sequential 256
./bin/sequential 512
EOF

for threads in 2 4 8 12 16 20 40 80 160 ; do
    cores=$(( threads < 20 ? threads : 20 ))
    
    bsub <<EOF
#BSUB -J "openmp_L1_threads_${threads}"
#BSUB -q short
#BSUB -m "polus-c4-ib"
#BSUB -W 00:15
#BSUB -o "logs/openmp_L1_threads_${threads}.%J.out"
#BSUB -e "logs/openmp_L1_threads_${threads}.%J.err"
#BSUB -R "affinity[core(${cores})]"
OMP_NUM_THREADS=${threads}
/polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp 128 1 1 1
/polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp 256 1 1 1
/polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp 512 1 1 1
EOF

    bsub <<EOF
#BSUB -J "openmp_Lpi_threads_${threads}"
#BSUB -q short
#BSUB -m "polus-c4-ib"
#BSUB -W 00:15
#BSUB -o "logs/openmp_Lpi_threads_${threads}.%J.out"
#BSUB -e "logs/openmp_Lpi_threads_${threads}.%J.err"
#BSUB -R "affinity[core(${cores})]"
OMP_NUM_THREADS=${threads}
/polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp 128
/polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp 256
/polusfs/lsf/openmp/launchOpenMP.py ./bin/openmp 512
EOF

done
