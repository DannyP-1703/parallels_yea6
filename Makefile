
CC = gcc
MPICC = mpicc
CFLAGS = -O3 -std=c11 -Wall -Wextra
OMPFLAGS = -fopenmp
LDLIBS = -lm

BIN_DIR = bin

SEQ_SRC = sequential.c
SEQ_TARGET = $(BIN_DIR)/sequential

OMP_SRC = openmp.c
OMP_TARGET = $(BIN_DIR)/openmp

MPI_SRC = mpi.c
MPI_TARGET = $(BIN_DIR)/mpi
# MPI_MODULE = mpi/mpich/4.3.0
MPI_MODULE = mpi/openmpi-x86_64

HYBRID_TARGET = $(BIN_DIR)/hybrid
HYBRID_SRC = hybrid.c

.PHONY: all clean sequential omp mpi hybrid load_mpi_module

all: sequential omp mpi hybrid

sequential: $(SEQ_TARGET)
omp: $(OMP_TARGET)
mpi: $(MPI_TARGET)
hybrid: $(HYBRID_TARGET)

load_mpi_module:
	module load $(MPI_MODULE)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(SEQ_TARGET): $(SEQ_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(OMP_TARGET): $(OMP_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@ $(LDLIBS)

$(MPI_TARGET): $(MPI_SRC) | $(BIN_DIR)
	module load $(MPI_MODULE) && $(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(HYBRID_TARGET): $(HYBRID_SRC) | $(BIN_DIR)
	module load $(MPI_MODULE) && $(MPICC) $(CFLAGS) $(OMPFLAGS) $< -o $@ $(LDLIBS)

clean:
	rm -f $(SEQ_TARGET) $(OMP_TARGET) $(MPI_TARGET) $(HYBRID_TARGET)
