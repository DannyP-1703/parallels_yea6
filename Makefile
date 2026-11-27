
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
MPI_MODULE = mpi/mpich/4.3.0
MPI_MODULE = #mpi/openmpi-x86_64

.PHONY: all clean sequential omp mpi

all: sequential omp mpi

sequential: $(SEQ_TARGET)

omp: $(OMP_TARGET)

mpi: $(MPI_TARGET)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(SEQ_TARGET): $(SEQ_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(OMP_TARGET): $(OMP_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@ $(LDLIBS)

$(MPI_TARGET): $(MPI_SRC) | $(BIN_DIR)
	bash -c "module load $(MPI_MODULE)";
	$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

clean:
	rm -f $(SEQ_TARGET) $(OMP_TARGET) $(MPI_TARGET)
