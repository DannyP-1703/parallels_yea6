
CC = gcc
MPICC ?= mpicc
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


MPI_MODULE_CANDIDATES = mpi/openmpi-x86_64 SpectrumMPI mpi/mpich/4.3.0

# Pick the first available module unless mpicc is already in PATH.
# Override with: make MPI_MODULE=mpi/mpich/4.3.0
MPI_MODULE ?= $(shell \
	if command -v $(MPICC) >/dev/null 2>&1; then \
		:; \
	else \
		for m in $(MPI_MODULE_CANDIDATES); do \
			if module -t avail "$$m" 2>/dev/null | grep -qxF "$$m"; then \
				echo "$$m"; break; \
			fi; \
		done; \
	fi)

LOAD_MPI = $(if $(strip $(MPI_MODULE)),module load $(MPI_MODULE) &&)

HYBRID_TARGET = $(BIN_DIR)/hybrid
HYBRID_SRC = hybrid.c

NVCC = nvcc
ARCH = sm_60
HOST_COMP = mpicc
CUDA_SRC = cuda.cu
CUDA_TARGET = $(BIN_DIR)/cuda
NVCCFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -Xcompiler -Wall,-Wextra
CUDA_LDLIBS = -lm

HAVE_NVCC := $(shell command -v $(NVCC) 2>/dev/null)
ifeq ($(HAVE_NVCC),)
ALL_TARGETS = sequential omp mpi hybrid
else
ALL_TARGETS = sequential omp mpi hybrid cuda
endif

.PHONY: all clean sequential omp mpi hybrid cuda load_mpi_module

all: $(ALL_TARGETS)

sequential: $(SEQ_TARGET)
omp: $(OMP_TARGET)
mpi: $(MPI_TARGET)
hybrid: $(HYBRID_TARGET)
cuda: $(CUDA_TARGET)

load_mpi_module:
	@echo "MPI_MODULE=$(MPI_MODULE)"

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(SEQ_TARGET): $(SEQ_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(OMP_TARGET): $(OMP_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@ $(LDLIBS)

$(MPI_TARGET): $(MPI_SRC) | $(BIN_DIR)
	$(LOAD_MPI)$(MPICC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(HYBRID_TARGET): $(HYBRID_SRC) | $(BIN_DIR)
	$(LOAD_MPI)$(MPICC) $(CFLAGS) $(OMPFLAGS) $< -o $@ $(LDLIBS)

$(CUDA_TARGET): $(CUDA_SRC) | $(BIN_DIR)
	$(LOAD_MPI)$(NVCC) $(NVCCFLAGS) $< -o $@ $(CUDA_LDLIBS)

clean:
	rm -f $(SEQ_TARGET) $(OMP_TARGET) $(MPI_TARGET) $(HYBRID_TARGET) $(CUDA_TARGET)
