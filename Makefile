
CC = gcc
CFLAGS = -O3 -std=c11 -Wall -Wextra
OMPFLAGS = -fopenmp
LDLIBS = -lm

BIN_DIR = bin

SEQ_SRC = sequential.c
SEQ_TARGET = $(BIN_DIR)/sequential

OMP_SRC = openmp.c
OMP_TARGET = $(BIN_DIR)/openmp

.PHONY: all clean sequential parallel

all: sequential parallel

sequential: $(SEQ_TARGET)

parallel: $(OMP_TARGET)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(SEQ_TARGET): $(SEQ_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

$(OMP_TARGET): $(OMP_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@ $(LDLIBS)

clean:
	rm -f $(SEQ_TARGET) $(OMP_TARGET)
