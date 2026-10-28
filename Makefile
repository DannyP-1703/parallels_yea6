
CC = gcc
CFLAGS = -O3 -std=c17 -Wall -Wextra
LDLIBS = -lm

TARGET = bin/sequential
SRC = sequential.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p bin
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDLIBS)

clean:
	rm -f $(TARGET)
