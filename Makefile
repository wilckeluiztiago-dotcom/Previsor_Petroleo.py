# Makefile para StatisLT
# Autor: Luiz Tiago Wilcke

CC = gcc
CFLAGS = -Wall -O3 -march=native -fPIC -std=c11
LDFLAGS = -shared -lm
TARGET = libStatisLT.so
SRC = StatisLT.c
HEADER = StatisLT.h

.PHONY: all clean debug release

all: release

release: CFLAGS += -DNDEBUG
release: $(TARGET)

debug: CFLAGS += -g -O0
debug: $(TARGET)

$(TARGET): $(SRC) $(HEADER)
	$(CC) $(CFLAGS) $(SRC) $(LDFLAGS) -o $(TARGET)
	@echo "Biblioteca $(TARGET) compilada com sucesso!"

clean:
	rm -f $(TARGET) *.o
	@echo "Arquivos limpos!"

install: $(TARGET)
	cp $(TARGET) /usr/local/lib/
	cp $(HEADER) /usr/local/include/
	ldconfig
	@echo "StatisLT instalado em /usr/local/lib/"

test: $(TARGET)
	@echo "Executando testes da biblioteca..."
	python3 -c "import ctypes; lib = ctypes.CDLL('./$(TARGET)'); print('Biblioteca carregada com sucesso!')"
