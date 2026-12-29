export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/clang
FLAGS=-O3 -mcpu=native -Wall -Wextra -Wno-deprecated-literal-operator -fno-strict-aliasing -g0
B3=blake3.o blake3_neon.o blake3_portable.o blake3_dispatch.o
GMP ?= $(shell brew --prefix gmp)
export GOTELEMETRY := off
.DELETE_ON_ERROR:
.PHONY: all
all: block mutate

libblock.a: replay/*.go replay/go.mod replay/go.sum overlay.py | tmp
	cd replay && go mod download github.com/ethereum/go-ethereum
	python3 overlay.py
	cd replay && go build -overlay ../tmp/overlay.json -buildmode=c-archive -o ../libblock.a .
mutate: replay/mutate/main.go replay/go.mod replay/go.sum | tmp
	cd replay && go build -o ../mutate ./mutate
block $(B3): | tmp
tmp:
	mkdir -p tmp
block: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3) libblock.a
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) libblock.a -isystem $(GMP)/include $(GMP)/lib/libgmpxx.a $(GMP)/lib/libgmp.a -framework Accelerate -framework Metal -framework Foundation -framework CoreFoundation -framework Security -framework SystemConfiguration -lresolv -o $@
%.o: ../../third_party/blake3/%.c
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@

$(B3): $(wildcard ../../third_party/blake3/*.h)
