# All generated files live outside the checkout.
OUT ?= $(HOME)/.cache/spliff/mxu_pm60.so
CXX ?= c++
PYTHON ?= python3
OPENSSL ?= $(shell pkg-config --variable=prefix openssl)
ifneq ($(OPENSSL),)
CPPFLAGS += -I$(OPENSSL)/include
LDFLAGS += -L$(OPENSSL)/lib
endif

$(OUT): mxu_cpu.cpp mxu_tables.S prepare_cpu.py tpu_mxu_prover.py mxu_cpu.py
	mkdir -p "$(@D)"
	@set -e; dir=$$(mktemp -d "$(@D)/build.XXXXXXXX"); \
	  trap 'rm -f "$$dir/mxu_tables.bin" "$$dir/mxu_tables.o" "$$dir/mxu_cpu.so"; rmdir "$$dir"' EXIT; \
	  MXU_CPU= MXU_SETUP=1 $(PYTHON) -B prepare_cpu.py "$$dir/mxu_tables.bin"; \
	  (cd "$$dir" && $(CXX) -c "$(CURDIR)/mxu_tables.S" -o mxu_tables.o); \
	  $(CXX) -std=c++17 -O3 -pthread -fPIC -shared $(CPPFLAGS) mxu_cpu.cpp "$$dir/mxu_tables.o" $(LDFLAGS) -lcrypto -o "$$dir/mxu_cpu.so"; \
	  mv "$$dir/mxu_cpu.so" "$@"
