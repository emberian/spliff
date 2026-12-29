# Include after the application rules so their source remains the first
# prerequisite. Switching modes invalidates the C++ executables only.
MODE_DIR ?= build
MODE_TARGETS ?= $(PROVER) verify
MODE_STAMPS := $(MODE_DIR)/.quick $(MODE_DIR)/.release
EXTRA_CLEAN += $(MODE_STAMPS)

.PHONY: quick
quick: all

ifneq ($(filter quick,$(MAKECMDGOALS)),)
CXXFLAGS := $(subst -O3,-O1,$(CXXFLAGS))
MODE_STAMP := $(MODE_DIR)/.quick
else
MODE_STAMP := $(MODE_DIR)/.release
endif

$(MODE_TARGETS): $(MODE_STAMP) ../../prover/apple-metal/build_mode.mk
$(MODE_STAMP): | $(MODE_DIR)
	$(RM) $(MODE_STAMPS)
	touch $@
