DRIVER := ablation
include ../libspliff/driver.mk
tmp/$(DRIVER): common.hpp

# Both arms proved once on one statement, verified cold by the standalone
# verifier, then bit-flipped. No timing is taken from this target.
CONE ?= sha256
K ?= 256
INSTANCES ?= 16384
CASE := tmp/smoke/$(CONE)-$(INSTANCES)-K$(K)
RUN := tmp/ablation --cone ../cones/$(CONE).cone --k $(K) --instances $(INSTANCES)
smoke: all
	rm -rf tmp/smoke
	$(RUN) --trials 1 --no-warmup --out tmp/smoke
	for f in B C; do \
	    tmp/spliff_verify $(CASE).public $(CASE)-$$f.spliff && \
	    $(TAMPER) --public $(CASE).public --proof $(CASE)-$$f.spliff --samples 24 --multi 5 -- tmp/spliff_verify --quiet || exit 1; \
	done
	rm -rf tmp/smoke

# The full gauntlet, statement flips included. Several minutes per proof.
.PHONY: tamper
tamper: all
	rm -rf tmp/tamper
	$(RUN) --trials 1 --no-warmup --out tmp/tamper
	for f in B C; do \
	    $(TAMPER) --public $(subst smoke,tamper,$(CASE)).public --proof $(subst smoke,tamper,$(CASE))-$$f.spliff --samples 256 --multi 64 --tamper-public -- tmp/spliff_verify --quiet || exit 1; \
	done
	rm -rf tmp/tamper
