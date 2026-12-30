#define CAP_EMBEDDED
// The verifier uses the CPU adjoint and shared R36 cascade. It never
// initializes Metal, loads a descriptor from disk or calls the VM.
#include "slot_outer.hpp"

extern "C" bool slot_verify_rows(const slot::Claim *claim, const uint8_t *data, size_t len) {
    try {
        if (len >= paired::wireLimit || len < 36)
            return false;
        slot::RowWire proof;
        proof.buf.assign(data, data + len);
        slot::prove_or_verify(*claim, proof, 0, {}, nullptr, nullptr, nullptr);
        return true;
    } catch (const std::exception &e) {
        fprintf(stderr, "opening: %s\n", e.what());
        return false;
    }
}
