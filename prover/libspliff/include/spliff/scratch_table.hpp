#pragma once
#include "common.hpp"

namespace spliff {

// A table the prover or the checker fills once and reads back. It is held
// in memory. `zero` keeps a second argument that used to ask for a file.
template <class T> class ScratchTable {
    vector<T> memory;

  public:
    ScratchTable() = default;
    ScratchTable(const ScratchTable &) = delete;
    ScratchTable &operator=(const ScratchTable &) = delete;
    ScratchTable(ScratchTable &&) = default;
    ScratchTable &operator=(ScratchTable &&) = default;
    void clear() { vector<T>().swap(memory); }
    void zero(size_t n, bool = false) {
        clear();
        memory.resize(n);
    }
    bool spilled() const { return false; }
    size_t size() const { return memory.size(); }
    T &operator[](size_t i) { return memory[i]; }
    const T &operator[](size_t i) const { return memory[i]; }
    vector<T> &resident() { return memory; }
};
} // namespace spliff
