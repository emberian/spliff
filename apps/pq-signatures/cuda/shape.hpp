#pragma once
struct Shape {
    Kind kind;
    bool sim = false, blake;
    int n, lanes = 1, inputs = 832, outputs = 256, m, bits = 15, words = 1;
    explicit Shape(Kind k) : kind(k), blake(k == BLAKE), n(blake ? 18176 : 26880), m(n) {}
    int blocks() const { return (m + H - 1) / H; }
    size_t stride() const { return size_t(blocks()) * H / 32; }
    int count() const { return K; }
};
struct Statement : Shape {
    vector<u16> pub;
    vector<u8> records;
    explicit Statement(Kind kind) : Shape(kind), records((kind == SHA16 ? 64 : 1408) * 68) {}
};
