#pragma once
#include "common.hpp"
#include "relation.hpp"
using opt::Shape, opt::Dag, opt::Kind;
struct Statement : Shape {
    vector<u64> pub;
    vector<u32> anchor;
    explicit Statement(Kind k) : Shape(k), pub(iosize()), anchor(prefix ? K * 2048 : 0) {}
};
