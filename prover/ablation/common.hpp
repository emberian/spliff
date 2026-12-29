#pragma once
#include <spliff/measure.hpp>

// scripts/verify_params.py reads the default profile from both drivers.
namespace profile {
using spliff::u32;
constexpr int K = 256, T = 18;
constexpr u32 P[] = {2147483137, 2147478017};
static_assert(K == spliff::WorkloadShape{}.K && T == spliff::WorkloadShape{}.T);
static_assert(P[0] == spliff::P_B4[0] && P[1] == spliff::P_B4[1]);
} // namespace profile
