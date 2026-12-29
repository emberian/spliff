#pragma once
#include "regions.hpp"

// Direct account transfers. The record keeps the existing payment ABI, but
// account IDs are the addresses themselves. No EVM program or storage layout
// participates in this relation.
static void paymentCore(Dag &d) {
    for (int party : {0, 4}) {
        auto address = d.wide(party);
        d.same(address[3], Word{});
        d.same(Dag::shifted(address[2], 2, 32), Word{});
        d.same(d.wide(44 + party), address);
    }
    d.same(d.equal(d.wide(0), d.wide(4)), 0);
    for (int slot : {8, 52, 56})
        d.same(d.equal(d.wide(slot), {}), 0);
    auto amount = d.wide(8);
    Bit borrow;
    d.same(d.u256_sub(d.wide(52), amount, &borrow), d.wide(60));
    d.same(borrow, 0);
    d.same(d.u256_add(d.wide(56), amount), d.wide(64));

    // Preserve the transfer interface and fixed fee as input constraints.
    d.same(d.wide(12), {});
    d.same(d.input(16), Dag::constant(0xa9059cbb));
    d.same(d.input(19), Dag::constant(1));
    d.same(d.sub64(d.input(17), Dag::constant(12862), &borrow), d.input(18));
    d.same(borrow, 0);
}
