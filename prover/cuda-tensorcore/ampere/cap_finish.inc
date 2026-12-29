if (step == last) {
    // The checker kept the preceding column tensor factored.
    // Expand it once, solely for the short final grid.
    if (!tape.prove) {
        auto lanes = prev.coeff.front();
        prev.coeff.resize(prev.c.size());
        for (size_t i = 0; i < prev.c.size(); i++)
            for (int k = 0; k < D; k++)
                prev.coeff[i][k] = lanes[k] * prev.columns.at(i);
    }
    l.q.resize(size_t(l.cols) * height[last]);
    equations(step, prev, nullptr, blocks);
    for (int i = 0; i < int(bank.size()); ++i)
        addField(&l.q[bankCol * height[last] + i * 24], 8, bankWeight[i]);
    int tries = cap.finish(tape.prove, tape.h.digest(), l.q, l.target + bankTarget, tape.buf, tape.pos);
    tape.end();
    return tries;
}
