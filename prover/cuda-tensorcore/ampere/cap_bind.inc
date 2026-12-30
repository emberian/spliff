if (step == last) {
    // The first prefix is the host mask bank. Every later payload
    // was written to the terminal grid by the preceding CUDA hop.
    u64 grid = 0;
    if (tape.prove) {
        v.resize(n * h);
        if (off && engine.device)
            grid = engine.device->prefix(off, v);
    }
    array<u8, compact36::Opening::rootBytes> bytes{};
    if (!tape.prove)
        tape.data(bytes.data(), bytes.size());
    // Column alignment is a storage convention. Bind only the logical
    // payload, rounded to a ring, with the original equation offset.
    int used = ceildiv(len, D) * D;
    cap.append(tape.prove, v.data(), used, off * h, 2, bytes.data(), grid, h, responseN);
    if (tape.prove)
        tape.data(bytes.data(), bytes.size());
} else {
    if (tape.prove && !engine.device) {
        m.x = std::move(v);
        m.x.resize(n * h);
    }
    images(step, m.x.data(), off, n);
}
