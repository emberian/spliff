if (step == last) {
    // The first prefix is the host mask bank. Every later payload
    // was written to the terminal grid by the preceding CUDA hop.
    if (tape.prove) {
        v.resize(n * h);
        if (off && engine.device)
            engine.device->prefix(off, v);
    }
    array<u8, compact36::Opening::rootBytes> bytes{};
    if (!tape.prove)
        tape.data(bytes.data(), bytes.size());
    cap.append(tape.prove, v.data(), n * h, off * h, 2, bytes.data());
    if (tape.prove)
        tape.data(bytes.data(), bytes.size());
} else {
    if (tape.prove && !engine.device) {
        m.x = std::move(v);
        m.x.resize(n * h);
    }
    images(step, m.x.data(), off, n);
}
