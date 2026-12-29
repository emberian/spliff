// Included by the instrumented C engine, next to trjitt's field routines.
// Certify the quadratic character with a square root. For p = 5 mod 8,
// 2 is nonsquare. Multiplying a nonzero nonsquare by 2 makes it square.
int pda_witness(const uint8_t *digest, int off, uint8_t out[8][32]) {
    SimFe25519 y;
    uint8_t sign;
    if (!sim_fe_from_bytes_canonical(digest, &y, &sign))
        return off ? 0 : -1;
    SimFe25519 y2 = sim_fe_sq(y), d = sim_fe_d(), dy2 = sim_fe_mul(d, y2);
    SimFe25519 v = sim_fe_add(dy2, sim_fe_one());
    SimFe25519 u = sim_fe_sub(y2, sim_fe_one());
    if (sim_fe_is_zero(v))
        return -1;
    if (sim_fe_is_zero(u) && off != sign)
        return -1;
    if (off)
        u = sim_fe_add(u, u);
    SimFe25519 v3 = sim_fe_mul(sim_fe_sq(v), v);
    SimFe25519 v7 = sim_fe_mul(sim_fe_sq(v3), v);
    SimFe25519 x = sim_fe_mul(sim_fe_mul(u, v3), sim_fe_pow_p58(sim_fe_mul(u, v7)));
    if (!sim_fe_eq(sim_fe_mul(v, sim_fe_sq(x)), u))
        x = sim_fe_mul(x, sim_fe_sqrtm1());
    SimFe25519 values[8] = {y, y2, d, dy2, v, x, sim_fe_sq(x), u};
    for (int i = 0; i < 8; i++)
        sim_fe_to_bytes(values[i], out[i]);
    return 1;
}
