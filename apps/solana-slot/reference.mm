// Independent differential run with the stock engine and stock portable interpreter.
// No witness callbacks, batching changes, or disabled fast paths.
#include "base.hpp"
struct Counters {
    u64 retired = 0, sys = 0;
};
static int original(void *user, TrjittSimFrameInfo *f) {
    auto &s = *static_cast<Counters *>(user);
    auto c = f->ctx;
    TrjittSimdStats n{};
    auto rc = trjitt_simd_exec_batch(f->program, &c, 1, TRJITT_SIMD_BACKEND_PORTABLE, &n);
    f->stack_dirty = c->stack_len;
    f->heap_dirty = c->heap_len;
    s.retired += n.lane_insns_retired;
    s.sys += n.syscall_dispatches;
    return rc;
}
int main(int argc, char **argv) {
    try {
        checkLock();
        require(argc == 4, "reference SLOT PUBLIC DIR");
        auto raw = readFile(argv[1]);
        Bank b(raw);
        File pub(argv[2], true);
        Public expected;
        expected.io(pub);
        string dir = argv[3];
        std::ofstream txlog(dir + "/transactions.tsv"), changes(dir + "/accounts.tsv");
        Counters s;
        TrjittSimExecHooks hook{&s, original, nullptr};
        trjitt_sim_worker_set_exec_hooks(b.worker, &hook);
        txlog << "index\tsignatures\tfee\tcu\tretired\tcpi\terror\tinstruction\tcustom\tprogram\n";
        u64 cpi = 0;
        u32 q = 0;
        Hash outcomes("slot/transaction-summary");
        for (auto &w : b.txs) {
            Tx tx(w);
            auto &x = tx.x;
            TrjittSimOptions o{};
            o.sig_verify = o.check_blockhash = o.collect_inner_ixs = o.collect_logs = 1;
            o.requested_accounts = x.static_accounts;
            o.requested_accounts_len = x.static_accounts_len;
            vector<TrjittSimAccountUpdate> state;
            for (auto &[k, a] : b.dirty) {
                auto &v = b.accounts.at(k);
                state.push_back(
                    {k.data(), v.owner.data(), v.lam, v.data.data(), v.data.size(), UINT64_MAX, v.exec});
            }
            TrjittSimResult r{};
            u64 before = s.retired;
            require(!trjitt_sim_transaction_with_state(b.worker, &x, &o, state.data(), state.size(), &r),
                    "stock transaction");
            require(r.post_account_count == x.static_accounts_len &&
                        r.fee_lamports == 5000 * x.num_required_signatures,
                    "stock result");
            cpi += r.inner_ix_count;
            b.claim.cus += r.units_consumed;
            b.sigs += x.num_required_signatures;
            b.fees += r.fee_lamports;
            b.failed += bool(r.err.kind);
            b.rolled += r.err.kind && r.err.ix_index;
            char prog[48];
            trjitt_sim_base58_encode32(x.static_accounts[x.instructions[0].program_id_index], prog);
            txlog << q++ << "\t" << unsigned(x.num_required_signatures) << "\t" << r.fee_lamports << "\t"
                  << r.units_consumed << "\t" << s.retired - before << "\t" << r.inner_ix_count << "\t"
                  << r.err.kind << "\t" << r.err.ix_index << "\t" << r.err.custom_code << "\t" << prog
                  << "\n";
            recordResult(outcomes, r);
            for (u32 j = 0; j < r.post_account_count; j++) {
                auto &p = r.post_accounts[j];
                if (!p.exists)
                    continue;
                Account v{get<PK>(p.owner), p.lamports, p.executable, {}};
                if (p.data_len)
                    v.data.assign(p.data, p.data + p.data_len);
                PK k = get<PK>(p.pubkey);
                if (v != b.accounts.at(k))
                    b.replace(k, std::move(v));
            }
            trjitt_sim_result_clear(&r);
        }
        b.freeze();
        require(b.claim == expected, "stock public state");
        changes << "key\towner\tbytes\tpre_lamports\tpost_lamports\tpre_tokens\tpost_tokens\tpre_data_"
                   "sha256\tpost_data_sha256\n";
        for (auto &[k, old] : b.dirty) {
            const auto &v = b.accounts.at(k);
            if (v == old)
                continue;
            char key[48], owner[48];
            trjitt_sim_base58_encode32(k.data(), key);
            trjitt_sim_base58_encode32(v.owner.data(), owner);
            changes << key << "\t" << owner << "\t" << v.data.size() << "\t" << old.lam << "\t" << v.lam
                    << "\t";
            if (v.data.size() == 165)
                changes << get<u64>(&old.data[64]) << "\t" << get<u64>(&v.data[64]);
            else
                changes << "-\t-";
            changes << "\t" << hexstr(sha(old.data.data(), old.data.size())) << "\t"
                    << hexstr(sha(v.data.data(), v.data.size())) << "\n";
        }
        require(txlog.good() && changes.good(), "output tables");
        std::cout << "{\"retired\":" << s.retired << ",\"sys\":" << s.sys << ",\"tx\":" << q
                  << ",\"cpi\":" << cpi << ",\"cus\":" << b.claim.cus << ",\"failed\":" << b.failed
                  << ",\"fees\":" << b.fees << ",\"post\":\"" << hexstr(b.claim.post) << "\",\"outcomes\":\""
                  << hexstr(outcomes.digest()) << "\"}\n";
    } catch (std::exception &e) {
        fprintf(stderr, "REJECT %s\n", e.what());
        return 1;
    }
}
