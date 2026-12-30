#include "protocol_engine.hpp"

using namespace zkevm;

// Positive control for the wire and both sides of the cascade. A small
// synthetic configuration keeps the slot arrays within workstation memory.
// Never serialize a test key or write a proof or public statement to disk.
int main() {
    try {
        OsakaVk vk;
        vk.cfgDigest = Hash("osaka/test/cascade/v4").digest();
        PublicStatement96 pub{};
        pub.cfgDigest = vk.cfgDigest;
        pub.blockHash[0] = 1;
        array<TableRowBuffer,OsakaVk::NUM_TABLES> rows;
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            auto &table = vk.tables[t];
            table.name = "test";
            table.n = t == 2 ? 513 : 5;
            table.hintCount = 3;
            table.wbase = 2;
            table.base = table.n + table.wbase;
            for (u32 i = 0; i < table.n; ++i) {
                table.gates.push_back({GateKind::InputHint,{i%3}});
                table.rows.push_back(i+table.wbase);
            }
            table.busPorts = {{1,true,{2},{3,4}}, {1,false,{2},{3,4}}};
            if (t==3) table.busPorts.push_back({2,true,{0},{2}});
            rows[t].init(table.hintCount);
            rows[t].fillRows(t == 2 ? 16385 : 129, [t](size_t i, u64 *row) {
                row[0] = (i + t) % 8;
            });
        }
        string err;
        auto data = proveOsakaTables(vk,pub,rows,{},false);
        bool ok = verifyOsakaProof(vk,pub,data.data(),data.size(),&err);
        require(ok, "synthetic cascade verification failed: " + err);
        OsakaZkProof proof;
        PlanarOsakaHop0Layout layout;
        OuterCascadeSpec spec;
        require(proof.deserialize(vk,data.data(),data.size(),layout,spec),"cascade deserialize");
        require(proof.serialize()==data,"cascade canonical encoding");
        auto reject = [&](const char *reason) {
            auto changed = proof.serialize();
            require(!verifyOsakaProof(vk,pub,changed.data(),changed.size(),&err),reason);
        };
        for (int k : {0,16,layout.blockDepth()-1}) {
            auto &r = proof.blockRounds[k];
            auto original = r.quad;
            r.quad = r.quad+Fp3::one();
            reject("changed block sumcheck coefficient accepted");
            r.quad = original;
        }
        proof.u_eval[0] = q36_add(proof.u_eval[0],1);
        reject("changed block evaluation root accepted");
        proof.u_eval[0] = q36_sub(proof.u_eval[0],1);
        auto &lastPort = proof.bpRounds.back().c2;
        lastPort = lastPort+Fp3::one();
        reject("changed port round accepted");
        lastPort = lastPort-Fp3::one();
        proof.terminalSeed[0] ^= 1;
        reject("changed terminal seed accepted");
        proof.terminalSeed[0] ^= 1;
        for (auto *x : {&proof.u_quo[0],&proof.leaf_t[0],&proof.leaf_u_cross[64]}) {
            *x = q36_add(*x,1);
            reject("changed late mask, terminal tag or cross term accepted");
            *x = q36_sub(*x,1);
        }
        ++proof.z_terminal[0];
        reject("changed Gaussian response accepted");
        --proof.z_terminal[0];
        auto original = proof.z_terminal;
        auto rejectNorm = [&](const char *reason) {
            reject("terminal norm violation accepted");
            require(err.find(reason) != string::npos,"wrong terminal norm failure");
        };
        proof.z_terminal[0] = -spec.leaf_linf_bound-1;
        rejectNorm("L_infinity");
        std::fill(proof.z_terminal.begin(),proof.z_terminal.end(),spec.leaf_linf_bound);
        rejectNorm("L_2");
        proof.z_terminal = std::move(original);
        require(data==proof.serialize(),"cascade mutations restored");
        printf("PASS synthetic two-block cascade round trip and twelve targeted mutations\n");
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n",e.what());
        return 1;
    }
}
