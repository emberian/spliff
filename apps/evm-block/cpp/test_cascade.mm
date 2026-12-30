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
            rows[t].init(table.hintCount);
            rows[t].fillRows(t == 2 ? 16385 : 129, [t](size_t i, u64 *row) {
                row[0] = (i + t) % 8;
            });
        }
        string err;
        auto data = proveOsakaTables(vk,pub,rows,{},false,nullptr,true);
        bool ok = verifyOsakaProof(vk,pub,data.data(),data.size(),&err);
        require(ok, "synthetic cascade verification failed: " + err);
        printf("PASS synthetic two-block cascade round trip\n");
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL %s\n",e.what());
        return 1;
    }
}
