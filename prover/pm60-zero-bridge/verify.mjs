import { readFileSync, readdirSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { strict as assert } from "node:assert";
import { join } from "node:path";

const {instance} = await WebAssembly.instantiate(readFileSync("verifier.wasm"), {});
const v = instance.exports;
v.init();
const pin = new Uint8Array(v.memory.buffer, v.pin_ptr(), 32);
const proof = new Uint8Array(v.memory.buffer, v.proof_ptr(), 65536);
const directory = process.argv[2];
const records = [];
for (const file of readdirSync(directory).sort()) {
    if (!file.endsWith(".csv")) continue;
    const stem = file.slice(0, -4);
    for (let trial = 1; trial <= 7; trial++) {
        const path = join(directory, stem + "-" + trial);
        const bytes = readFileSync(path + ".proof");
        const expected = readFileSync(path + ".pin");
        assert.equal(expected.length, 32);
        pin.set(expected);
        proof.set(bytes);
        const n = bytes.length;
        for (let i = 0; i < 8; ++i) assert.equal(v.check(n), 1);
        const samples = [];
        for (let i = 0; i < 7; ++i) {
            const start = process.hrtime.bigint();
            const ok = v.check(n);
            samples.push(Number(process.hrtime.bigint() - start) / 1e6);
            assert.equal(ok, 1);
        }
        for (let i = 0; i < 25; ++i) {
            const pos = Math.floor((n - 1) * i / 24);
            proof[pos] ^= 1 << (i % 8);
            assert.equal(v.check(n), 0);
            proof[pos] ^= 1 << (i % 8);
        }
        pin[0] ^= 1;
        assert.equal(v.check(n), 0);
        pin[0] ^= 1;
        for (const bad of [0, n-1, n+1, 65537]) assert.equal(v.check(bad), 0);
        const native = Number(execFileSync("./verifier", [path + ".pin", path + ".proof"]));
        records.push({case:stem,trial,bytes:n,wasm_ms:samples,native_mean_ms:native,rejected:25});
    }
}
assert(records.length > 0);
console.log(JSON.stringify({node:process.version,v8:process.versions.v8,records},null,2));
