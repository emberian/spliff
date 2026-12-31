// Usage and fixture generation are in README.md.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const [mode, binary, dir, option] = process.argv.slice(2);
assert.ok(["direct", "single", "folded", "standalone"].includes(mode));
// folded_profile writes a self-contained proof alongside the public inputs.
// Only legacy folded fixtures need an independently supplied replay reference.
const fixture = mode === "single" ? "direct" : mode;
const load = (name, standalone) => readFileSync(join(dir,
    mode === "standalone" ? standalone : `spliff-${fixture}-${name}`));
const key = load(fixture === "folded" ? "reference" : "srel", "relation.srel");
const statement = load("stmt", "statement.bin");
const proof = load("proof", "proof.bin");
const bytes = readFileSync(binary);
const mod = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const { exports: w } = new WebAssembly.Instance(mod);
const single = mode === "single";
const alloc = single ? w.input_buffer : w.alloc_buf;
const prepare = (p, n) => single ? w.prepare() : w.init_vk(p, n);
// Offset the bump pointer by one small class before allocating a
// byte buffer that might later serve a vector of aligned field values.
assert.notEqual(alloc(16), 0);
const fresh = alloc(4096);
assert.notEqual(fresh, 0);
assert.equal(fresh % 64, 0);
assert.equal(alloc(2 ** 30 + 1), 0);
const put = (p, data) => new Uint8Array(w.memory.buffer, p, data.length).set(data);
const keyAddr = alloc(key.length);
assert.notEqual(keyAddr, 0);
assert.equal(keyAddr % 64, 0);
put(keyAddr, key);
const start = performance.now();
assert.equal(prepare(keyAddr, key.length), 1);
const init_vk_ms = performance.now() - start;
const addr = alloc(statement.length + proof.length);
assert.notEqual(addr, 0);
assert.equal(addr % 64, 0);
put(addr, statement);
const ptr = addr + statement.length;
put(ptr, proof);
const verify = () => single ? w.verify(statement.length) :
    w.verify_receipt(addr, statement.length, ptr, proof.length);
const first = performance.now();
assert.equal(verify(), 1);
const cold_ms = performance.now() - first;
if (option === "--bench") {
    assert.equal(verify(), 1);
    const samples = Array.from({length: 9}, () => {
        const begin = performance.now();
        assert.equal(verify(), 1);
        return performance.now() - begin;
    }).sort((a, b) => a - b);
    console.log(JSON.stringify({init_vk_ms, cold_ms, verify_ms: samples[4], samples,
        memory_bytes: w.memory.buffer.byteLength, imports: WebAssembly.Module.imports(mod).length}));
}
for (let i = 0; i < 25; i++) {
    const at = ptr + Math.floor((proof.length - 1) * i / 24);
    new Uint8Array(w.memory.buffer)[at] ^= 1 << (i % 8);
    assert.equal(verify(), 0);
    new Uint8Array(w.memory.buffer)[at] ^= 1 << (i % 8);
}
new Uint8Array(w.memory.buffer)[addr] ^= 1;
assert.equal(verify(), 0);
new Uint8Array(w.memory.buffer)[addr] ^= 1;
assert.equal(verify(), 1);
assert.equal(prepare(alloc(0), 0), 0);
assert.equal(verify(), 0);
console.log({mode, wasmBytes: bytes.length, proofBytes: proof.length, keyBytes: key.length});
