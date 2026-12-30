// Usage and fixture generation are in README.md.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const [mode, binary, dir] = process.argv.slice(2);
assert.ok(["direct", "folded"].includes(mode));
const load = name => readFileSync(join(dir, `spliff-${mode}-${name}`));
const key = load(mode === "direct" ? "srel" : "reference");
const statement = load("stmt");
const proof = load("proof");
const bytes = readFileSync(binary);
const mod = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const { exports: w } = new WebAssembly.Instance(mod);
const addr = w.alloc_buf(Math.max(key.length, statement.length + proof.length));
assert.notEqual(addr, 0);
const put = (p, data) => new Uint8Array(w.memory.buffer, p, data.length).set(data);
put(addr, key);
assert.equal(w.init_vk(addr, key.length), 1);
put(addr, statement);
const ptr = addr + statement.length;
put(ptr, proof);
const verify = () => w.verify_receipt(addr, statement.length, ptr, proof.length);
assert.equal(verify(), 1);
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
assert.equal(w.init_vk(addr, 0), 0);
assert.equal(verify(), 0);
console.log({mode, wasmBytes: bytes.length, proofBytes: proof.length, keyBytes: key.length});
