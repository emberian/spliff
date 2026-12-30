// Public reader for a previously checked relation and claimed digests.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const [, , file, dir, mode, first, last] = process.argv;
assert.ok(dir, 'usage: node --single-threaded qwen4_35b_real.mjs WASM DIRECTORY');
const mod = new WebAssembly.Module(readFileSync(file));
assert.equal(WebAssembly.Module.imports(mod).length, 0);
const w = new WebAssembly.Instance(mod).exports;
assert.ok(w.memory.buffer instanceof ArrayBuffer);

const read = name => readFileSync(join(dir, name));
const load = bytes => {
  const ptr = w.alloc_buf(bytes.length) >>> 0;
  assert.ok(ptr);
  new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
  return ptr;
};
const relation = read('relation.srel');
assert.equal(w.init_vk(load(relation), relation.length), 1);
const stmt = read('statement.bin');
const proof = read('proof.bin');
const p = load(Buffer.concat([stmt, proof]));
const verify = () => w.verify_receipt(p, stmt.length, p + stmt.length, proof.length);
assert.equal(verify(), 1);
function reject(i, bit) {
  new Uint8Array(w.memory.buffer)[p + i] ^= 1 << bit;
  assert.equal(verify(), 0);
  new Uint8Array(w.memory.buffer)[p + i] ^= 1 << bit;
}
if (mode === '--tamper' || mode === '--batch') {
  if (mode === '--batch') {
    const start = performance.now();
    assert.equal(verify(), 1);
    console.log((performance.now() - start).toFixed(3));
  }
  assert.ok(+first >= 0 && +first < +last && +last <= 25);
  for (let i = +first; i < +last; ++i) {
    reject(stmt.length + Math.floor(i * (proof.length - 1) / 24), i % 8);
    console.log(i);
  }
} else {
  assert.equal(mode, undefined);
  const samples = [];
  for (let i = 0; i < 5; ++i) {
    const start = performance.now();
    const ok = verify();
    samples.push(performance.now() - start);
    assert.equal(ok, 1);
  }
  reject(0, 0);
  console.log(JSON.stringify({ median_ms: samples.sort((a, b) => a - b)[2],
    proof_bytes: proof.length, node: process.version }));
}
