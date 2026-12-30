// Supply only a trusted public relation, statement and SPLF60 receipt.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const [, , file, dir, mode] = process.argv;
assert.ok(dir && (!mode || mode === '--tamper' || mode === '--once'));
const mod = new WebAssembly.Module(readFileSync(file));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const read = name => readFileSync(join(dir, name));
function load(bytes) {
  const p = w.alloc_buf(bytes.length) >>> 0;
  assert.ok(p);
  new Uint8Array(w.memory.buffer, p, bytes.length).set(bytes);
  return p;
}
const key = read('relation.srel');
assert.equal(w.init_vk(load(key), key.length), 1);
const stmt = read('statement.bin');
const proof = read('proof.bin');
const p = load(Buffer.concat([stmt, proof]));
function verify(want = 1) {
  const start = performance.now();
  const ok = w.verify_receipt(p, stmt.length, p + stmt.length, proof.length);
  const elapsed = performance.now() - start;
  assert.equal(ok, want);
  return elapsed;
}
function reject(i, bit) {
  new Uint8Array(w.memory.buffer)[p + i] ^= 1 << bit;
  verify(0);
  new Uint8Array(w.memory.buffer)[p + i] ^= 1 << bit;
}
const cold = verify();
if (mode === '--tamper') {
  for (let i = 0; i < 25; ++i) {
    reject(stmt.length + Math.floor(i * (proof.length - 1) / 24), i % 8);
  }
  for (const i of [0, 16, 56]) reject(i, 0);
  console.log('25/25 rejected, wrong token, expert and leaf rejected');
} else if (mode === '--once') {
  console.log(cold);
} else {
  const samples = Array.from({length: 3}, () => verify()).sort((a, b) => a - b);
  console.log(JSON.stringify({cold_ms: cold, median_ms: samples[1], samples,
    memory_bytes: w.memory.buffer.byteLength, imports: 0}));
}
