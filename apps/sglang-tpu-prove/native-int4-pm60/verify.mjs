import { readFileSync as read } from "node:fs";
import { performance } from "node:perf_hooks";
import assert from "node:assert/strict";
const [wasm, model, request, routes, file, trials = "200"] = process.argv.slice(2);
if (!file) throw Error("verify.mjs WASM MODEL REQUEST SCHEDULE|- RECEIPT [TRIALS]");
const count = Number(trials);
assert(Number.isInteger(count) && count > 0 && count <= 100000);
const mod = await WebAssembly.compile(read(wasm));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const {exports: v} = await WebAssembly.instantiate(mod);
const key = read(model), req = read(request), proof = read(file);
const schedule = routes === "-" ? Buffer.alloc(0) : read(routes);
assert.equal(req.length, 272);
assert(key.length <= 327721 && schedule.length <= 20480 && proof.length <= 49152);
const start = v.q4_buffer();
const io = () => new Uint8Array(v.memory.buffer, start, 327721);
io().set(key);
const begin = performance.now();
assert.equal(v.q4_prepare(key.length), 1);
const prepare_ms = performance.now() - begin;
const offset = 272 + schedule.length;
io().set(Buffer.concat([req, schedule, proof]));
const check = () => v.q4_verify(schedule.length, proof.length);
assert.equal(check(), 1);
for (let i = 0; i < 23; ++i) {
  const at = offset + v.q4_probe(i);
  io()[at] ^= 1;
  assert.equal(check(), 0);
  io()[at] ^= 1;
}
assert.equal(v.q4_verify(schedule.length, proof.length - 1), 0);
io()[12] ^= 1;
assert.equal(check(), 0);
io()[12] ^= 1;
const samples = [];
for (let i = -50; i < count; ++i) {
  const a = performance.now();
  const valid = check();
  const end = performance.now();
  assert.equal(valid, 1);
  if (i >= 0) samples.push(end - a);
}
samples.sort((a, b) => a - b);
console.log(JSON.stringify({node: process.version, v8: process.versions.v8,
  wasm_bytes: read(wasm).length, prepare_ms, trials: count, rejected: 25,
  median_ms: samples[Math.floor(count / 2)], p95_ms: samples[Math.ceil(.95 * count) - 1],
  receipt_bytes: proof.length, schedule_bytes: schedule.length}));
