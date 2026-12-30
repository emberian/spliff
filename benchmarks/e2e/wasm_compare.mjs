// Usage: node --single-threaded wasm_compare.mjs FIXTURE BEFORE.wasm AFTER.wasm [...]
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';

const [dir, ...files] = process.argv.slice(2);
assert.ok(files.length >= 2, 'supply a fixture directory and at least two modules');
const [relation, statement, proof] = ['relation.srel', 'statement.bin', 'proof.bin']
  .map(name => readFileSync(join(dir, name)));
assert.ok(statement.length && proof.length);
const digest = createHash('sha256').update(proof).digest('hex');
const runs = files.map(file => {
  const bytes = readFileSync(file);
  const module = new WebAssembly.Module(bytes);
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const w = new WebAssembly.Instance(module).exports;
  assert.ok(w.memory.buffer instanceof ArrayBuffer);
  const copy = data => {
    const address = w.input_buffer(data.length) >>> 0;
    assert.ok(address);
    new Uint8Array(w.memory.buffer, address, data.length).set(data);
    return address;
  };
  copy(relation);
  assert.equal(w.prepare(), 1);
  const ptr = copy(Buffer.concat([statement, proof]));
  const check = () => {
    const t = performance.now();
    const accepted = w.verify(statement.length);
    const elapsed = performance.now() - t;
    assert.equal(accepted, 1, 'valid proof rejected');
    return +elapsed.toFixed(3);
  };
  check();
  for (const offset of [0, statement.length + Math.floor(proof.length / 2)]) {
    new Uint8Array(w.memory.buffer)[ptr + offset] ^= 1;
    assert.equal(w.verify(statement.length), 0, 'mutation accepted');
    new Uint8Array(w.memory.buffer)[ptr + offset] ^= 1;
  }
  return {wasm_bytes: bytes.length, check, times: []};
});

// Keep the same key and input resident. Reverse order on alternate rounds.
for (let i = -3; i < 11; i++) {
  for (const r of i % 2 ? runs.slice().reverse() : runs) {
    const elapsed = r.check();
    if (i >= 0) r.times.push(elapsed);
  }
}
for (const [index, {wasm_bytes, times}] of runs.entries()) {
  console.log(JSON.stringify({
    index, node: process.version, v8: process.versions.v8, arch: process.arch,
    proof_sha256: digest, wasm_bytes, imports: 0, times_ms: times,
    median_ms: times.slice().sort((a, b) => a - b)[5],
  }));
}
