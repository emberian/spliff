// Independent compact-profile verifier with a resident public weight subset.
import assert from 'node:assert/strict';
import { openSync, readSync, closeSync, readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';

const [, , wasm, cache, dir] = process.argv;
const mod = new WebAssembly.Module(readFileSync(wasm));
assert.equal(WebAssembly.Module.imports(mod).length, 0);
const w = new WebAssembly.Instance(mod).exports;
const statement = readFileSync(dir + '/statement');
const proof = readFileSync(dir + '/proof');
const block = 2048 + 8 + 4 * 2048;
const record = 21 + 40 * block;
assert.equal(statement.subarray(0, 8).toString(), 'Q4LOG001');
assert.equal((statement.length - 40) % record, 0);
const router = 2048 * 256, expert = 3 * 2048 * 512;
const file = openSync(cache, 'r');
let bytes = 0;
for (let l = 0; l < 40; l++) {
  const ids = new Set([257, 256]);
  for (let offset = 40; offset < statement.length; offset += record) {
    const p = offset + 21 + l * block + 2048;
    for (const id of statement.subarray(p, p + 8)) ids.add(id);
  }
  for (const e of ids) {
    const length = e === 257 ? router : expert;
    const start = l * (router + 257 * expert) + (e === 257 ? 0 : router + e * expert);
    bytes += length;
    assert.ok(bytes < 2 ** 32, 'use qwen4_memory64.py for a larger public key');
    const ptr = w.init_key(l, e) >>> 0;
    assert.ok(ptr);
    const view = new Uint8Array(w.memory.buffer, ptr, length);
    let n = 0;
    while (n < length) {
      const k = readSync(file, view, n, length - n, start + n);
      assert.ok(k);
      n += k;
    }
  }
}
closeSync(file);
const data = Buffer.concat([statement, proof]);
const ptr = w.input(data.length) >>> 0;
new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
console.log({imports: 0, matrix_bytes: bytes});
for (let trial = 0; trial <= Number(process.env.TRIALS ?? 5); trial++) {
  const start = performance.now();
  assert.equal(w.verify(statement.length, 0), 1);
  console.log({trial, verify_ms: performance.now() - start});
}
assert.equal(w.verify(statement.length, 1), 1);
console.log('25/25 rejected, original receipt restored and accepted');
