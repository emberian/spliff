// Usage: node folded_profile.mjs spliff_verify.wasm FIXTURE_DIR ...
// Build spliff-verify as a no-default-features cdylib with feature wasm.
// The wasm-folded feature selects the separate replay binding ABI.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const [wasm, ...dirs] = process.argv.slice(2);
assert.ok(wasm && dirs.length, 'expected a verifier module and at least one fixture');
const mod = new WebAssembly.Module(readFileSync(wasm));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
for (const dir of dirs) {
  const w = new WebAssembly.Instance(mod).exports;
  const read = name => readFileSync(join(dir, name));
  function copy(data) {
    const ptr = w.alloc_buf(data.length) >>> 0;
    assert.ok(ptr);
    new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
    return ptr;
  }
  const relation = read('relation.srel');
  assert.equal(w.init_vk(copy(relation), relation.length), 1);
  const stmt = read('statement.bin');
  const proof = read('proof.bin');
  const ptr = copy(Buffer.concat([stmt, proof]));
  const run = () => w.verify_receipt(ptr, stmt.length, ptr + stmt.length, proof.length);
  const times = [];
  for (let i = 0; i < 9; i++) {
    const start = performance.now();
    assert.equal(run(), 1);
    if (i >= 2) times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  new Uint8Array(w.memory.buffer)[ptr + stmt.length + proof.length - 1] ^= 1;
  assert.equal(run(), 0);
  console.log(dir, 'wasm_ms=' + times[3].toFixed(3), 'linear_kib=' + w.memory.buffer.byteLength / 1024);
}
