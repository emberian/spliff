// Exercise the full public-key ABI, including multi-table proofs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, basename } from 'node:path';
import { benchmark } from '../../scripts/bench_wasm_verify.mjs';

const [, , modulePath, ...fixtures] = process.argv;
const wasm = readFileSync(modulePath);
const mod = new WebAssembly.Module(wasm);
assert.equal(WebAssembly.Module.imports(mod).length, 0);
for (const dir of fixtures) {
  const w = new WebAssembly.Instance(mod).exports;
  assert.ok(w.memory.buffer instanceof ArrayBuffer);
  let ptr, length;
  const adapter = {
    memory: w.memory,
    input_buffer(n) {
      length = n;
      ptr = w.alloc_buf(n) >>> 0;
      assert.ok(ptr);
      return ptr;
    },
    prepare: () => w.init_vk(ptr, length),
    verify: n => w.verify_receipt(ptr, n, ptr + n, length - n),
  };
  const result = benchmark(adapter, ...['relation.srel', 'statement.bin', 'proof.bin']
    .map(f => readFileSync(join(dir, f))));
  console.log(JSON.stringify({name: basename(dir), ...result, wasm_bytes: wasm.length,
    wasm_imports: 0, node: process.version, v8: process.versions.v8}));
}
