// Time the input and score transposes in isolation. It consumes no proof.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const packet = process.argv[2] ?? 'results/qwen4_35b_packet';
const model = join(packet, 'qwen4_35b.model');
const request = join(packet, 'qwen4_35b_64tok.req');
const target = process.env.CARGO_TARGET_DIR ?? 'target';
const native = join(target, 'release', 'sglang_tpu_prove');
const wasm = join(target, 'wasm32-unknown-unknown', 'release', 'qwen4_wasm_verify.wasm');
const ref = JSON.parse(execFileSync(native, ['qwen4-components', model, request, '--wiring']));
const mod = new WebAssembly.Module(readFileSync(wasm));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const { exports: w } = new WebAssembly.Instance(mod);
const ptr = w.input_buffer();
function copy(data) {
  new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
  return data.length;
}
const req = readFileSync(request);
assert.equal(w.wiring_component(copy(req)), 0);
assert.equal(w.prepare_verifier(copy(readFileSync(model))), 1);
assert.equal(w.wiring_component(copy(req) - 1), 0);
const samples = [];
for (let i = -10; i < 31; i++) {
  const start = performance.now();
  const ok = w.wiring_component(copy(req));
  const elapsed = performance.now() - start;
  assert.equal(ok, 1);
  assert.equal(Buffer.from(w.memory.buffer, ptr, 32).toString('hex'), ref.digest);
  if (i >= 0) samples.push(elapsed);
}
samples.sort((a, b) => a - b);
console.log(JSON.stringify({
  component: 'shared inputs, scales and language-head arithmetic',
  native_median_ms: ref.wiring_median_ms,
  wasm_median_ms: samples[15],
  samples: samples.length,
  digest: ref.digest,
  proof: null,
}));
