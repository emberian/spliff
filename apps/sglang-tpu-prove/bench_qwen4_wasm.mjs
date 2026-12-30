// Only the public-input and Bin1 components are available for Q4TEXT01.
// Do not return a successful verification status for an unsupported proof.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const [dir = 'results/qwen4_35b_packet', option] = process.argv.slice(2);
if (option !== '--components' || existsSync(join(dir, 'qwen4_35b_64tok.bin'))) {
  console.error('Full Qwen4 proof verification is unavailable. Use --components for public-input and Bin1 tests only.');
  process.exit(2);
}
const target = process.env.CARGO_TARGET_DIR ?? 'target';
const path = join(target, 'wasm32-unknown-unknown', 'release', 'qwen4_wasm_verify.wasm');
const module = new WebAssembly.Module(readFileSync(path));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const { exports: w } = new WebAssembly.Instance(module);
assert.equal(w.memory.buffer instanceof SharedArrayBuffer, false);
const report = JSON.parse(readFileSync(new URL('./results/qwen4_35b_full.json', import.meta.url)));
const model = readFileSync(join(dir, 'qwen4_35b.model'));
const req = readFileSync(join(dir, 'qwen4_35b_64tok.req'));
for (const [data, expected] of [[model, report.model_sha256], [req, report.request_sha256]]) {
  assert.equal(createHash('sha256').update(data).digest('hex'), expected);
}
const ptr = w.input_buffer();
function copy(bytes) {
  new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
  return bytes.length;
}
assert.equal(w.request_well_formed(copy(req)), 0);
assert.equal(w.padded_bits(), 0n);
assert.equal(w.prepare_verifier(copy(model)), 1);
assert.equal(w.padded_bits(), (14282n + 479n) << 24n);
assert.equal(w.request_well_formed(copy(req)), 1);
for (const [i, id] of [...report.prompt_ids, ...report.generated_ids].entries()) {
  assert.equal(req.readUInt32LE(12 + i * 4 + (i >= 48 ? 4 : 0)), id);
}
for (const [offset, invalid] of [[8, 47], [12, 248320], [204, 15], [268, 248320]]) {
  const bad = Buffer.from(req);
  bad.writeUInt32LE(invalid, offset);
  assert.equal(w.request_well_formed(copy(bad)), 0);
}
assert.equal(w.request_well_formed(copy(req) - 1), 0);
const prime = (1n << 61n) - 49663n;
const bad = Buffer.from(model);
bad.writeBigUInt64LE(prime, 68);
assert.equal(w.prepare_verifier(copy(bad)), 0);
assert.equal(w.padded_bits(), 0n);
assert.equal(w.request_well_formed(copy(req)), 0);
assert.equal(w.prepare_verifier(copy(model) + 1), 0);
assert.equal(w.prepare_verifier(copy(model)), 1);
console.log('Public files match the recorded hashes, request IDs and wire formats.');

// Deterministic test vector. Derive no proof challenges from these data.
const width = 1024, rows = 256, blocks = (1 << 24) / width;
const signs = createHash('shake256', { outputLength: 65536 }).update('Bin1 kernel test').digest();
const inputs = createHash('shake256', { outputLength: 8 * (width + rows + 2 * blocks) })
  .update('Bin1 field inputs').digest();
const words = Array.from({ length: inputs.length / 8 }, (_, i) => inputs.readBigUInt64LE(i * 8) % prime);
for (let i = 0; i < words.length; ++i) inputs.writeBigUInt64LE(words[i], 8 * i);
let sum = 0n, blockSum = 0n;
for (let i = 0; i < rows; ++i) {
  let inner = 0n;
  for (let j = 0; j < width; ++j) {
    const k = i * (width / 4) + (j >>> 6) * 16 + ((j >>> 3) & 7);
    const bit = pos => (signs[pos] >>> (j & 7)) & 1;
    inner += BigInt(bit(k) - bit(k + 8)) * words[j];
  }
  sum += words[width + i] * inner;
}
for (let i = width + rows; i < width + rows + blocks; ++i) {
  blockSum += words[i] * words[i + blocks];
}
const expected = ((sum * blockSum) % prime + prime) % prime;
copy(Buffer.concat([signs, inputs]));
for (let i = 0; i < 10; ++i) assert.equal(w.bin1_column(), expected);
const times = [];
for (let i = 0; i < 31; ++i) {
  const start = performance.now();
  const actual = w.bin1_column();
  times.push(performance.now() - start);
  assert.equal(actual, expected);
}
times.sort((a, b) => a - b);
console.log('One base-field Bin1 contraction matches the direct BigInt calculation.');
console.log('bin1_component_median_ms=' + times[15].toFixed(4));
console.log('No inference proof was verified.');
