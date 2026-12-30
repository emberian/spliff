import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const [dir = 'results/qwen4_35b_packet', option] = process.argv.slice(2);
if (option && !['--components', '--test'].includes(option)) throw new Error('Unknown option');
const target = process.env.CARGO_TARGET_DIR ?? 'target';
const path = join(target, 'wasm32-unknown-unknown', 'release', 'qwen4_wasm_verify.wasm');
const module = new WebAssembly.Module(readFileSync(path));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const { exports: w } = new WebAssembly.Instance(module);
assert.equal(w.memory.buffer instanceof SharedArrayBuffer, false);
const model = readFileSync(join(dir, 'qwen4_35b.model'));
const req = readFileSync(join(dir, 'qwen4_35b_64tok.req'));
const ptr = w.input_buffer();
function copy(bytes) {
  new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
  return bytes.length;
}
if (option !== '--components') {
  const file = join(dir, 'qwen4_35b_64tok.bin');
  if (!existsSync(file)) {
    console.error('Missing Q4TEXT inference proof.');
    process.exit(2);
  }
  const proof = readFileSync(file);
  assert.equal(model.length, 14404);
  assert.equal(req.length, 272);
  assert.ok(proof.length > 0 && proof.length <= 300 * 1024);
  const verify = (q, b) => {
    copy(Buffer.concat([q, b]));
    return w.verify_qwen4_packet(q.length, b.length);
  };
  assert.equal(verify(req, proof), 0);
  const start = performance.now();
  assert.equal(w.prepare_qwen4_verifier(copy(model)), 1, 'Invalid or unsupported model');
  const prepare = performance.now() - start;
  assert.equal(verify(req, proof), 1, 'Proof rejected');
  const layers = model.readUInt32LE(8);
  if (option === '--test') {
    const flip = (b, i, bit) => {
      const changed = Buffer.from(b);
      changed[i] ^= 1 << bit;
      return changed;
    };
    for (const bad of [Buffer.alloc(0), proof.subarray(0,-1), proof.subarray(0,proof.length>>>1),
                       Buffer.concat([proof,Buffer.of(0)]), Buffer.concat([proof,Buffer.of(255)])]) {
      assert.equal(verify(req,bad),0);
    }
    for (let i = 0; i < 16; i++) {
      assert.equal(verify(req,flip(proof, Math.floor((proof.length-1)*i/15), i%8)),0);
    }
    for (const i of [12,268]) assert.equal(verify(flip(req,i,0),proof),0);
    assert.equal(w.prepare_qwen4_verifier(copy(flip(model,68,0))),1);
    assert.equal(verify(req,proof),0);
    assert.equal(w.prepare_qwen4_verifier(copy(flip(model,8,0))),0);
    assert.equal(verify(req,proof),0);
    assert.equal(w.prepare_qwen4_verifier(copy(model)),1);
    assert.equal(verify(req,proof),1);
    console.log(JSON.stringify({layers, probes:25, false_accepts:0}));
  } else {
    const samples = [];
    const input = Buffer.concat([req,proof]);
    for (let i = -10; i < 31; i++) {
      const begin = performance.now();
      copy(input);
      const result = w.verify_qwen4_packet(req.length,proof.length);
      const elapsed = performance.now() - begin;
      assert.equal(result,1);
      if (i >= 0) samples.push(elapsed);
    }
    samples.sort((a,b) => a-b);
    console.log(JSON.stringify({layers, proof_bytes:proof.length, prepare_ms:prepare,
                                median_ms:samples[15], min_ms:samples[0], max_ms:samples.at(-1), samples:samples.length}));
  }
  process.exit(0);
}

const report = JSON.parse(readFileSync(new URL('./results/qwen4_35b_full.json', import.meta.url)));
for (const [data, expected] of [[model, report.model_sha256], [req, report.request_sha256]]) {
  assert.equal(createHash('sha256').update(data).digest('hex'), expected);
}
assert.equal(w.request_well_formed(copy(req)), 0);
assert.equal(w.padded_bits(), 0n);
assert.equal(w.prepare_verifier(copy(model)), 1);
assert.equal(w.padded_bits(), (14282n + 471n) << 24n);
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

if (model.subarray(0, 8).toString() === 'Q4TEXT02') {
  assert.equal(w.transpose_component(copy(req) - 1), 0);
  const digest = q => {
    assert.equal(w.transpose_component(copy(q)), 1);
    return Buffer.from(w.memory.buffer, ptr, 32).toString('hex');
  };
  // Native qwen4-components vector for the mask and rank-factor layout.
  const expected = '937e859c398ec7372d151d7966850591eaa93c4c98c852fab818972a640a9521';
  assert.equal(digest(req), expected);
  const changed = Buffer.from(req);
  changed[268] ^= 1;
  assert.notEqual(digest(changed), expected);
  assert.equal(w.prepare_qwen4_verifier(copy(model)), 0);
  assert.equal(w.transpose_component(copy(req)), 0);
  console.log('Projection and choice transposes match the native test vector.');
}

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
