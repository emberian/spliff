// Run under taskset with RAYON_NUM_THREADS=1. Each child inherits the same CPU.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const [, , native, wasm, input, out] = process.argv;
assert.ok(out, 'expected native-binary wasm-module input-directory new-output-directory');
assert.equal(process.env.RAYON_NUM_THREADS, '1');
assert.ok(process.execArgv.includes('--single-threaded'));
const cpu = readFileSync('/proc/self/status', 'utf8').match(/^Cpus_allowed_list:\s*(.+)$/m)[1];
assert.match(cpu, /^\d+$/);
const mod = new WebAssembly.Module(readFileSync(wasm));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
mkdirSync(out);

function checkWasm(dir, statement, receipt) {
  const w = new WebAssembly.Instance(mod).exports;
  const load = bytes => {
    const ptr = w.input(bytes.length) >>> 0;
    assert.ok(ptr);
    new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  };
  load(readFileSync(join(dir, 'public.bin')));
  assert.equal(w.init_key(), 1);
  const start = load(Buffer.concat([statement, receipt])) + statement.length;
  const verify = () => w.verify(statement.length);
  assert.equal(verify(), 1);
  new Uint8Array(w.memory.buffer)[start - 1] ^= 1;
  assert.equal(verify(), 0);
  new Uint8Array(w.memory.buffer)[start - 1] ^= 1;
  const times = Array.from({length: 7}, () => {
    const t = performance.now();
    const ok = verify();
    const ms = performance.now() - t;
    assert.equal(ok, 1);
    return ms;
  });
  let rejected = 0;
  for (let i = 0; i < 25; ++i) {
    const offset = start + Math.floor(i * (receipt.length - 1) / 24);
    const flip = () => { new Uint8Array(w.memory.buffer)[offset] ^= 1 << (i % 8); };
    flip();
    assert.equal(verify(), 0, 'accepted mutation ' + i);
    flip();
    ++rejected;
  }
  assert.equal(verify(), 1);
  return {times, rejected};
}

const median = times => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const run = (...args) => JSON.parse(execFileSync(native, args, {encoding: 'utf8'}));
const elapsed = r => r.sidecar_ms + r.seal_ms;
// Cross-check the ordered input/output pairs against the eight checkpoint transitions.
function checkLog(statement, tokens) {
  assert.equal(statement.subarray(0, 8).toString(), 'SCILOG01');
  const outputs = [0, 6, 4, 4, 4, 7, 2, 4];
  let at = 40;
  for (let base = 0; base < tokens; base += 1024) {
    const len = Math.min(tokens - base, 1024);
    assert.equal(statement.readUInt16LE(at), len);
    at += 2;
    for (let i = 0; i < len; ++i) {
      const id = (base + i) % outputs.length;
      assert.equal(statement[at++], 0x80 | id | (outputs[id] << 3));
    }
  }
  assert.equal(at, statement.length);
}

const rows = [];
for (const tokens of [1, 64, 256, 1024, 4096]) {
  // Keep clocks, high-water marks, receipt and reader timings from the same session.
  const trials = Array.from({length: 5}, (_, i) => {
    const dir = join(out, tokens + '-' + i);
    mkdirSync(dir);
    const r = run('prove', input, String(tokens), dir);
    assert.equal(r.tokens, tokens);
    assert.equal(r.folds_ms.length, Math.floor(tokens / 1024));
    assert.ok(r.sidecar_ms > 0 && r.seal_ms > 0);
    checkLog(readFileSync(join(dir, 'statement.bin')), tokens);
    writeFileSync(join(dir, 'measurements.json'), JSON.stringify(r, null, 2));
    return {dir, r};
  }).sort((a, b) => elapsed(a.r) - elapsed(b.r));
  const {dir, r} = trials[2];
  const receipt = readFileSync(join(dir, 'receipt.bin'));
  const statement = readFileSync(join(dir, 'statement.bin'));
  assert.ok(receipt.length < 90 * 1024);
  const n = run('verify', dir);
  const w = checkWasm(dir, statement, receipt);
  assert.equal(n.rejected, 25);
  assert.equal(w.rejected, 25);
  assert.equal(n.times.length, w.times.length);
  writeFileSync(join(dir, 'readers.json'), JSON.stringify({n, w}, null, 2));
  const fmt = x => x.toFixed(6);
  const sum = r.folds_ms.reduce((a, b) => a + b, 0);
  const inBand = r.sidecar_ms - sum - r.partial_ms;
  assert.ok(inBand > 0);
  rows.push({
    tokens, in_band_us_per_token: fmt(1000 * inBand / tokens),
    total_sidecar_us_per_token: fmt(1000 * r.sidecar_ms / tokens),
    total_sidecar_ms: fmt(r.sidecar_ms), full_epochs: r.folds_ms.length,
    fold_ms_per_full_epoch: r.folds_ms.length ? fmt(sum / r.folds_ms.length) : '',
    partial_fold_ms: r.partial_ms ? fmt(r.partial_ms) : '',
    witness_buffer_bytes: r.buffer_bytes, witness_buffer_mib: fmt(r.buffer_bytes / 2**20),
    stream_peak_rss_mib: fmt(r.peak_kib / 1024), baseline_rss_mib: fmt(r.base_kib / 1024),
    through_seal_peak_rss_mib: fmt(r.end_kib / 1024), session_new_ms: fmt(r.new_ms),
    seal_ms: fmt(r.seal_ms), proved_tok_s: fmt(1000 * tokens / elapsed(r)),
    with_new_tok_s: fmt(1000 * tokens / (r.new_ms + elapsed(r))),
    prove_trials: trials.length, total_min_ms: fmt(elapsed(trials[0].r)),
    total_max_ms: fmt(elapsed(trials.at(-1).r)),
    receipt_bytes: receipt.length, statement_bytes: statement.length,
    proof_plus_statement_bytes: receipt.length + statement.length,
    model_key_bytes: readFileSync(join(dir, 'public.bin')).length,
    native_1core_ms: fmt(median(n.times)), wasm_1core_ms: fmt(median(w.times)),
    verify_trials: n.times.length, native_rejected: n.rejected, wasm_rejected: w.rejected,
    mutations_per_reader: 25, receipt_sha256: sha(receipt), statement_sha256: sha(statement),
    cpu, node: process.version,
  });
  console.error(tokens, 'tokens verified by both readers');
}
console.log(Object.keys(rows[0]).join(','));
for (const row of rows) console.log(Object.values(row).join(','));
