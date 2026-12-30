// Run on macOS or Linux. One new process per case makes peak RSS comparable.
import { spawnSync, execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { cpus, tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';

const [, , cli, modulePath] = process.argv;
const mod = new WebAssembly.Module(readFileSync(modulePath));
assert.equal(WebAssembly.Module.imports(mod).length, 0);
const mac = process.platform === 'darwin';
const cpu = cpus()[0].model.replaceAll(',', ' ');
const env = { ...process.env, RAYON_NUM_THREADS: '1', VECLIB_MAXIMUM_THREADS: '1' };

function wasmMedian(relation, frame, n, trials) {
  const w = new WebAssembly.Instance(mod).exports;
  const put = b => {
    const ptr = w.input(b.length);
    new Uint8Array(w.memory.buffer, ptr, b.length).set(b);
    return ptr;
  };
  put(relation);
  assert.equal(w.prepare(), 1);
  const expected = Buffer.alloc(40);
  let paid = 0;
  for (let i = 0; i < n; i++) paid += [1, 4, 10][i % 3];
  [10 * n, 0, 10 * n - paid, paid, n].forEach((v, i) => expected.writeBigUInt64LE(BigInt(v), 8 * i));
  const addr = put(Buffer.concat([expected, frame]));
  assert.equal(w.verify(), 1);
  const flip = i => { new Uint8Array(w.memory.buffer)[addr + i] ^= 1; };
  for (const i of [0, 32, 40, 90, 150, 300, 3000, 12000, 25000, 39 + frame.length]) {
    flip(i);
    assert.equal(w.verify(), 0, 'modified byte ' + i);
    flip(i);
  }
  for (let i = 0; i < 20; i++) assert.equal(w.verify(), 1);
  const samples = [];
  for (let i = 0; i < trials; i++) {
    const t = performance.now();
    const ok = w.verify();
    samples.push((performance.now() - t) * 1e3);
    assert.equal(ok, 1);
  }
  return samples.sort((a,b) => a-b)[Math.floor(trials/2)];
}

function measure(engine, name, n) {
  const dir = mkdtempSync(join(tmpdir(), 'spliff-payment-'));
  try {
    const flag = name === 'chain' ? '--steps' : '--leaves';
    const tip = join(dir, 'tip.bin');
    const srel = join(dir, 'payment.srel');
    const args = ['payment-accumulator', name, flag, String(n)];
    const time = mac ? ['-l'] : ['-f', '%M maximum resident set size'];
    const result = spawnSync('/usr/bin/time', [...time, cli, ...args, '--engine', engine,
        '--tip', tip, '--srel', srel, '--benchmark'], { env, encoding: 'utf8' });
    assert.equal(result.status, 0, result.stderr);
    const r = JSON.parse(result.stdout.trim().split('\n').at(-1));
    assert.ok(r.trace.startsWith('spliff-' + engine), 'unexpected trace backend ' + r.trace);
    assert.equal(r.nodes, name === 'chain' ? n : 2 * n - 1);
    assert.equal(r.steps_ms.length, name === 'chain' ? n : 0);
    const rss = Number(result.stderr.match(/(\d+)\s+maximum resident set size/)[1]) * (mac ? 1 : 1024);
    assert.ok(rss > 0);
    const frame = readFileSync(tip);
    assert.equal(frame.length, r.tip_bytes);
    assert.equal(frame.readUInt32LE(r.statement_bytes), r.proof_bytes);
    assert.equal(r.statement_bytes, 229);
    assert.equal(r.tip_bytes, 36 * 1024);
    assert.equal(BigInt(r.bound_sq), 2n * 3904n * (1n << 56n));
    assert.ok(BigInt(r.norm_sq) <= BigInt(r.bound_sq));
    if (n > 1) {
      assert.equal(BigInt(r.reset_bound_sq), 3904n * (129n << 21n) ** 2n);
      assert.ok(BigInt(r.reset_norm_sq) <= BigInt(r.reset_bound_sq));
      assert.ok(r.reset_max_abs <= 129 * 2 ** 21);
    } else {
      assert.equal(r.reset_norm_sq, null);
    }
    execFileSync(cli, [...args, '--replay', tip], { env });
    const wasm = wasmMedian(readFileSync(srel), frame, n, r.trials);
    assert.equal(r.relation, 'payment_accumulator');
    assert.equal(r.child_verification, 'native');
    return [cpu, r.profile, r.relation, r.child_verification, r.workload, n, r.nodes, engine, r.trace,
      1, r.prove_total_ms.toFixed(6), (r.prove_total_ms / r.nodes).toFixed(6),
      r.steps_ms.map(x => x.toFixed(6)).join('|'), r.proof_bytes, r.statement_bytes,
      r.tip_bytes, (r.tip_bytes / 1024).toFixed(3), (rss / 1048576).toFixed(3),
      r.norm_sq, r.bound_sq, r.max_abs, r.trials, r.native_median_us.toFixed(3), wasm.toFixed(3),
      process.version, r.reset_norm_sq, r.reset_bound_sq, r.reset_max_abs].join(',');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

const rows = [];
for (const engine of mac ? ['cpu', 'metal'] : ['cpu']) {
  for (const name of ['chain', 'tree']) {
    for (const n of [1, 4, 16]) rows.push(measure(engine, name, n));
  }
}
console.log('platform,profile,relation,child_verification,workload,payments,proof_nodes,engine,trace_backend,rayon_threads,prove_total_ms,mean_ms_per_node,chain_steps_ms,proof_bytes,statement_bytes,tip_bytes,tip_kib,peak_rss_mib,norm_sq,bound_sq,max_abs,verify_trials,native_median_us,wasm_median_us,node,reset_norm_sq,reset_bound_sq,reset_max_abs');
console.log(rows.join('\n'));
