// One process or one fresh Wasm instance per verification. No workers.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {readFileSync, statSync} from 'node:fs';
import {join} from 'node:path';
import {cpus} from 'node:os';
import {setTimeout as sleep} from 'node:timers/promises';
import {performance} from 'node:perf_hooks';

const [binary, dir, ...names] = process.argv.slice(2);
if (!binary || !dir) {
  console.error('Usage: node bench.mjs BINARY SAMPLES [CIRCUIT...] | BINARY --verify PIN PROOF');
  process.exit(2);
}
const wasm = binary.endsWith('.wasm');
const module = wasm ? new WebAssembly.Module(readFileSync(binary)) : null;
if (wasm) assert.deepEqual(WebAssembly.Module.imports(module), []);
const trials = 9;

function runWasm(pin, proof) {
  const w = new WebAssembly.Instance(module).exports;
  function load(bytes) {
    const offset = Number(w.buffer(2n * BigInt(bytes.length) + 1n));
    assert.ok(offset >= 128 && offset % 8 === 0);
    const view = new DataView(w.memory.buffer);
    assert.equal(view.getBigUint64(offset + 8, true), BigInt(bytes.length));
    new Uint8Array(w.memory.buffer, offset + 24, bytes.length).set(bytes);
    return BigInt(offset);
  }
  const result = w.verify(load(pin), load(proof));
  assert.ok(result === 1n || result === 3n, 'bad tagged Bool');
  return result === 3n;
}

function runELF(pin, proof) {
  const bytes = Buffer.concat([pin, proof]);
  const args = [String(bytes.length)];
  for (let i = 0; i < bytes.length; i += 7) {
    let word = 0n;
    for (let j = Math.min(i + 7, bytes.length); j > i; )
      word = (word << 8n) | BigInt(bytes[--j]);
    args.push(String(word));
  }
  const result = spawnSync(binary, args, {timeout: 10000});
  if (result.error) throw result.error;
  assert.equal(result.signal, null);
  assert.ok(result.status === 0 || result.status === 3, 'process failed: ' + result.status);
  return result.status === 0;
}

// All logical CPUs. Ignore iowait, idle and duplicated guest counters.
const cores = cpus().length;
function usage() {
  const t = readFileSync('/proc/stat', 'utf8').split('\n', 1)[0].trim().split(/\s+/).slice(1,9).map(Number);
  const total = t.reduce((a,b) => a+b, 0);
  return {total, busy: total-t[3]-t[4]};
}
function busyCores(before) {
  const now = usage();
  return cores * (now.busy-before.busy) / (now.total-before.total);
}
async function quiet() {
  for (;;) {
    const before = usage();
    await sleep(1000);
    if (busyCores(before) < 1) return;
    await sleep(3000);
  }
}

const verify = wasm ? runWasm : runELF;
if (dir === '--verify') {
  if (names.length !== 2) process.exit(2);
  const [pin, proof] = names.map(name => readFileSync(name));
  const accepted = pin.length === 32 && proof.length >= 136 && proof.length <= 65536 &&
    verify(pin, proof);
  console.log(accepted ? 'ACCEPT' : 'REJECT');
  process.exit(accepted ? 0 : 3);
}
console.log(JSON.stringify({binary, bytes: statSync(binary).size, node: process.version,
  v8: process.versions.v8, trials, warmup: 2}));
for (const name of names.length ? names : ['simon128', 'sha256', 'blake3', 'rv64im']) {
  const base = join(dir, name + '-1');
  const pin = readFileSync(base + '.pin');
  const proof = readFileSync(base + '.proof');
  assert.equal(pin.length, 32);
  assert.equal(verify(pin, proof), true, name + ' valid');
  for (let j = 0; j < 25; ++j) {
    const changed = Buffer.from(proof);
    changed[Math.floor((proof.length - 1) * j / 24)] ^= 1 << (j % 8);
    assert.equal(verify(pin, changed), false, name + ' mutation ' + j);
  }
  const wrong = Buffer.from(pin);
  wrong[0] ^= 1;
  assert.equal(verify(wrong, proof), false, 'wrong pin');
  assert.equal(verify(pin, proof.subarray(0, -1)), false, 'truncated');
  assert.equal(verify(pin, Buffer.concat([proof, Buffer.of(0)])), false, 'trailing zero');
  assert.equal(verify(pin, Buffer.alloc(136)), false, 'invalid header');
  let times, busy;
  do {
    await quiet();
    const before = usage();
    times = [];
    for (let i = -2; i < trials; ++i) {
      const start = performance.now();
      const accepted = verify(pin, proof);
      const elapsed = performance.now() - start;
      assert.equal(accepted, true);
      if (i >= 0) times.push(elapsed);
    }
    busy = busyCores(before);
  } while (!(busy < 2));
  times.sort((a,b) => a-b);
  console.log(JSON.stringify({name, proof_bytes: proof.length, rejected: 25, busy_cores: +busy.toFixed(2),
    median_ms: +times[trials >> 1].toFixed(3), min_ms: +times[0].toFixed(3)}));
}
