// Run from apps/sparkprove-zkml after ./build_wasm.sh and native bench.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';

const args = process.argv.slice(2);
const profile = args[0] === '--profile';
if (profile) args.shift();
const dir = args[0] ?? 'target/bench';
const file = args[1] ?? 'target/wasm32-unknown-unknown/release/spark_verifier.wasm';
const wasm = readFileSync(file);
const module = new WebAssembly.Module(wasm);
const expected = profile ? [{ module: 'env', name: 'mark', kind: 'function' }] : [];
assert.deepEqual(WebAssembly.Module.imports(module), expected, 'check the build profile');
const stages = [];
const decoder = new TextDecoder();
function threadMs() {
  const cpu = process.threadCpuUsage?.();
  return cpu && (cpu.user + cpu.system) / 1000;
}
function mark(ptr, len) {
  const time = performance.now();
  const cpu = threadMs();
  const name = decoder.decode(new Uint8Array(w.memory.buffer, ptr, len));
  stages.push({ name, time, cpu });
}
const { exports: w } = new WebAssembly.Instance(module, profile ? { env: { mark } } : {});
assert.equal(w.memory.buffer instanceof SharedArrayBuffer, false);

function load(name, extra = 0) {
  const bytes = readFileSync(join(dir, name));
  const ptr = w.wasm_alloc(bytes.length + extra);
  assert.ok(ptr);
  new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
  return { ptr, len: bytes.length };
}
const model = load('model');
assert.equal(model.len, 14404);
const start = performance.now();
const handle = w.wasm_prepare_verifier(model.ptr, model.len);
const prepare = performance.now() - start;
assert.ok(handle, 'model rejected');
w.wasm_free(model.ptr);
console.log(`Node ${process.version} V8 ${process.versions.v8} ${process.arch} single thread, no workers`);
console.log(`wasm_bytes=${wasm.length} model_bytes=${model.len} prepare_verifier_ms=${prepare.toFixed(3)}`);

for (const name of ['61-4', '8-1']) {
  const req = load(name + '.req');
  const proof = load(name + '.bin', 1);
  const verify = (length = proof.len) =>
    w.wasm_verify_packet(handle, req.ptr, req.len, proof.ptr, length);
  assert.equal(verify(), 0, name + ' original');
  if (profile) {
    // Keep instrumentation out of the 21-trial benchmark.
    stages.length = 0;
    let prevCpu = threadMs();
    let last = performance.now();
    assert.equal(verify(), 0, name);
    for (const stage of stages) {
      const cpu = prevCpu === undefined ? '' : ` thread_cpu_ms=${(stage.cpu - prevCpu).toFixed(3)}`;
      console.log(`${name} ${stage.name} ms=${(stage.time - last).toFixed(3)}${cpu}`);
      last = stage.time;
      prevCpu = stage.cpu;
    }
    w.wasm_free(req.ptr);
    w.wasm_free(proof.ptr);
    continue;
  }
  function flip(input, offset, label) {
    // A verification may grow memory and detach every previous view.
    new Uint8Array(w.memory.buffer)[input.ptr + offset] ^= 1;
    assert.notEqual(verify(), 0, name + ' ' + label);
    new Uint8Array(w.memory.buffer)[input.ptr + offset] ^= 1;
  }
  flip(proof, 0, 'root');
  flip(proof, 3456, 'sumcheck');
  flip(proof, 20000, 'digit fold');
  flip(proof, 25000, 'late digit fold');
  flip(proof, proof.len >>> 1, 'cascade');
  flip(proof, proof.len - 6, 'response');
  assert.notEqual(verify(proof.len - 1), 0, name + ' truncated');
  assert.notEqual(verify(proof.len + 1), 0, name + ' appended');
  flip(req, 12, 'prompt token');
  flip(req, req.len - 4, 'output token');
  console.log(`${name} proof_bytes=${proof.len} ACCEPT, all mutations REJECT`);

  for (let i = 0; i < 5; i++) assert.equal(verify(), 0);
  const times = [];
  const cpuTimes = [];
  for (let i = 0; i < 21; i++) {
    const cpu = threadMs();
    const t = performance.now();
    const status = verify();
    const elapsed = performance.now() - t;
    if (cpu !== undefined) cpuTimes.push(threadMs() - cpu);
    assert.equal(status, 0);
    times.push(elapsed);
  }
  times.sort((a, b) => a - b);
  const median = times[10];
  cpuTimes.sort((a, b) => a - b);
  const cpu = cpuTimes.length ? ` thread_cpu_median_ms=${cpuTimes[10].toFixed(3)}` : '';
  console.log(`${name} verify_packet trials=21 median_ms=${median.toFixed(3)} min_ms=${times[0].toFixed(3)}${cpu} target_lt_8_ms=${median < 8}`);
  if (median >= 8) process.exitCode = 1;
  w.wasm_free(req.ptr);
  w.wasm_free(proof.ptr);
}
w.wasm_drop_verifier(handle);
