// Linux, run from a directory containing a release CLI and the full Wasm ABI.
// Keep verification on one CPU. Fixture generation uses the prover's cpuset.
import { execFileSync } from 'node:child_process';
import { readFileSync, mkdirSync, statSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { cpus } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert/strict';

const [, , cli, verifier, root, cpu = '0'] = process.argv;
assert.ok(root, 'usage: node zkml_authentic_transformer.mjs CLI WASM NEW_DIR [CPU]');
const trials = 5;
const threads = 16;
const median = arr => arr.sort((a,b) => a-b)[Math.floor(arr.length/2)].toFixed(3);
const run = (exe, args, n) => execFileSync(exe, args, {
  env: {...process.env, RAYON_NUM_THREADS: String(n)}, encoding: 'utf8'
});
const wasm = readFileSync(verifier);
const mod = new WebAssembly.Module(wasm);
assert.equal(WebAssembly.Module.imports(mod).length, 0);

function wasmVerify(files) {
  const [relation, statement, proof] = files.map(f => readFileSync(f));
  const w = new WebAssembly.Instance(mod).exports;
  assert.ok(w.memory.buffer instanceof ArrayBuffer);
  function copy(data) {
    const p = w.alloc_buf(data.length) >>> 0;
    assert.ok(p);
    new Uint8Array(w.memory.buffer, p, data.length).set(data);
    return p;
  }
  assert.equal(w.init_vk(copy(relation), relation.length), 1);
  const ptr = copy(Buffer.concat([statement, proof]));
  const check = () => w.verify_receipt(ptr, statement.length, ptr+statement.length, proof.length);
  assert.equal(check(), 1);
  for (const offset of [statement.length-1, statement.length+Math.floor(proof.length/2)]) {
    new Uint8Array(w.memory.buffer)[ptr+offset] ^= 1;
    assert.equal(check(), 0);
    new Uint8Array(w.memory.buffer)[ptr+offset] ^= 1;
  }
  return median(Array.from({length:trials}, () => {
    const t = performance.now();
    const valid = check();
    const ms = performance.now()-t;
    assert.equal(valid, 1);
    return ms;
  }));
}
if (root === '--wasm') {
  console.log(wasmVerify(['relation.srel','statement.bin','proof.bin'].map(f => join(cpu, f))));
} else {
  console.log('tokens,cpu,node,load1,threads,profile,prepare_ms,prove_ms,prepare_plus_prove_ms,srel_bytes,proof_bytes,verify_trials,native_1core_ms,wasm_1core_ms,wasm_bytes,next_byte,vk_id');
  mkdirSync(root);
  for (const n of [16,64]) {
    const dir = join(root, String(n));
    mkdirSync(dir);
    const files = ['relation.srel','statement.bin','proof.bin'].map(f => join(dir, f));
    const load = readFileSync('/proc/loadavg','utf8').split(' ')[0];
    const output = run(cli, ['zkml','committed-transformer','--engine','cpu','--profile','compact',
      '--rows',String(n),'--srel',files[0],'--statement',files[1],'--out',files[2]], threads);
    assert.ok(output.includes('standalone verify'));
    const vk = /vk_id=([a-f0-9]{64})/.exec(output)[1];
    const next = /next byte (0x[a-f0-9]{2})/.exec(output)[1];
    const prep = Number(/prepared in ([.0-9]+) ms/.exec(output)[1]);
    const proof = Number(/prove ([.0-9]+) ms/.exec(output)[1]);
    const pinned = args => run('taskset',['-c',cpu,...args],1);
    const native = median(Array.from({length:trials}, () =>
      Number(/standalone verify ([.0-9]+) ms/.exec(pinned([cli,'verify',...files]))[1])));
    const wasmMs = pinned([process.execPath,'--single-threaded',process.argv[1],cli,verifier,'--wasm',dir]).trim();
    console.log([n,cpus()[0].model,process.version,load,threads,'compact',prep,proof,
      (prep+proof).toFixed(3),...files.filter((_,i) => i!==1).map(f => statSync(f).size),
      trials,native,wasmMs,wasm.length,next,vk].join(','));
  }
}
