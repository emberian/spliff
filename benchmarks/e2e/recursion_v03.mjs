// Run once per thread count with a prepared native fixture directory.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
const [, , wasm, base, ...only] = process.argv;
const mod = new WebAssembly.Module(readFileSync(wasm));
assert.equal(WebAssembly.Module.imports(mod).length, 0);
function run(name) {
  const dir = join(base, name);
  const read = f => readFileSync(join(dir, f));
  const r = JSON.parse(read('record.json'));
  const w = new WebAssembly.Instance(mod).exports;
  const put = bytes => {
    const ptr = w.input(bytes.length) >>> 0;
    new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  };
  const buffers = [read('child-key'), read('tags')];
  if (r.extra) buffers.push(read('links'));
  const keys = [];
  for (let i = 0; i < r.srel.length; ++i) {
    const key = read(i + '.srel');
    assert.equal(key.length, r.srel[i]);
    keys.push(key);
    const b = read(i + '.bin');
    assert.equal(r.proof[i], b.length);
    buffers.push(b);
  }
  const startTime = performance.now();
  put(Buffer.concat(keys));
  assert.equal(w.prepare(), 1);
  const ptr = put(Buffer.concat(buffers));
  const verify = () => w.verify(r.n, r.extra, r.proof[0]);
  assert.equal(verify(), 1);
  const first_ms = performance.now() - startTime;
  const samples = [];
  for (let i = 0; i < 3; ++i) {
    const t = performance.now();
    const accepted = verify();
    samples.push(performance.now() - t);
    assert.equal(accepted, 1);
  }
  const flip = offset => { new Uint8Array(w.memory.buffer)[ptr + offset] ^= 1; };
  const reject = offset => {
    flip(offset);
    assert.equal(verify(), 0);
    flip(offset);
  };
  reject(32);
  if (r.extra) reject(32 + r.n + r.extra - 1);
  let start = 32 + r.n + r.extra;
  for (const n of r.proof) {
    reject(start + n - 1);
    start += n;
  }
  samples.sort((a,b) => a-b);
  writeFileSync(join(dir, 'wasm.json'), JSON.stringify({ ms:samples[1], first_ms, node:process.version }));
  console.log(name, samples);
  if (process.env.SPLIFF_WASM_TAMPER === '1') {
    const start = ptr + 32 + r.n + r.extra;
    const length = r.proof.reduce((a,b) => a+b, 0);
    let rejected = 0;
    for (let i = 0; i < 25; i++) {
      const p = start + Math.floor(i * (length-1) / 24);
      new Uint8Array(w.memory.buffer)[p] ^= 1 << (i % 8);
      assert.equal(verify(), 0, 'accepted mutation ' + i);
      new Uint8Array(w.memory.buffer)[p] ^= 1 << (i % 8);
      ++rejected;
    }
    assert.equal(verify(), 1);
    writeFileSync(join(dir, 'wasm-tamper.json'), JSON.stringify({ rejected }));
    console.log(base, name, rejected, 'Wasm mutations rejected');
  }
}
for (const name of only.length ? only : ['direct','split','extension1','extension2','extension3']) run(name);
