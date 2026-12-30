// Exercise the full standalone ABI with only the relation, statement and receipt.
import {readFileSync} from 'node:fs';
import {join, basename} from 'node:path';
import {performance} from 'node:perf_hooks';
import assert from 'node:assert/strict';

const [, , file, ...cases] = process.argv;
const mod = new WebAssembly.Module(readFileSync(file));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
for (const dir of cases) {
  const w = new WebAssembly.Instance(mod).exports;
  const read = name => readFileSync(join(dir, name));
  function load(bytes) {
    const ptr = w.alloc_buf(bytes.length) >>> 0;
    assert.ok(ptr);
    new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  }
  const relation = read('relation.srel');
  assert.equal(w.init_vk(load(relation), relation.length), 1);
  const statement = read('statement.bin');
  const proof = read('proof.bin');
  const addr = load(Buffer.concat([statement, proof]));
  const verify = () => w.verify_receipt(addr, statement.length, addr + statement.length, proof.length);
  const reject = (offset, bit) => {
    new Uint8Array(w.memory.buffer)[addr + offset] ^= 1 << bit;
    assert.equal(verify(), 0);
    new Uint8Array(w.memory.buffer)[addr + offset] ^= 1 << bit;
  };
  assert.equal(verify(), 1);
  for (let i = 0; i < 25; i++) {
    reject(statement.length + Math.floor((proof.length - 1) * i / 24), i % 8);
  }
  reject(0, 0);
  const times = [];
  for (let i = 0; i < 9; i++) {
    const t = performance.now();
    assert.equal(verify(), 1);
    times.push(performance.now() - t);
  }
  times.sort((a, b) => a - b);
  console.log([basename(dir), 'wasm', times[4].toFixed(3), 25, 1].join(','));
}
