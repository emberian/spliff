// Single-threaded, prepared-key check of the median proving trial.
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {execFileSync} from 'node:child_process';
import {loadavg} from 'node:os';
import assert from 'node:assert/strict';
const [, , modulePath, dir] = process.argv;
const read = name => readFileSync(join(dir, name));
const bytes = readFileSync(modulePath);
const mod = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
assert.ok(w.memory.buffer instanceof ArrayBuffer);
const key = read('relation.srel'), stmt = read('statement.bin'), proof = read('proof.bin');
const inputs = Buffer.concat([stmt,proof]);
const put = b => {
  const ptr = w.input(b.length) >>> 0;
  new Uint8Array(w.memory.buffer, ptr, b.length).set(b);
  return ptr;
};
const verify = () => w.verify(stmt.length, proof[72]);
execFileSync('uptime', {stdio: ['ignore', 2, 2]});
const load1 = loadavg()[0];
const start = performance.now();
put(key);
assert.equal(w.prepare(), 1);
const ptr = put(inputs);
assert.equal(verify(), 1);
const first_ms = performance.now() - start;
const reject = (offset, bit) => {
  const flip = () => {new Uint8Array(w.memory.buffer)[ptr + offset] ^= 1 << bit;};
  flip();
  assert.equal(verify(), 0);
  flip();
};
for (let i = 0; i < 25; ++i) reject(stmt.length + Math.floor(i * (proof.length - 1) / 24), i%8);
reject(0,0);
assert.equal(verify(), 1);
const times = [];
for (let i = 0; i < 3; ++i) {
  const now = performance.now();
  const ok = verify();
  times.push(performance.now() - now);
  assert.equal(ok,1);
}
times.sort((a,b)=>a-b);
console.log(JSON.stringify({first_ms, load1, ms:times[1], times, rejected:25, node:process.version,
                            imports:0, module_bytes:bytes.length}));
