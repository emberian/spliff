import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

const p = 2n**60n - 399n;
const tag = n => 2n*n + 1n;
const bounds = [0n, 1n, 2n**30n - 1n, 2n**30n, p-2n, p-1n];
for (const file of process.argv.slice(2)) {
  const bytes = readFileSync(file);
  const module = new WebAssembly.Module(bytes);
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const {mul} = new WebAssembly.Instance(module).exports;
  const check = (x,y) => assert.equal(mul(tag(x),tag(y)), tag(x*y % p));
  for (const x of bounds) for (const y of bounds) check(x,y);
  let x = 31n;
  for (let i = 0; i < 10000; ++i) {
    const y = (x*6364136223846793005n+1n) % p;
    check(x,y);
    x = y;
  }
  console.log(file, bytes.length, 'bytes, 10036 products OK');
}
