// The paper measures artifact size. The workspace size ratchet runs separately.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { benchmark } from '../../scripts/bench_wasm_verify.mjs';

const [dir, path] = process.argv.slice(2);
const data = readFileSync(path);
const mod = new WebAssembly.Module(data);
assert.equal(WebAssembly.Module.imports(mod).length, 0);
const get = name => readFileSync(join(dir, name));
console.log('profile,bytes,wasm_ms,wasm_p95_ms,module_bytes,imports,trials,rejected');
for (const profile of ['CompactZk','ZeroAbortZk','StatisticalLhlZk','StatisticalLhlZk72']) {
  const w = new WebAssembly.Instance(mod).exports;
  assert.ok(w.memory.buffer instanceof ArrayBuffer);
  const r = benchmark(w, get('relation.srel'), get('statement.bin'), get(profile+'.bin'));
  console.log([profile, r.proof_bytes, r.median_ms.toFixed(6), r.p95_ms.toFixed(6),
               data.length, 0, r.trials, r.tamper_rejections].join(','));
}
