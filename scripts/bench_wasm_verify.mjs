#!/usr/bin/env node
// Run from any directory, optionally reusing a fixture directory containing
// relation.srel, statement.bin and proof.bin. Only clean results go to stdout.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));

function build(folded) {
  const target = folded ? 'spliff_verify' : 'wasm_verify';
  // Avoid LLVM's level-3 unrolling in the standalone verifier. The
  // replay adapter has its own size-optimized build and ABI.
  const level = folded ? 'z' : '2';
  const env = {
    ...process.env,
    CARGO_PROFILE_RELEASE_LTO: 'fat',
    RUSTFLAGS: `-C target-feature=+simd128 -C opt-level=${level} -C lto=fat -C codegen-units=1 -C embed-bitcode=yes -C strip=symbols`,
  };
  delete env.CARGO_ENCODED_RUSTFLAGS;
  const messages = execFileSync('cargo', [
    'rustc', '--locked', '-p', 'spliff-verify', '--no-default-features', '--release',
    '--target', 'wasm32-unknown-unknown', '--message-format=json-render-diagnostics',
    ...(folded ? ['--features', 'wasm-folded', '--lib', '--crate-type=cdylib'] : ['--example', target]),
  ], { cwd: root, env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] });
  const artifact = messages.trim().split('\n').map(line => JSON.parse(line))
    .find(m => m.reason === 'compiler-artifact' && m.target.name === target);
  const file = artifact?.filenames.find(name => name.endsWith('.wasm'));
  assert.ok(file, `missing ${target} Wasm artifact`);
  try {
    return execFileSync('wasm-opt', [folded ? '-Oz' : '-O3', '--all-features', file, '-o', '-']);
  } catch (error) {
    if (error.code !== 'ENOENT' || folded) throw error;
    return readFileSync(file);
  }
}

export function instantiate(wasmBytes, maxBytes = 290000) {
  const mod = new WebAssembly.Module(wasmBytes);
  const imports = WebAssembly.Module.imports(mod);
  assert.equal(imports.length, 0, 'verifier must have zero imports');
  assert.ok(wasmBytes.length <= maxBytes, `verifier is ${wasmBytes.length} bytes, limit is ${maxBytes}`);
  const { exports: w } = new WebAssembly.Instance(mod);
  assert.ok(w.memory.buffer instanceof ArrayBuffer, 'expected single-threaded, unshared memory');
  return w;
}

function fixture(dir) {
  const read = name => readFileSync(join(dir, name));
  return [read('relation.srel'), read('statement.bin'), read('proof.bin')];
}

function generate() {
  const dir = mkdtempSync(join(tmpdir(), 'spliff-verify-'));
  try {
    execFileSync('cargo', [
      'run', '-p', 'spliff-cli', '--release', '--example', 'wasm_fixture', '--', dir,
    ], {
      cwd: root, stdio: ['ignore', 2, 2],
      env: { ...process.env, RAYON_NUM_THREADS: '1', VECLIB_MAXIMUM_THREADS: '1' },
    });
    return fixture(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

export function benchmark(w, relation, statement, proof) {
  function copy(bytes) {
    const ptr = w.input_buffer(bytes.length) >>> 0;
    new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
    return ptr;
  }
  assert.ok(proof.length >= 25 && statement.length > 0, 'incomplete fixture');
  copy(relation);
  const start = performance.now();
  const ready = w.prepare();
  const prepare_ms = performance.now() - start;
  assert.equal(ready, 1, 'could not prepare a single-table verifier');

  // Reacquire the view after every call that might grow linear memory.
  const ptr = copy(Buffer.concat([statement, proof]));
  const verify = () => w.verify(statement.length);
  assert.equal(verify(), 1, 'valid proof rejected');
  const flip = (offset, bit) => {
    const address = ptr + offset;
    new Uint8Array(w.memory.buffer)[address] ^= 1 << bit;
    const result = verify();
    new Uint8Array(w.memory.buffer)[address] ^= 1 << bit;
    return result;
  };
  let false_accepts = 0;
  for (let i = 0; i < 25; i++) {
    const index = Math.floor(i * (proof.length - 1) / 24);
    if (flip(statement.length + index, i % 8) !== 0) false_accepts++;
  }
  assert.equal(false_accepts, 0, `${false_accepts}/25 tampered proofs accepted (${proof.length} proof bytes)`);
  assert.ok(proof.length > 8 + 32 + 32, 'SPLF60 header without a proof');
  assert.equal(flip(0, 0), 0, 'changed statement accepted');

  // Time one synchronous verification with prepared key and resident input.
  for (let i = 0; i < 20; i++) assert.equal(verify(), 1);
  const samples = [];
  for (let i = 0; i < 200; i++) {
    const begin = performance.now();
    const result = verify();
    const elapsed = performance.now() - begin;
    assert.equal(result, 1, 'warm proof rejected');
    samples.push(elapsed);
  }
  samples.sort((a, b) => a - b);
  return {
    prepare_ms, median_ms: (samples[99] + samples[100]) / 2, p95_ms: samples[189],
    proof_bytes: proof.length, trials: samples.length, tamper_rejections: 25, false_accepts,
  };
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  assert.ok(process.argv.length <= 3, 'usage: bench_wasm_verify.mjs [fixture-directory | --check-folded-size]');
  const folded = process.argv[2] === '--check-folded-size';
  const bytes = build(folded);
  if (folded) {
    const w = instantiate(bytes, 48 * 1024 - 1);
    for (const name of ['alloc_buf', 'init_vk', 'verify_receipt']) assert.equal(typeof w[name], 'function');
    console.log(JSON.stringify({ feature: 'wasm-folded', wasm_bytes: bytes.length, wasm_imports: 0 }));
  } else {
    const w = instantiate(bytes);
    const result = benchmark(w, ...(process.argv[2] ? fixture(process.argv[2]) : generate()));
    console.log(JSON.stringify({ ...result, wasm_bytes: bytes.length, wasm_imports: 0, clean: true }));
  }
}
