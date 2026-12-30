// Use one CPU via taskset. The verifier gets only the three serialized files.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';

const [mode, binary, dir] = process.argv.slice(2);
assert.ok(['native', 'wasm'].includes(mode));
const slot = Number(basename(dir));
assert.ok([482653434, 482658242].includes(slot));
const key = join(dir, 'relation.srel');
const statement = readFileSync(join(dir, 'statement.bin'));
const proof = readFileSync(join(dir, 'proof.bin'));
assert.equal(proof.subarray(0, 6).toString(), 'SPLF60');
assert.ok([4, 5, 6, 7].includes(proof[73]), 'expected standalone fold');
const tables = proof.readUInt16LE(74);
assert.equal(tables, 48);

// The statement packs public ties without byte padding after the bitmap.
const accounts = 644 + 64;
const amount = accounts + 4 * 238 * 8;
const lattice = amount + 64;
const bank = lattice + 32 * 1024 + 72 * 8;
const leader = bank + 256;
const vote = leader + (slot === 482658242 ? 58 : 24) * 768;
const block = vote + (43 + 96 + 48) * 8;
const bit = i => (statement[i >> 3] >> (i & 7)) & 1;
const integer = (base, n) => Array.from({length: n}, (_, i) => bit(base + i) * 2 ** i)
  .reduce((x, y) => x + y, 0);
const word = base => integer(base, 32) + 2 ** 32 * integer(base + 32, 32);
assert.equal(word(block), slot);
assert.equal(word(vote + 8), slot === 482658242 ? slot : 482653432);
assert.equal(word(amount), slot === 482658242 ? 220000000 : 22814158);
const bankHash = Buffer.from(Array.from({length: 32}, (_, i) => integer(bank + i * 8, 8)));
assert.equal(bankHash.toString('hex'), slot === 482658242
  ? '0bf66969456272121b4b5c842a533c4e59c75514936a5285ad9ebc89e3a11c12'
  : 'cd9868f8c802f77aaeb5ae5e5f74f3c6a3be478c1ee1ac33be69e57e0c19b1c2');
const signers = Array.from({length: 644}, (_, i) => bit(i)).reduce((x, y) => x + y, 0);
assert.equal(signers, slot === 482658242 ? 426 : 445);
for (let i = 0; i < 256; ++i) assert.equal(bit(bank + i), bit(block + 64 + i));
const changes = [0, amount, lattice + 512, bank, leader, leader + 512,
  vote + 43 * 8, vote + 139 * 8, block + 320];
assert.equal(statement.subarray(Math.ceil((block + 576) / 8), Math.ceil((block + 576) / 8) + 10)
  .toString(), 'SPLIFF-APP');

function check(verify) {
  const ms = verify(true);
  assert.ok(Number.isFinite(ms) && ms > 0);
  console.log(JSON.stringify({slot, mode, tables, signers, verify_ms: ms, proof_bytes: proof.length}));
  for (const i of changes) {
    statement[i >> 3] ^= 1 << (i & 7);
    verify(false);
    statement[i >> 3] ^= 1 << (i & 7);
  }
  // Change the key digest and the first coefficient of the root commitment.
  for (const offset of [8, 76 + 48 * tables]) {
    proof[offset] ^= 1;
    verify(false);
    proof[offset] ^= 1;
  }
  console.log(JSON.stringify({slot, mode, rejected_statement: changes.length, rejected_proof: 2}));
}

if (mode === 'native') {
  const tmp = mkdtempSync(join(dir, 'check-'));
  const stmt = join(tmp, 'statement.bin');
  const receipt = join(tmp, 'proof.bin');
  try {
    check(valid => {
      writeFileSync(stmt, statement);
      writeFileSync(receipt, proof);
      const run = spawnSync(binary, ['verify', key, stmt, receipt], {
        encoding: 'utf8', env: {...process.env, RAYON_NUM_THREADS: '1'}
      });
      assert.equal(run.status, valid ? 0 : 1, run.stderr);
      if (!valid) return assert.match(run.stderr, /receipt rejected/);
      return Number(run.stdout.match(/standalone verify ([\d.]+) ms/)[1]);
    });
  } finally {
    rmSync(tmp, {recursive: true});
  }
} else {
  const module = new WebAssembly.Module(readFileSync(binary));
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const w = new WebAssembly.Instance(module).exports;
  const bytes = readFileSync(key);
  const ptr = w.alloc_buf(Math.max(bytes.length, statement.length + proof.length)) >>> 0;
  assert.ok(ptr);
  const put = (at, data) => new Uint8Array(w.memory.buffer, at, data.length).set(data);
  put(ptr, bytes);
  assert.equal(w.init_vk(ptr, bytes.length), 1);
  const p = ptr + statement.length;
  try {
    check(valid => {
      put(ptr, statement);
      put(p, proof);
      const start = performance.now();
      const ok = w.verify_receipt(ptr, statement.length, p, proof.length);
      const ms = performance.now() - start;
      assert.equal(ok, Number(valid));
      return ms;
    });
  } finally {
    console.log(JSON.stringify({wasm_memory_bytes: w.memory.buffer.byteLength}));
  }
}
