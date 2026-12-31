// Use one CPU via taskset. Supply the key digest from a trusted capture.
import { createHash } from 'node:crypto';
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
assert.equal(proof[73], 6, 'expected B4 standalone fold');
const tables = proof.readUInt16LE(74);
const pre = slot === 482658242
  ? '575d441a9a169ece7f1a2efc4713038c2dcdacf26bb8f7f0c22f5492780b2e67'
  : '19b5d1f8559c2630b3f38b01a7a4d0b10adb69242aaf6dfd96c8e84ae15fd53d';

// The statement packs public ties without byte padding after the bitmap.
const accounts = 644 + 256 + 64;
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
assert.equal(word(block + 576), word(vote + 8));
assert.equal(Buffer.from(Array.from({length: 32}, (_, i) => integer(644 + i * 8, 8))).toString('hex'), pre);
assert.equal(word(vote + 8), slot === 482658242 ? slot : 482653432);
assert.equal(word(amount), slot === 482658242 ? 220000000 : 22814158);
const bankHash = Buffer.from(Array.from({length: 32}, (_, i) => integer(bank + i * 8, 8)));
assert.equal(bankHash.toString('hex'), slot === 482658242
  ? '0bf66969456272121b4b5c842a533c4e59c75514936a5285ad9ebc89e3a11c12'
  : 'cd9868f8c802f77aaeb5ae5e5f74f3c6a3be478c1ee1ac33be69e57e0c19b1c2');
const signers = Array.from({length: 644}, (_, i) => bit(i)).reduce((x, y) => x + y, 0);
assert.equal(signers, slot === 482658242 ? 426 : 445);
for (let i = 0; i < 256; ++i) assert.equal(bit(bank + i), bit(block + 64 + i));
const changes = [0, 644, amount, lattice + 512, bank, leader, leader + 512,
  vote + 43 * 8, vote + 139 * 8, block, block + 320, block + 576];
assert.equal(statement.subarray(Math.ceil((block + 640) / 8), Math.ceil((block + 640) / 8) + 10)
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
  const trusted = process.env.SLOT_VK ? ['--vk-digest', process.env.SLOT_VK] : ['--input', process.env.SOLCAP_DIR];
  assert.ok(trusted[1], 'supply SLOT_VK or SOLCAP_DIR');
  const tmp = mkdtempSync(join(dir, 'check-'));
  const stmt = join(tmp, 'statement.bin');
  const receipt = join(tmp, 'proof.bin');
  try {
    check(valid => {
      writeFileSync(stmt, statement);
      writeFileSync(receipt, proof);
      const run = spawnSync(binary, ['solana', 'verify', String(slot), key, stmt, receipt,
        '--pre-lattice-digest', pre, '--profile', 'zero-abort', ...trusted,
        ...(slot === 482658242 ? ['--require-finality'] : [])], {
        encoding: 'utf8', env: {...process.env, RAYON_NUM_THREADS: '1'}
      });
      assert.equal(run.status, valid ? 0 : 1, run.stderr);
      if (!valid) return assert.match(run.stderr, /receipt rejected|lattice digest mismatch|inconsistent slot|does not finalize/);
      assert.ok(run.stdout.includes('columns=5'));
      assert.ok(run.stdout.includes('same_slot_finality=' + (slot === 482658242)));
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
  assert.equal(createHash('sha256').update(bytes).digest('hex'), process.env.SLOT_VK_SHA256,
    'set SLOT_VK_SHA256 to the expected SHA-256 of the trusted key for the raw Wasm benchmark');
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
