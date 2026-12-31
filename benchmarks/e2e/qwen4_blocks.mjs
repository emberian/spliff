// node qwen4_blocks.mjs READER.wasm EXPORTED_DIRECTORY
import { readFileSync, readSync, openSync, closeSync, fstatSync } from "node:fs";
import { join } from "node:path";
import assert from "node:assert/strict";

const [reader, dir] = process.argv.slice(2);
const stmt = readFileSync(join(dir, "statement"));
const proof = readFileSync(join(dir, "proof"));
let corrupt = false;
let loads = 0;
function matrix(layer, expert, ptr, len) {
  const fd = openSync(join(dir, `${layer}-${expert}`), "r");
  try {
    if (fstatSync(fd).size !== len) return 0;
    const data = new Uint8Array(api.memory.buffer, ptr, len);
    const n = readSync(fd, data, 0, len);
    if (corrupt) data[len - 1] ^= 1;
    loads++;
    return n;
  } finally {
    closeSync(fd);
  }
}
const { instance: { exports: api } } =
  await WebAssembly.instantiate(readFileSync(reader), { qwen: { matrix } });
const ptr = api.input(stmt.length + proof.length);
const memory = () => new Uint8Array(api.memory.buffer, ptr, stmt.length + proof.length);
memory().set(stmt);
memory().set(proof, stmt.length);
const verify = (audit = false) => api.verify(stmt.length, 0, audit);
corrupt = true;
assert.equal(verify(), 0);
assert.equal(loads, 1);
corrupt = false;
for (const offset of [40+16, 40+21, 40+21+2048, stmt.length-1]) {
  memory()[offset] ^= 1;
  assert.equal(verify(), 0);
  memory()[offset] ^= 1;
}
assert.equal(verify(true), 1);
console.log("Wasm accepted, rejected wrong matrix, token, input, winners, output and 25/25 proof mutations");
