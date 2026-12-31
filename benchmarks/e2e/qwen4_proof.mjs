// node qwen4_proof.mjs READER.wasm MODEL_DIR RECEIPT_DIR
import assert from "node:assert/strict";
import { closeSync, openSync, readFileSync, readSync } from "node:fs";
import { join } from "node:path";

const [reader, model, dir] = process.argv.slice(2);
const statement = readFileSync(join(dir, "statement"));
const proof = readFileSync(join(dir, "proof"));
const files = [1, 2].map(i => openSync(join(model, "UD-Q4_K_M",
  `Qwen4-35B-A3B-UD-Q4_K_M-0000${i}-of-00002.gguf`), "r"));
let corrupt = false;
let pages = 0;
const address = p => typeof p === "bigint" ? Number(p) : p >>> 0;
function page(shard, offset, ptr, n) {
  const data = new Uint8Array(api.memory.buffer, address(ptr), n);
  const got = readSync(files[shard], data, 0, n, Number(offset));
  if (corrupt) data[0] ^= 1;
  ++pages;
  if (process.env.SPLIFF_QWEN_LOG && pages % 512 === 0)
    console.error(`Read ${pages} pages, Wasm memory ${api.memory.buffer.byteLength / 1048576} MiB`);
  return got;
}
const { instance: { exports: api } } =
  await WebAssembly.instantiate(readFileSync(reader), { qwen: { page } });
assert.ok(statement.length + proof.length <= 0xffffffff);
const ptr = address(api.input(statement.length + proof.length));
const memory = () => new Uint8Array(api.memory.buffer, ptr, statement.length + proof.length);
memory().set(statement);
memory().set(proof, statement.length);
const verify = () => api.verify(statement.length);
function reject(i, bit) {
  memory()[i] ^= bit;
  assert.equal(verify(), 0);
  memory()[i] ^= bit;
}
for (const i of [0, 36, statement.length - 4]) reject(i, 1);
for (const i of [0, 26*64*8]) reject(statement.length+i, 1);
for (let i=0; i<25; ++i)
  reject(statement.length + Math.floor((i+0.5)*proof.length/25), 1 << (i%8));
corrupt = true;
const previous = pages;
assert.equal(verify(), 0);
assert.equal(pages, previous + 1);
corrupt = false;
pages = 0;
const start = performance.now();
assert.equal(verify(), 1);
console.log(`Wasm accepted in ${(performance.now()-start)/1000}s. Read ${pages} pages. Rejected model, prompt, generated token, page and 25/25 proof changes.`);
for (const fd of files) closeSync(fd);
