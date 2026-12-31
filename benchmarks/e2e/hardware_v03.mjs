// From a clean working directory with batch/ tree fixtures. See pq_signatures_v03.md.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const win = process.platform === 'win32',
  mac = process.platform === 'darwin';
const release = join(process.env.CARGO_TARGET_DIR || 'target', 'release');
const exe = (name) => join(release, name) + (win ? '.exe' : '');
const engine = mac ? 'metal' : 'cuda';
const threads = process.env.RAYON_NUM_THREADS || (win ? '8' : mac ? '12' : '6');
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const read = (dir, file) => readFileSync(join(dir, file));
const put = (dir, file, data) => writeFileSync(join(dir, file), data);
const wasm = process.env.VERIFY_WASM || 'spliff_verify.wasm';
const self = fileURLToPath(import.meta.url);

function wasmVerify(dir) {
  const mod = new WebAssembly.Module(readFileSync(wasm));
  assert.deepEqual(WebAssembly.Module.imports(mod), []);
  const w = new WebAssembly.Instance(mod).exports;
  const key = read(dir, 'relation.srel'),
    s = read(dir, 'statement.bin'),
    p = read(dir, 'proof.bin');
  const ptr = w.alloc_buf(Math.max(key.length, s.length + p.length)) >>> 0;
  assert.ok(ptr, 'Wasm input allocation');
  new Uint8Array(w.memory.buffer, ptr, key.length).set(key);
  assert.equal(w.init_vk(ptr, key.length), 1);
  new Uint8Array(w.memory.buffer, ptr, s.length + p.length).set(Buffer.concat([s, p]));
  const verify = () => w.verify_receipt(ptr, s.length, ptr + s.length, p.length);
  assert.equal(verify(), 1);
  const times = [];
  for (let i = 0; i < 3; i++) {
    const start = performance.now();
    const accepted = verify();
    times.push(performance.now() - start);
    assert.equal(accepted, 1);
  }
  console.log(times.sort((a, b) => a - b)[1].toFixed(3));
}

function run(cmd, verify = false, log) {
  const env = {
    ...process.env,
    SPLIFF_FOLDED_TIMINGS: '1',
    RAYON_NUM_THREADS: verify ? '1' : threads,
  };
  if (!mac) env.SPLIFF_CUDA_B4 = 'imma';
  if (win) {
    // Quote each argument independently for the PowerShell literal array.
    const args = cmd.map((x) => "'" + x.replaceAll("'", "''") + "'").join(',');
    const script = `
      $ErrorActionPreference = 'Stop'
      $a = @(${args})
      $p = New-Object Diagnostics.Process
      $p.StartInfo.FileName = $a[0]
      $p.StartInfo.Arguments = ($a[1..($a.Length-1)] | ForEach-Object { '"' + $_ + '"' }) -join ' '
      $p.StartInfo.UseShellExecute = $false
      [void]$p.Start()
      $p.ProcessorAffinity = [IntPtr]${verify ? '1' : '21845'}
      $peak = 0L
      while (!$p.WaitForExit(5)) {
        $p.Refresh()
        if (!$p.HasExited) { $peak = [Math]::Max($peak, $p.PeakWorkingSet64) }
      }
      Write-Output "RSS_BYTES=$peak"
      exit $p.ExitCode`;
    cmd = [
      'powershell.exe',
      '-NoProfile',
      '-NonInteractive',
      '-EncodedCommand',
      Buffer.from(script, 'utf16le').toString('base64'),
    ];
  } else if (!mac && verify) {
    cmd = ['taskset', '-c', process.env.VERIFY_CPU || '0', ...cmd];
  } else if (!verify) {
    cmd = mac
      ? ['/usr/bin/time', '-l', ...cmd]
      : [
          'python3',
          '-c',
          'import resource,sys,subprocess; rc=subprocess.call(sys.argv[1:]); print("RSS_BYTES=%d"%(1024*resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)); sys.exit(rc)',
          ...cmd,
        ];
  }
  const r = spawnSync(cmd[0], cmd.slice(1), { env, encoding: 'utf8', maxBuffer: 32 << 20 });
  const out = r.stdout + '\n' + r.stderr;
  if (log) writeFileSync(log, out);
  if (r.error) throw r.error;
  assert.equal(r.status, 0, out.slice(-1200));
  return out;
}

const jobs = [];
const args = process.argv.slice(2);
const narrow = args.includes('--narrow-pq');
for (const [name, counts] of Object.entries({
  fibonacci: [65536, 1048576, 4194079, 13421000],
  sha256: [65536, 1048576],
  chacha20: [65536],
  ipv4: [65536],
  mul_chain50: [65536, 1048576, 4194304],
  ram_pointer_chase: [131072],
  state_rollup: [1024],
}))
  for (const n of counts) jobs.push(['rv64im', name, n, 128]);
jobs.push(['rv64im', 'state_rollup', 1024, 1024]);
jobs.push(['rv64im', 'state_rollup', 1024, 1024, 1, 'cpu']);
for (const [name, counts] of Object.entries({
  'slh-dsa-64': [2, 16, 64],
  'leanxmss-blake3': [1300, 1408],
  'leanxmss-sha256': [1300, 1408],
  'ml-dsa-44': [64, 256],
}))
  for (const n of counts) {
    const large = name.startsWith('leanxmss') || (name === 'slh-dsa-64' && n === 64);
    jobs.push(['pq', name, n, large && !narrow ? 1024 : 128]);
  }
for (const name of ['sha256', 'blake3', 'simon128', 'keccak'])
  for (let i = 0; i <= 3; i++) jobs.push(['hashes', name, 65536, 1024, i]);

function measure([suite, name, n, k, sample = 1, backend = engine], dir, checkOnly) {
  const rollup = name === 'state_rollup',
    wide = suite !== 'hashes' && k === 1024;
  if (!checkOnly) {
    mkdirSync(dir);
    if (mac) put(dir, 'load', run(['uptime'], true));
    const args = [
      (wide && backend !== 'cpu' && process.env.WIDE_CLI) || exe('spliff'),
      suite,
      rollup ? 'rollup-chain' : name,
      rollup ? '--blocks' : '--rows',
      String(n),
      '--engine',
      backend,
      '--profile',
      'zero-abort',
      '--srel',
      join(dir, 'relation.srel'),
      '--statement',
      join(dir, 'statement.bin'),
      '--out',
      join(dir, 'proof.bin'),
    ];
    if (suite === 'pq' && name !== 'ml-dsa-44') args.push('--input', 'batch');
    if (wide) args.push('--fold-k', '1024');
    run(args, false, join(dir, 'log'));
  }
  const log = read(dir, 'log').toString();
  const proof = read(dir, 'proof.bin');
  const cols = suite === 'hashes' ? 5 : 3;
  const [, size, ms] = log.match(
    /zero-abort\s+(\d+) bytes .*?prove ([\d.]+) ms\s+standalone verify/,
  );
  assert.match(log, new RegExp('columns=' + cols + ' transcript=masked'));
  assert.equal(proof.length, Number(size));
  assert.equal(proof.subarray(0, 8).toString('hex'), '53504c4636300200');
  assert.equal(proof[72], 2);
  assert.equal(proof[73], cols + 1);
  const tables = [...log.matchAll(/rows=(\d+) wires=(\d+) hints=(\d+)/g)];
  assert.equal(tables.length, proof.readUInt16LE(74));
  let bits = 0;
  for (const [i, [, rows, width]] of tables.entries()) {
    const at = 76 + 48 * i;
    assert.equal(proof.readUInt16LE(at), i);
    assert.equal(Number(proof.readBigUInt64LE(at + 2)), +rows);
    assert.equal(proof.readUInt32LE(at + 10), Math.ceil(+rows / k));
    assert.equal(proof.readUInt16LE(at + 14), 1);
    bits += rows * width;
  }
  if (wide) assert.match(log, /Fold K=1024/);
  const units = rollup ? +log.match(/(\d+) retirements/)[1] : n;
  if (rollup) assert.equal(units, 15138816);
  const rss = +(log.match(/RSS_BYTES=(\d+)/) || log.match(/(\d+)\s+maximum resident set size/))[1];
  assert.ok(rss > 0);
  const load = mac
    ? +read(dir, 'load')
        .toString()
        .match(/load averages?:\s*([\d.]+)/)[1]
    : '';
  const r = {
    suite,
    name,
    n,
    units,
    k,
    sample,
    backend,
    threads,
    load,
    cols,
    selected: log.match(/Selected engine\s+(\S+)/)[1],
    resident: log.match(/folded resident=(true|false)/)[1],
    rows: tables.map((t) => t[1]).join('+'),
    wires: tables.map((t) => t[2]).join('+'),
    bits,
    prepare_ms: +log.match(/prepared in ([\d.]+) ms/)[1],
    prove_ms: +ms,
    stage1_ms: +log.match(/folded commit_w0 ms=[\d.]+ elapsed_ms=([\d.]+)/)[1],
    rss,
    proof_bytes: proof.length,
    proof_sha256: sha(proof),
    vk: proof.subarray(8, 40).toString('hex'),
    statement: proof.subarray(40, 72).toString('hex'),
  };
  assert.ok(r.selected.startsWith('spliff-' + backend), r.selected);
  assert.ok(r.prove_ms >= r.stage1_ms && r.stage1_ms > 0);
  if (sample) {
    const native =
      checkOnly && existsSync(join(dir, 'verify'))
        ? read(dir, 'verify').toString()
        : run([exe(join('examples', 'b4_standalone')), 'verify', dir], true, join(dir, 'verify'));
    r.verify_ms = +native.match(/,native,([\d.]+),25,1\s/)[1];
    r.rejected = 25;
    if (suite === 'pq') {
      const out = run(
        [process.execPath, '--single-threaded', self, 'wasm', dir],
        true,
        join(dir, 'wasm'),
      );
      r.wasm_ms = Number(out.trim().split(/\s/)[0]);
      assert.ok(r.wasm_ms > 0);
    }
  }
  put(dir, 'result.json', JSON.stringify(r) + '\n');
  console.log(JSON.stringify(r));
}

if (args[0] === 'wasm') wasmVerify(args[1]);
else {
  const checkOnly = args.includes('--check');
  const filters = args.filter((x) => !['--check', '--narrow-pq'].includes(x));
  let count = 0;
  assert.ok(filters.length, 'choose pq, rv64im, hashes, or an individual directory name');
  for (const job of jobs) {
    const [suite, name, n, k, i = 1] = job;
    const dir =
      (job[5] === 'cpu' ? 'cpu-' : '') +
      [suite, name, n, name === 'state_rollup' ? k : i].join('-');
    if (!filters.includes(suite) && !filters.includes(dir)) continue;
    count++;
    console.error(new Date().toISOString(), dir);
    try {
      measure(job, dir, checkOnly);
    } catch (e) {
      console.error(dir, e.message);
      process.exitCode = 1;
    }
  }
  assert.ok(count, 'no matching cases');
}
