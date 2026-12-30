// Run from the repository root after building both release examples.
// Each row is emitted only after a separate process has verified the receipt.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {mkdtempSync, readFileSync} from 'node:fs';
import {promisify} from 'node:util';

const run = promisify(execFile);
const cases = [
  ['sha256', 16384], ['sha256', 65536],
  ['blake3', 16384], ['blake3', 65536], ['simon128', 65536],
  ['keccak', 1024], ['keccak', 16384],
  ['slh-dsa-64', 1], ['leanxmss-blake3', 1], ['ml-dsa-44', 1],
  ['rv64im', 65536],
];
const samples = async () => {
  const {stdout} = await run('nvidia-smi.exe', ['-i', '0',
    '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits']);
  const values = stdout.trim().split(',').map(Number);
  assert.equal(values.length, 2);
  assert.ok(values.every(Number.isFinite));
  return values;
};

// These masks select the first sibling of each physical core on this i7.
const pinned = (cmd, verify = false) => run('cmd.exe', ['/d', '/c',
  'start "" /b /wait /affinity ' + (verify ? '1' : '5555') +
  ' target\\release\\examples\\' + cmd], {
  windowsVerbatimArguments: true,
  env: {...process.env, RAYON_NUM_THREADS: verify ? '1' : '8',
        SPLIFF_FOLDED_TIMINGS: '1', SPLIFF_CUDA_B4: 'imma'},
});
const root = mkdtempSync('receipts-');
const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const fields = ['trace','images','commit_c','links','project','commit_yg','fold',
                'b4_quotients','commit_z','commit_w0','b4_range','gram_sumcheck',
                'linear_sumcheck','layers'];
const filters = new Set(process.argv.slice(2));
const engines = ['cuda', 'cpu+cuda'];
if (filters.delete('--reverse')) engines.reverse();
const requireResident = filters.delete('--resident');
console.log(['workload','n','scheme','engine','columns','resident','log_j','host_w_bytes',
  'gpu_free_start_mib','gpu_util_start_pct','gpu_free_min_mib','gpu_util_max_pct','samples',
  'prove_ms','stage1_ms','peak_rss_mib','proof_bytes','verify_median_ms',
  'bit_rejections','changed_statement_rejected','needs_replay',
  ...fields.map(x => x + '_ms'), 'proof_sha256'].join(','));
let failures = 0;
for (const [i, [name, n]] of cases.entries()) {
  let identity;
  for (const scheme of i < 5 ? ['b4','pm60'] : ['pm60']) {
    for (const engine of engines) {
      const key = [name,n,scheme,engine].join('-');
      if (filters.size && !filters.has(key)) continue;
      const dir = root + '/' + key;
      console.error('Running', dir);
      try {
        const [free, util] = await samples();
        let minFree = free, peak = util, count = 0;
        const start = performance.now();
        let active = true;
        const job = pinned(['standalone.exe',engine,scheme,name,n,dir].join(' '))
          .finally(() => { active = false; });
        const monitor = async () => {
          while (active) {
            const [mem, busy] = await samples();
            minFree = Math.min(minFree, mem);
            peak = Math.max(peak, busy);
            count++;
            if (active) await new Promise(r => setTimeout(r, 200));
          }
        };
        const [result, observed] = await Promise.allSettled([job,monitor()]);
        if (result.status === 'rejected') throw result.reason;
        if (observed.status === 'rejected') throw observed.reason;
        const {stdout, stderr} = result.value;
        console.error(stderr.trim(), 'process_ms=' + Math.round(performance.now() - start));
        const [label,w,rows,mode,backend,cols,ms,rss,bytes] = stdout.trim().split(',');
        assert.deepEqual([label,w,rows,mode,backend],['receipt',name,String(n),scheme,engine]);
        const inputs = [hash(dir + '/statement.bin'), hash(dir + '/relation.srel')];
        identity ??= inputs;
        assert.deepEqual(inputs,identity);
        const [,resident,j,host] = stderr.match(/folded resident=(\w+) log_j=(\d+) host_w_bytes=(\d+)/);
        if (requireResident) {
          assert.equal(resident, 'true', key);
          assert.equal(host, '0', key);
          if (scheme === 'b4') assert.match(stderr, /folded range_device=true /);
        }
        const stages = Object.fromEntries([...stderr.matchAll(/folded (\w+) ms=([\d.]+) elapsed_ms=([\d.]+)/g)]
          .map(([,k,v,t]) => [k,[v,t]]));
        for (const f of fields) if (scheme === 'b4' || !f.startsWith('b4_')) assert.ok(stages[f],f);
        const {stdout: accepted} = await pinned('b4_standalone.exe verify ' + dir,true);
        const [,verify] = accepted.trim().match(/,native,([\d.]+),25,1$/);
        console.log([name,n,scheme,engine,cols,resident,j,host,free,util,minFree,peak,count,
          ms,stages.commit_w0[1],rss,bytes,verify,25,1,0,...fields.map(k => stages[k]?.[0] ?? ''),
          hash(dir + '/proof.bin')].join(','));
      } catch (error) {
        failures++;
        console.error(key, error.stderr ?? error);
      }
    }
  }
}
if (failures) process.exitCode = 1;
