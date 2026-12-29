"""One warmup and ten serialized prover/clean verifier pairs per backend."""
import subprocess, os, json, sys
fd=int(os.environ["BENCH_LOCK_FD"])
for backend in ['cpu','metal']:
    tmp='tmp/warm-'+backend
    args=['build/sha256_guest.bin',tmp+'.claim',tmp+'.receipt']
    with subprocess.Popen(['build/warm',backend,*args,'262144'],pass_fds=(fd,),stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True) as loop:
        for i in range(11):
            p=json.loads(loop.stdout.readline())
            v=json.loads(subprocess.check_output(['build/check',*args],pass_fds=(fd,)))
            assert p['transcript']==v['transcript'] and p['bytes']==v['bytes']==os.path.getsize(args[-1])
            print(json.dumps(dict(sample=i,prover=p,verifier=v)),flush=True)
            loop.stdin.write('Y')
            loop.stdin.flush()
        assert loop.wait()==0
subprocess.run(['cmp','tmp/warm-cpu.receipt','tmp/warm-metal.receipt'],check=True)
