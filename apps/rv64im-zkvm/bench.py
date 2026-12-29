"""Separate processes, equal statements, fresh randomized proofs."""
import os, sys, subprocess, json, pathlib, time, shutil
root=pathlib.Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(TMPDIR=str(root/'tmp'),CLANG_MODULE_CACHE_PATH=str(root/'tmp/modules'),PYTHONDONTWRITEBYTECODE='1')
exe='build/rv'
names=['fibonacci','sha256_guest','chain50','chain88','ram_pointer_chase']
def run(args):
    t=time.monotonic()
    cmd=(['build/check']+args[2:]) if args[0]=='verify' else [exe]+args
    p=subprocess.run(list(map(str,cmd)),capture_output=True,text=True)
    if p.returncode:
        print(args,p.stderr,p.stdout,flush=True)
        raise RuntimeError('child failed')
    x=json.loads(p.stdout)
    x['process_ms']=(time.monotonic()-t)*1000
    return x
def pair(n,guest,trial,out):
    if shutil.disk_usage('.').free < 8*2**30: raise RuntimeError('disk too full')
    data=[]
    for engine in (['cpu','metal'] if trial%2==0 else ['metal','cpu']):
        args=[f'build/{guest}.bin',f'artifacts/{engine}.claim',f'artifacts/{engine}.receipt']
        p=run([engine,*args,n])
        v=run(['verify',*args])
        assert p['transcript']==v['transcript'] and p['retired']==v['retired']==n
        assert p['bytes']==v['bytes']==os.path.getsize(args[2])
        with open(args[1],'rb') as f: state=f.read()
        assert len(state) == 344 + (os.path.getsize(args[0]) if os.path.getsize(args[0])>4096 else 0)
        assert p['image']==state[-344:-312].hex()
        record=dict(guest=guest,trial=trial,prover=p,verifier=v,statement=state.hex(),image_bytes=os.path.getsize(args[0]))
        data.append(record)
        print(trial,guest,n,engine,p['bits_per_cycle'],'bits/cycle',p['MHz'],'MHz',
              round(p['wall_ms'],1),round(v['wall_ms'],1),p['bytes'],flush=True)
    assert data[0]['statement']==data[1]['statement']
    assert data[0]["prover"]["transcript"]!=data[1]["prover"]["transcript"]
    assert data[0]["prover"]["committed_bits"]==data[1]["prover"]["committed_bits"]
    for name in ("cpu","metal"): pathlib.Path(f"artifacts/{name}.receipt").unlink()
    for r in data: out.write(json.dumps(r)+'\n')
    out.flush()
if __name__=='__main__':
    filename=sys.argv[1] if len(sys.argv)>1 else 'results/run-'+str(time.time_ns())+'.jsonl'
    with open(filename,'x') as out:
        for k in range(int(sys.argv[2]) if len(sys.argv)>2 else 1):
            for n in [2**18,2**20]:
                for guest in names: pair(n,guest,k,out)
