"""Run from this directory with python3 ../../scripts/locked.py python3 run.py results."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager

fd = int(os.environ['BENCH_LOCK_FD'])
output = Path(sys.argv[1])
output.mkdir(exist_ok=False)
log = (output/'events.log').open('w', buffering=1)
env = (output/'host.txt').open('w')
for cmd in [['date','-u'],['sw_vers'],['sysctl','machdep.cpu.brand_string','hw.ncpu','hw.memsize'],
            ['clang++','--version'],['uptime']]:
    subprocess.run(cmd,check=True,stdout=env)
print('lock',os.fstat(fd).st_ino,'pid',os.getpid(),file=env)
env.close()

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

with (output/'sources.sha256').open('w') as manifest:
    for glob in ['*.mm','*.hpp','*.metal','../../third_party/blake3/*','Makefile','*.public','../../scripts/locked.py','run.py','bench']:
        for p in sorted(Path('.').glob(glob)):
            print(digest(p),p,file=manifest)

expected = {
    'sha': ('57d683b8d68b8429a02101eb45355838fd6c528d141a1fde10f6f6bdba69a137',
            '48b093e30b98a880c4a8460a729373fbfb59dcb5fc48cce71497f551a0df98a7',
            'fcf3edf00ba78a4eb85e87114b5204b80fa46dda48e256e42b11f98ea5dec8da'),
    'simon': ('973a438b54f24170f40439314346a181f0d2ad96405df3c33a0dc9d4ca3c7120',
              '67fd7c30f3f9fa2f8408fd9854e797f7fa58482767e05d986b3c35ff1b03b7e7',
              '30dc2376af26994bf100ce682e0cd8381354065baa6f9b050569a4088ff314fc')
}
def require(cond, *why):
    if not cond:
        raise RuntimeError(why)
def read(worker, sentinel):
    p,label=worker
    lines=[]
    for line in p.stdout:
        line=line.strip()
        print(label,line,file=log)
        if line==sentinel:
            return lines
        lines.append(line)
    raise RuntimeError((label,p.wait(),lines))
@contextmanager
def worker(*args):
    proc = subprocess.Popen(['./bench',*args],pass_fds=(fd,),stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,text=True,bufsize=1)
    w=proc, '/'.join(args)
    try:
        read(w,'READY')
        yield w
    finally:
        proc.stdin.close()
        code=proc.wait()
        proc.stdout.close()
        if code and sys.exc_info()[0] is None:
            raise RuntimeError((w[1],code))
def request(worker,trial,file,prefix):
    print(trial,file,file=worker[0].stdin,flush=True)
    lines=read(worker,'DONE')
    return next(line.split(',')[1:] for line in lines if line.startswith(prefix+','))
def writer(file,header):
    obj=csv.writer((output/file).open('w',buffering=1))
    obj.writerow(header.split())
    return obj

measure=writer('runs.csv','work backend arm position trial bytes trace commit projection common early late fold tie gate encode prove rss resident footprint gpu C Y wire tied result decode checks verify')
faults=writer('faults.csv','work backend arm fault offset verdict wire')
hashes={}
syndromes={}
def run(work,backend,arms,cycles,tmp):
    public,c_hash,gram_hash=expected[work]
    require(digest(work+'.public')==public,work,'public')
    path=tmp/'receipt.proof'
    n,d=(1769472,21) if work=='sha' else (2228224,22)
    with ExitStack() as stack:
        provers={a:stack.enter_context(worker('prove',work,a,backend)) for a in arms}
        receivers={a:stack.enter_context(worker('receiver',work,a,'cpu')) for a in arms}
        for trial in range(cycles+1):
            # Four cyclic shifts, rotating the supplement too.
            shift=(trial+int(backend=='metal')+2*int(work=='simon'))%len(arms)
            order=arms[shift:]+arms[:shift]
            for pos,a in enumerate(order):
                try:
                    row=request(provers[a],trial,path,'PROVE')
                    ver=request(receivers[a],trial,path,'VERIFY')
                    require(ver[1]=='ACCEPT' and ver[-1]==row[-2] and row[-1]=='1',row,ver)
                    require(int(row[1])==path.stat().st_size and row[-4]==c_hash,row)
                    require(syndromes.setdefault(work,row[-3])==row[-3],'Y',row)
                    protocol='A' if a=='BW' else a
                    require(hashes.setdefault((work,protocol),row[-2])==row[-2],'wire',row)
                    if not trial:
                        sha=digest(path)
                        print('SHA256',work,backend,a,sha,file=log)
                        if a=='C':
                            require(sha==gram_hash,'reference',work,sha)
                    measure.writerow([work,backend,a,pos,*row,*ver[1:-1]])
                    print(work,backend,a,trial,'prove',row[12],'gate',row[10],'verify',ver[-2],flush=True)
                    if not trial:
                        z=2097152+262144+(262144 if a=='C' else (d+8)*72+256*24)
                        sc=z+36*n if a=='C' else 2097152+262144
                        for name,offset in [('round',sc+7*72),('Wprime',z+18*n)]:
                            with path.open('r+b') as f:
                                f.seek(offset)
                                old=f.read(1)
                                f.seek(offset)
                                f.write(bytes([old[0]^1]))
                            bad=request(receivers[a],-1,path,'VERIFY')
                            require(bad[1] in ('sumcheck','transpose','integer','commitment','projection'),bad)
                            faults.writerow([work,backend,a,name,offset,bad[1],bad[-1]])
                            with path.open('r+b') as f:
                                f.seek(offset)
                                f.write(old)
                finally:
                    path.unlink(missing_ok=True)
        for a in arms:
            try:
                row=request(provers[a],-1,path,'PROVE')
                ver=request(receivers[a],-1,path,'VERIFY')
                require(row[-1]=='0' and row[-4]==c_hash and row[-3]==syndromes[work],row)
                require(ver[1]=='transpose' and row[-2]==ver[-1],row,ver)
                faults.writerow([work,backend,a,'V',17*n+1001*(64 if work=='sha' else 256)+13,ver[1],ver[-1]])
            finally:
                path.unlink(missing_ok=True)
        print('FAULTS PASS',work,backend,flush=True)

with (output/'checks.log').open('w') as out:
    subprocess.run(['./bench','test'],pass_fds=(fd,),check=True,stdout=out)
with tempfile.TemporaryDirectory(dir='tmp') as tmp:
    if len(sys.argv)>2:
        run(sys.argv[2],sys.argv[3],sys.argv[4:],0,Path(tmp))
    else:
        for work,backends in [('sha',['cpu','metal']),('simon',['metal','cpu'])]:
            for backend in backends:
                run(work,backend,['A','B','C','BW'],5,Path(tmp))
print('DONE',flush=True)
