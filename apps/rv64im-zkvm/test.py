"""Black-box machine-code, arithmetic, transport, and receipt tests. Run via make test."""
import hashlib, os, pathlib, json, struct, subprocess, random
from pathlib import Path
fd=int(os.environ["BENCH_LOCK_FD"])
exe='build/rv'
M=(1<<64)-1
def child(args, reject=''):
    cmd=['build/check',*args[1:]] if args[0]=='verify' else [exe,*args]
    p=subprocess.run(list(map(str,cmd)),text=True,capture_output=True,pass_fds=(fd,))
    if reject:
        assert p.returncode==1 and reject in p.stderr, (args,p.stderr,p.stdout)
        print('PASS',reject,'=>',p.stderr.strip())
        return
    assert p.returncode==0,(args,p.stderr)
    return json.loads(p.stdout)
def raw(name,words):
    path=Path('tmp')/(name+'.bin')
    path.write_bytes(struct.pack('<%dI'%len(words),*words))
    return str(path)
def demo(image,count,fault='',reject='',save='tmp/test',engine='cpu'):
    args=[image,save+'.claim',save+'.receipt']
    p=child([engine,*args,count]+([fault] if fault else []))
    v=child(['verify',*args],reject)
    if not reject: assert p['transcript']==v['transcript']
    return args,p
def rows(args,n):
    with open(args[2],'rb') as f:
        f.seek(16)
        yield from struct.iter_unpack('<9Q6I',f.read(n*96))
def signed(x,b=64):
    return ((x+(1<<(b-1)))%(1<<b))-(1<<(b-1))
def conformance():
    # These encoded instructions use all M funct3 values. Account for
    # word width, truncation toward zero, divide by zero and signed overflow
    # with arbitrary-precision Python arithmetic.
    tests=[]
    rng=random.Random(0x2147)
    inputs=[(0,0),(1,0),(M,0),(1<<63,M),(1<<31,M),(M,2),(1<<63,3),(M,M),(64,1)]
    inputs += [(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(85)]
    words=[]
    for i,(x,y) in enumerate(inputs):
        # Load operands at the end of this immutable image via LUI/LD.
        words += [0x000200b7, (16*i)<<20 | 0x0b103, (16*i+8)<<20 | 0x0b183]
        for b in [64,32]:
            w=(1<<b)-1
            for f in range(8):
                if b==32 and 1<=f<=3: continue
                a,c=x&w,y&w
                if f in [1,2,4,6]: a=signed(a,b)
                if f in [1,4,6]: c=signed(c,b)
                q=abs(a)//abs(c)*(-1 if (a<0)^(c<0) else 1) if c else -1
                z=[a*c,a*c>>64,a*c>>64,a*c>>64,q,q,a-c*q,a-c*q][f]
                words.append(0x02310233 | f<<12 | (8 if b==32 else 0))
                tests.append((len(words)-1,signed(z,b)&M))
    words.append(0x73)
    image=raw('arith',words+[0]*(16384-len(words))+[v>>shift&0xffffffff for p in inputs for v in p for shift in [0,32]])
    args,p=demo(image,len(words)+5)
    assert p['halt']==1 and p['retired']==len(words)
    trace=list(rows(args,len(words)))
    for i,z in tests:assert trace[i][4]==z,(i,trace[i],z)
    print('PASS',len(tests),'full-width and word M cases, ECALL, nonuniform padding')
def isa():
    # Generate every integer ALU operation with unmodified assembler encodings.
    asm=['.globl _start','_start:']
    targets=[]
    rng=random.Random(44)
    for x,y in [(M,63),(1<<63,32),(0,1),(1<<31,0),(M-3,127)]+[(rng.getrandbits(64),rng.getrandbits(64)) for _ in range(20)]:
        asm.extend([f'li a0, {signed(x)}',f'li a1, {signed(y)}'])
        for width in [32,64]:
            for imm in [False,True]:
                b=rng.randrange(-2048,2048)&M if imm else y
                shift=b%(width)
                candidates=dict(add=x+b,sub=x-b,sll=x<<shift,srl=(x%(1<<width))>>shift,sra=signed(x,width)>>shift)
                if width==64:candidates.update({'slt':int(signed(x)<signed(b)),'sltu':int(x<b),'and':x&b,'or':x|b,'xor':x^b})
                for op,z in candidates.items():
                    if imm and op=='sub': continue
                    arg='a1' if not imm else str(shift if op in ['sll','srl','sra'] else signed(b))
                    name=('sltiu' if op=='sltu' and imm else op+'i' if imm else op)+('w' if width==32 else '')
                    asm.append(f'{name} a2, a0, {arg}')
                    targets.append(signed(z,width)&M)
    asm+=['li a0, -1','li a1, 4']
    for name,a,b in [('beq',0,0),('bne',0,1),('blt',0,1),('bge',1,0),('bltu',1,0),('bgeu',0,1)]:
        asm.extend([f'{name} a{a},a{b},1f','ebreak','1:'])
    asm+=['li a0, -4096','li a1, -1','sd zero,0(a0)','sb a1,1(a0)','sh a1,2(a0)','sw a1,4(a0)']
    for op,off,z in [('lb',1,M),('lbu',1,255),('lh',2,M),('lhu',2,65535),('lw',4,M),('lwu',4,2**32-1),('ld',0,M-255)]:
        asm.append(f'{op} a2,{off}(a0)');targets.append(z)
    asm+=['fence','auipc a0,0','jal a1,1f','ebreak','1:','jalr zero,20(a0)','ebreak','ecall']
    Path('tmp/isa.S').write_text('\n'.join(asm)+'\n')
    llvm=os.environ['LLVM'].rstrip('/')+'/'
    subprocess.run([llvm+'clang','--target=riscv64-unknown-elf','-march=rv64im','-mabi=lp64','-mno-relax','-nostdlib','--ld-path='+os.environ['LLD'],'-Wl,-T,guest/link.ld','tmp/isa.S','-o','tmp/isa.elf'],check=True)
    subprocess.run([llvm+'llvm-objcopy','-O','binary','tmp/isa.elf','tmp/isa.bin'],check=True)
    args,p=demo('tmp/isa.bin',8000)
    assert p['halt']==1
    got=[s[4] for s in rows(args,p['retired']) if (s[9]>>7)&31==12 and (s[9]&127) in [0x13,0x1b,0x33,0x3b,3]]
    assert got==targets,(len(got),len(targets))
    print('PASS',len(got),'ALU/shift/load results plus branches, jumps, sparse byte lanes and fence')
def sha():
    args,p=demo('build/sha256_guest.bin',16384,save='artifacts/sha')
    out={}
    for s in rows(args,p['retired']):
        if 0x300000<=s[6]<0x300020:out[s[6]]=s[2]&0xffffffff
    digest=b''.join(out[i].to_bytes(4,'big') for i in sorted(out))
    assert digest==hashlib.sha256(b'abc').digest()
    print('PASS SHA256(abc)',digest.hex())
    return args
def faults():
    print('ALU result, adjusted claimed register')
    demo('build/fibonacci.bin',5,'alu','sumcheck recurrence')
    print('LD consumed cell')
    demo(raw('read',[0x00003503,0x73]),2,'ld','MemCheck balance')
    print('DIVU witness R=B')
    demo(raw('divu',[0x03700513,0x00b00593,0x02b55533]),3,'div','sumcheck recurrence')
    print('wrong instruction at PC')
    demo('build/fibonacci.bin',10,'fetch','MemCheck balance')
def transport(args):
    a=args.copy();path=Path('tmp/altered');a[2]=str(path)
    blob=bytearray(Path(args[2]).read_bytes())
    for i,label in [(16+16384*96,'prefix commitment'),(16+16384*96+112,'public port fold'),(-1,'sumcheck L^t terminal')]:
        blob[i]^=1
        path.write_bytes(blob);child(['verify',*a],label);blob[i]^=1
    path.write_bytes(blob+b'X');child(['verify',*a],'trailing bytes')
    path.write_bytes(blob[:-1]);child(['verify',*a],'receipt I/O')
    child(['verify','build/fibonacci.bin',*args[1:]],'statement image')
    pub=bytearray(Path(args[1]).read_bytes());pub[56+8*10]^=1
    path.write_bytes(pub);child(['verify',args[0],path,args[2]],'MemCheck balance')
def main():
    assert pow(5,((1<<61)-2)//3,(1<<61)-1)!=1
    conformance();isa();args=sha();faults();transport(args)
    for name in ['fibonacci','sha256_guest','ram_pointer_chase','chain50','chain88']:
        _,flat=demo('build/'+name+'.bin',16384)
        _,elf=demo('build/'+name+'.elf',16384,engine='metal')
        assert all(flat[k]==elf[k] for k in ['pc','halt','a0','memory','m','div','load','store','branch','taken'])
    print('PASS all five static ELF images vs flat binaries')
    print('All checks passed')
if __name__=='__main__':main()
