"""Black-box machine-code, arithmetic, transport, and receipt tests. Run via make test."""
import hashlib, os, pathlib, json, struct, subprocess, random
from pathlib import Path
fds=(int(os.environ["BENCH_LOCK_FD"]),) if "BENCH_LOCK_FD" in os.environ else ()
# Compare replay to the full host log except for explicit cuts-only checks.
os.environ["RV_REPLAY"]="check"
exe='build/rv'
M=(1<<64)-1
def child(args, reject=''):
    if args[0]=='verify':
        first=1 if Path(args[1]).suffix=='.elf' else 2
        cmd=['build/check',*args[first:]]
    else:
        cmd=[exe,*args]
    p=subprocess.run(list(map(str,cmd)),text=True,capture_output=True,pass_fds=fds)
    if reject:
        assert p.returncode==1 and any(reason in p.stderr for reason in reject.split('|')), (args,p.stderr,p.stdout)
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
    # Substituting an opcode changes the run circuit and can change the
    # number of packed rounds before the first byte-aligned R36 root.
    expected = "linear initial claim" if reject else ""
    if fault == "opcode":
        expected += "|wire padding|invalid opening|noncanonical"
    v=child(['verify',*args],expected)
    if not reject:
        assert p['transcript']==v['transcript']
        assert p["mul_rows"]==p["m"]
        assert p["ram_rows"]==p["load"]+p["store"]
        assert p["committed_bits"]==v["committed_bits"]==p["iw"]*256
        assert 0<p["raw_bits"]<=p["committed_bits"]
    return args,p
def results(image,n):
    out=subprocess.check_output(["build/reference",image,str(n)],text=True,pass_fds=fds)
    return [tuple(map(int,line.split())) for line in out.splitlines()]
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
    _,metal=demo(image,len(words)+5,save='tmp/mcases',engine='metal')
    assert metal['m']==p['m']==len(tests) and p['transcript']!=metal['transcript']
    assert Path('tmp/test.claim').read_bytes()==Path('tmp/mcases.claim').read_bytes()
    trace=results(image,len(words))
    for i,z in tests:assert trace[i][1]==z,(i,trace[i],z)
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
    got=[z for word,z in results(args[0],p['retired']) if (word>>7)&31==12 and (word&127) in [0x13,0x1b,0x33,0x3b,3]]
    assert got==targets,(len(got),len(targets))
    assert p['byte_rows']==65536
    _,gpu=demo('tmp/isa.bin',8000,engine='metal',save='tmp/isa-metal')
    assert gpu['byte_rows']==65536
    assert Path('tmp/isa-metal.claim').read_bytes()==Path(args[1]).read_bytes()
    compact_replay("tmp/isa.bin", 8000, args[1], p["retired"])
    demo('tmp/isa.bin',8000,'byte','altered byte frequency')
    print('PASS',len(got),'ALU/shift/load results plus branches, jumps, sparse byte lanes, byte frequencies and fence')
def long_affine_chain():
    # Consecutive affine XOR results would otherwise grow exponentially
    # in the conservative bound on signed openings.
    words = [0x00100093] + [0x0010c0b3] * 32
    _, p = demo(raw('chain-xor', words), len(words))
    registers = struct.unpack_from('<32Q', Path('tmp/test.claim').read_bytes(), 56)
    assert registers[1] == 0 and p['retired'] == len(words)
    print('PASS repeated affine register writes')

def immediates():
    # This ROM selects the direct permutation path for four distinct shifts.
    words = [0xfff00513, 0x03f51593, 0x43f5d613, 0x01f5569b, 0x41f5571b, 0x73]
    _, p = demo(raw('immediates', words), len(words), engine='metal')
    registers = struct.unpack_from('<32Q', Path('tmp/test.claim').read_bytes(), 56)
    assert registers[11:15] == (1<<63, M, 1, M) and p['halt']==1
    print('PASS immediate-only shifts and word sign extension')

def sha():
    args,p=demo('build/sha256_guest.bin',16384,save='tmp/sha')
    io=Path(args[1]).read_bytes()[-32:]
    digest=struct.pack(">8I",*struct.unpack("<8I",io))
    assert digest==hashlib.sha256(b'abc').digest()
    print('PASS SHA256(abc)',digest.hex())
    return args,p
def faults():
    print('ALU result, adjusted claimed register')
    demo('build/fibonacci.bin',5,'alu','sumcheck recurrence')
    demo(raw('neutral-m',[0x02000033,0x73]),2,engine='metal')
    print('LD consumed cell')
    demo(raw('read',[0x00003503,0x73]),2,'ld','MemCheck balance')
    print('DIVU witness R=B')
    demo(raw('divu',[0x03700513,0x00b00593,0x02b55533]),3,'div','sumcheck recurrence')
    print('M bus substitution with a valid neutral product')
    demo(raw('mul',[0x03700513,0x00b00593,0x02b50533]),3,'mport','MemCheck balance')
    print('wrong instruction at PC')
    demo('build/fibonacci.bin',10,'fetch','MemCheck balance')
    demo('build/fibonacci.bin',65536,'cap','altered upper tree node')
    for fault in ["stamp","address"]:
        demo(raw('write',[0x00003023,0x73]),2,fault,'RAM consistency')
    demo(raw('mul',[0x03700513,0x00b00593,0x02b50533]),3,'mop','M opcode')
    for fault in ["activity","clock","pc","factor","round","eval","join","opcode","immediate"]:
        print("fault",fault,flush=True)
        reason={"factor":"MemCheck balance","round":"LogUp sumcheck","eval":"LogUp evaluation row",
                "join":"column chaining","pc":"MemCheck balance","address":"sumcheck","clock":"MemCheck balance"}.get(fault,"sumcheck")
        demo("build/fibonacci.bin",128,fault,reason)
def transport(args,p):
    a=args.copy()
    path=Path("tmp/altered")
    a[2]=str(path)
    blob=bytearray(Path(args[2]).read_bytes())
    magic,rom=struct.unpack_from("<QQ",blob)
    assert magic==0x52473634494d000a and blob[16:16+rom]==Path(args[0]).read_bytes()
    assert len(blob)==p["bytes"]<4*1024*1024
    runs, extra = struct.unpack_from("<II", blob, 16+rom)
    assert runs == p["runs"]
    for j in range(runs):
        first, length, cap = struct.unpack_from("<III", blob, 24+rom+12*j)
        assert 0 < length <= 64 and cap >= 256 and cap % 256 == 0
    def rejected(data,statement=False):
        path.write_bytes(data)
        pair=[path,args[2]] if statement else [args[1],path]
        child(["verify",args[0],*pair],"REJECT")
    for i in (0,16,16+rom,16+rom+2048,16+rom+4096,len(blob)//2,-4096,-1):
        blob[i]^=1
        rejected(blob)
        blob[i]^=1
    rejected(blob+b"X")
    rejected(blob[:-1])
    for offset in (0,32,56+8*10,-1):
        pub=bytearray(Path(args[1]).read_bytes())
        if offset==32:struct.pack_into("<Q",pub,offset,p["retired"]-1)
        else:pub[offset]^=1
        rejected(pub,True)
    path.unlink()

def compact_replay(image, cycles, reference, expected_rows=0):
    mode = os.environ.pop("RV_REPLAY")
    profile = os.environ.get("RV_PROFILE")
    try:
        os.environ["RV_PROFILE"] = "1"
        files, proof = demo(image, cycles, save="tmp/cuts", engine="metal")
        marks = dict(proof["marks"])
        assert marks["execute.rows"] == expected_rows and marks["execute.cuts"] > 0
        if not expected_rows:
            assert marks["execute.snapshots"] == 0
        assert Path(files[1]).read_bytes() == Path(reference).read_bytes()
        Path(files[2]).unlink()
    finally:
        os.environ["RV_REPLAY"] = mode
        if profile is None:
            os.environ.pop("RV_PROFILE")
        else:
            os.environ["RV_PROFILE"] = profile

def main():
    import filecmp
    assert b"Metal.framework" not in subprocess.check_output(["otool","-L","build/check"])
    assert pow(5,((1<<61)-2)//3,(1<<61)-1)!=1
    subprocess.run(["build/controls"],check=True)
    conformance()
    isa()
    long_affine_chain()
    immediates()
    args,p=sha()
    faults()
    transport(args,p)
    Path(args[2]).unlink()
    Path("tmp/test.receipt").unlink()
    for guest in ["fibonacci","sha256_guest","ram_pointer_chase","chain50","chain88"]:
        for ext in ["bin","elf"]:
            image=f"build/{guest}.{ext}"
            # The first 8192 iterations of the RAM guest initialize its linked list.
            cycles=98304 if guest=="ram_pointer_chase" else 16384
            left,cpu=demo(image,cycles,save="tmp/cpu")
            if guest=="ram_pointer_chase":
                assert cpu["load"] and cpu["store"]
                print("RAM reads",cpu["load"],"writes",cpu["store"],flush=True)
            right,metal=demo(image,cycles,save="tmp/metal",engine="metal")
            assert filecmp.cmp(left[1],right[1],shallow=False)
            assert cpu["transcript"]!=metal["transcript"]  # fresh MLWE randomness
            assert cpu["bytes"]==os.path.getsize(left[2]) and metal["bytes"]==os.path.getsize(right[2])
            print("MATCH",image,cpu["bytes"],cpu["transcript"],flush=True)
            if ext=="bin":
                compact_replay(image, cycles, left[1])
                flat=cpu
            else:
                assert Path(left[1]).stat().st_size==344
                assert int.from_bytes(Path(left[2]).read_bytes()[:8],'little')==0x52473634494d000b
                child(['verify','build/chain88.elf' if guest!='chain88' else 'build/fibonacci.elf',*left[1:]],
                      'statement image')
                assert all(flat[k]==cpu[k] for k in ["pc","halt","a0","io","m","div","load","store","branch","taken"])
            for pair in (left,right):Path(pair[2]).unlink()
    print("All checks passed")
if __name__=="__main__": main()
