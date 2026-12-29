"""Build a deterministic isolated bank and unique signed legacy transactions.
Account layouts follow the trjitt simulation fixtures.
Keys are public test vectors. Never fund them.
"""

from pathlib import Path
import argparse, ctypes as C, ctypes.util, hashlib, json, os, struct, subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--corpus-dir", type=Path, required=True, help="directory of five program ELFs")
parser.add_argument("--output", type=Path, default=Path("build/full.slot"))
args = parser.parse_args()
if not __debug__:
    parser.error("run without -O to enable checks")
here = Path(__file__).resolve().parent
manifest = {}
for name, entry in json.loads((here / "programs.json").read_text()).items():
    path = args.corpus_dir / name
    if not path.is_file():
        parser.error(f"missing ELF {path}")
    elf = path.read_bytes()
    if hashlib.sha256(elf).hexdigest() != entry["sha256"]:
        parser.error(f"unexpected ELF digest for {path}")
    manifest[path.stem] = (bytes.fromhex(entry["id"]), elf)

library = os.environ.get("SODIUM_LIB") or ctypes.util.find_library("sodium")
if not library:
    prefix = subprocess.check_output(["brew", "--prefix", "libsodium"], text=True).strip()
    library = str(Path(prefix) / "lib/libsodium.dylib")
sodium = C.CDLL(library)
assert sodium.sodium_init() >= 0


def sha(b):
    return hashlib.sha256(b).digest()


def key(s):
    return sha(("whole-slot/test/" + s).encode())


def b58(s):
    v = 0
    for ch in s:
        v = v * 58 + "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz".index(ch)
    return v.to_bytes(32, "big")


def u32(n):
    return struct.pack("<I", n)


def u64(n):
    return struct.pack("<Q", n)


def blob(b):
    return u32(len(b)) + b


def short(b):
    assert len(b) < 16384
    return (bytes([len(b)]) if len(b) < 128 else bytes([128 + (len(b) & 127), len(b) >> 7])) + b


def disc(s):
    return sha(s.encode())[:8]


def account(name, n):
    return bytearray(disc("account:" + name) + bytes(n - 8))


def put(arr, pos, b):
    arr[pos : pos + len(b)] = b


def pda(prog, *seeds):
    # Ed25519 decompression test for the Solana address derivation rule.
    prime = 2**255 - 19
    d = -121665 * pow(121666, -1, prime) % prime
    for bump in reversed(range(1, 256)):
        k = sha(b"".join(seeds) + bytes([bump]) + prog + b"ProgramDerivedAddress")
        y = (int.from_bytes(k, "little") % (2**255)) % prime
        if pow((y * y - 1) * (1 + d * y * y), (prime - 1) // 2, prime) == prime - 1:
            return k, bump
    raise ValueError("PDA")


accounts = {}


def add(k, owner, data=b"", lam=0, ex=False):
    assert k not in accounts
    accounts[k] = owner + u64(lam or (len(data) + 128) * 6960) + bytes([ex]) + blob(data)
    return k


loader = b58("BPFLoaderUpgradeab1e11111111111111111111111")
programs = []
for name in ("spl_token", "spl_token_2022", "raydium_cpmm", "orca_whirlpool", "lean_proof_market"):
    pid, elf = manifest[name]
    pd, _ = pda(loader, pid)
    add(pid, loader, u32(2) + pd, ex=True)
    add(pd, loader, u32(3) + u64(10) + bytes(33) + elf)
    programs.append(pid)
spl, t22, ray, orca, market = programs
sk = C.create_string_buffer(64)
pk = C.create_string_buffer(32)
assert sodium.crypto_sign_seed_keypair(pk, sk, key("payer")) == 0
payer = add(pk.raw, bytes(32), lam=5_000_000_000)
leader = add(key("leader"), bytes(32), lam=100_000_000)
bh = key("recent-blockhash")
ma, mb = sorted([key("a"), key("b")])
mc = key("c")


def token(pk, prog, mint, owner, amount):
    a = bytearray(165)
    put(a, 0, mint + owner + u64(amount))
    a[108] = 1
    return add(pk, prog, a)


for m, prog in [(ma, spl), (mb, spl), (mc, t22)]:
    mint = bytearray(82)
    put(mint, 36, u64(22_000_000_000_000 if prog == spl else 1_000_000_000_000) + bytes([6, 1]))
    # The market reads the StateWithExtensions account type at byte 165.
    if prog == t22:
        mint += bytes(83) + bytes([1])
    add(m, prog, mint)
ua, ub, uc = [
    token(key("user" + str(i)), p, m, payer, 10**12)
    for i, (m, p) in enumerate(((ma, spl), (mb, spl), (mc, t22)))
]
da = token(key("dest"), spl, ma, payer, 0)
dc = token(key("dest22"), t22, mc, payer, 0)
auth, ab = pda(ray, b"vault_and_lp_mint_auth_seed")
cfg, cb = pda(ray, b"amm_config", b"\0\0")
pool, _ = pda(ray, b"pool", cfg, ma, mb)
ra, rb = [token(pda(ray, b"pool_vault", pool, m)[0], spl, m, auth, 10**12) for m in (ma, mb)]
obs, _ = pda(ray, b"observation", pool)
c = account("AmmConfig", 236)
c[8] = cb
put(c, 12, u64(2500) + u64(120000) + u64(40000))
add(cfg, ray, c)
p = account("PoolState", 637)
put(
    p,
    8,
    cfg
    + key("creator")
    + ra
    + rb
    + key("lp")
    + ma
    + mb
    + spl
    + spl
    + obs
    + bytes([ab, 0, 9, 6, 6])
    + u64(10**12),
)
add(pool, ray, p)
o = account("ObservationState", 4075)
o[8] = 1
put(o, 11, pool)
add(obs, ray, o)
wc = key("whirlpool-config")
spacing = struct.pack("<H", 64)
wh, wb = pda(orca, b"whirlpool", wc, ma, mb, spacing)
va, vb = [token(key("vault" + str(n)), spl, m, wh, 20 * 10**12) for n, m in enumerate((ma, mb))]
w = account("Whirlpool", 653)
put(
    w,
    8,
    wc
    + bytes([wb])
    + spacing * 2
    + struct.pack("<HH", 400, 1300)
    + u64(10**12)
    + bytes(8)
    + u64(0)
    + u64(1),
)
put(w, 101, ma + va)
put(w, 181, mb + vb)
put(w, 261, u64(1800000000))
add(wh, orca, w)
arrays = []
for i in range(4):
    start = -88 * 64 * i
    a = account("TickArray", 9988)
    put(a, 8, struct.pack("<i", start))
    put(a, 9956, wh)
    for k in range(0, 88, 4):
        pos = 12 + 113 * k
        a[pos] = 1
        put(a, pos + 17, u64(2 * 10**12))
    arrays.append(add(pda(orca, b"tick_array", wh, str(start).encode())[0], orca, a))
oracle = pda(orca, b"oracle", wh)[0]
system = add(bytes(32), b58("NativeLoader1111111111111111111111111111111"), b"system_program", ex=True)
secrets = {payer: sk}


def market_init(i):
    seed = key("market" + str(i))
    secret = C.create_string_buffer(64)
    public = C.create_string_buffer(32)
    assert sodium.crypto_sign_seed_keypair(public, secret, seed) == 0
    mk = add(public.raw, market, bytes(296))
    secrets[mk] = secret
    signer, bump = pda(market, b"cbs1", mk)
    add(signer, system, lam=1000000)
    return (
        market,
        [(payer, 1), (mk, 1), (ua, 0), (uc, 1), (mc, 0), (signer, 1), (system, 0)],
        bytes([0]) + u64(172800) + u64(1000) + u64(10000) + u64(20000) + u64(100 + i) + bytes([bump]),
    )


def bounty(ix, i):
    mk, signer = ix[1][1][0], ix[1][5][0]
    payload = b"".join(key(f"bounty-{i}-{k}") for k in range(4))
    seed = bytes(b & 127 for b in sha(bytes([0]) + payload))
    acct = add(sha(signer + seed + market), market, bytes(464))
    return (
        market,
        [(payer, 1), (acct, 1), (mk, 0), (system, 0), (signer, 0)],
        bytes([2, 0, 0]) + u64(0) + payload,
    )


def sign(ixs):
    flags = {payer: True}
    for prog, metas, data in ixs:
        for k, wr in metas:
            flags[k] = flags.get(k, False) or wr
        flags[prog] = False
    ks = sorted(flags, key=lambda k: (k not in secrets, not flags[k]))
    signers = [k for k in ks if k in secrets]
    assert len(ks) < 128
    msg = (
        bytes([len(signers), 0, sum(not v for v in flags.values()), len(ks)])
        + b"".join(ks)
        + bh
        + bytes([len(ixs)])
    )
    for prog, metas, data in ixs:
        msg += bytes([ks.index(prog)]) + short(bytes(ks.index(k) for k, _ in metas)) + short(data)
    sig = C.create_string_buffer(64)
    tx = bytes([len(signers)])
    for pub in signers:
        assert sodium.crypto_sign_detached(sig, None, msg, C.c_ulonglong(len(msg)), secrets[pub]) == 0
        tx += sig.raw
    tx += msg
    assert len(tx) <= 1232
    return tx


def transfer(p, n):
    a, b = (ua, da) if p == spl else (uc, dc)
    return p, [(a, 1), (b, 1), (payer, 0)], bytes([3]) + u64(n)


def ray_swap(n):
    return (
        ray,
        [
            (payer, 1),
            (auth, 0),
            (cfg, 0),
            (pool, 1),
            (ua, 1),
            (ub, 1),
            (ra, 1),
            (rb, 1),
            (spl, 0),
            (spl, 0),
            (ma, 0),
            (mb, 0),
            (obs, 1),
        ],
        disc("global:swap_base_input") + u64(n) + u64(0),
    )


def orca_swap(n, first):
    return (
        orca,
        [(spl, 0), (payer, 1)] + [(k, 1) for k in [wh, ua, va, ub, vb, *arrays[first : first + 3], oracle]],
        disc("global:swap") + u64(n) + bytes(24) + bytes([1, 1]),
    )


def generate(n):
    txs = []
    for i in range(n):
        pos = i % 16
        if pos in (0, 8):
            ixs = [ray_swap(100000 + i)]
        elif pos == 1:
            ixs = [orca_swap(200000 + i, int(i > 1))]
        elif pos == 2:
            ixs = [transfer(spl, i + 1), transfer(spl, 2**63 + i)]
        elif i % 64 == 3:
            init = market_init(i)
            ixs = [init]
        elif i % 64 == 5:
            ixs = [bounty(init, i)]
        elif pos == 4 and i % 64 == 4:
            ixs = [ray_swap(300000 + i), transfer(spl, 2**63 + i)]
        else:
            ixs = [transfer(t22 if i % 2 else spl, 500 + i)]
        txs.append(sign(ixs))
        if i % 64 == 3:
            del secrets[init[1][1][0]]
    assert len(set(txs)) == n
    return (
        b"SBPFGEN2"
        + u32(len(programs))
        + b"".join(programs)
        + bh
        + leader
        + u32(len(accounts))
        + b"".join(k + d for k, d in sorted(accounts.items()))
        + u32(n)
        + b"".join(map(blob, txs))
    )


if __name__ == "__main__":
    slot = generate(512)
    if sha(slot).hex() != "891599507afccc5f73b509827ce5c018ef1eccdd72acfaf9a52c5bc41e4362e4":
        raise ValueError("generated slot differs from pinned fixture")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(slot)
    print(f"PASS  five ELFs and 512 signed transactions in {args.output}")
