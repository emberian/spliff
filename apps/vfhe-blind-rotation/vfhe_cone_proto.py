"""Exact-integer functional model of a verifiable TFHE blind rotation. Python 3.12+, numpy.

* The CMUX trace is public: the statement contains every intermediate GLWE state.
* Every commitment is a module commitment A [w || r] over R_q = Z_q[X]/(X^256 + 1)
  with q = q1 q2 (the CRT primes of the repository's rank-7 B4 key), rank 7, and
  fresh leftover-hash blinding r drawn from os.urandom.
* The folded witness Z = W alpha and the folded blinds are sent in the clear. This is
  not zero knowledge: Z reveals TAU integer combinations of the witness columns, and for
  the lookup table it reveals sum(alpha) * T (test_lut_hiding_and_leak shows this).
* The CMUX verifier derives the gadget digits of every step from the public trace and
  evaluates each step's GGSW map on them. That costs about as much as replay; see
  verify().
Deterministic fixtures. No production binding, hiding, CCA or simulation claim.
All vectors are tuples. A sequence of witness vectors stores columns, not rows.
"""
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, replace
from functools import cache
from math import isqrt, sumprod as dot
from time import perf_counter

import numpy as np

K, TAU, PROJ = 64, 17, 256
RANK = 7 if K <= 256 else 8        # profile rule: 7 up to K=256, 8 at K=1024
P = (1 << 61) - 1                  # Bin1 projection modulus
N, BITS, LOG_B, LEVELS = 16, 20, 4, 4
Q, B = 1 << BITS, 1 << LOG_B
D = Q // B**LEVELS
S = 2*N                            # two GLWE components, also rotation modulus
SW = Q // S
H = (S*LEVELS*(B//2)).bit_length() + 1  # signed external quotient
M = S*(BITS + 1 + BITS + H) + BITS + 1
LUT_M = 54
T = tuple
G_MAX = 1 << 31                    # honest Gram entries stay below 2^15
# Python integers do not wrap, a verifier on 64-bit words would. From an accepted
# encoding (|G| <= G_MAX, V3 on Z) these are the largest sums it can form.
_z = isqrt((128*K)**2*M) + 1       # one coordinate of Z after V3
_h = (_z << H) + (128*K << (H-1))  # decoded quotient with its bias removed
assert max((128*K)**2*G_MAX,                     # a^t G b in V7
           128*K * 128*S*Q * (B//2)*S*LEVELS,    # folded U^t M d
           128*S*((_z << BITS) + Q*_h + 128*K*Q) # U^t (y + Q h - x)
           ) < 1 << 63, 'verifier sums exceed 64 bits'

class Reject(ValueError):
    pass

def check(ok, label):
    if not ok:
        raise Reject(label)

def digest(tag, *xs):
    return hashlib.sha256(json.dumps([tag, *xs], separators=(',', ':')).encode()).hexdigest()

def stream(tag, seed, n):
    return hashlib.shake_256((tag + '/' + seed).encode()).digest(n)

# ---------------------------------------------------------------------------
# Module commitment over Z_q[X]/(X^256 + 1), q = q1 q2, rank RANK.
# ---------------------------------------------------------------------------
QS = (2147483137, 2147478017)      # both are 1 mod 512, so X^256 + 1 splits completely
DEG = 256
QQ = QS[0] * QS[1]
BLIND_BOUND = 1 << 15              # blinding coordinates are uniform in [-2^15, 2^15)
# Leftover hash lemma: the blinding min-entropy must exceed log2 |R_q^RANK| + 256.
TARGET_BITS = RANK * DEG * sum(math.log2(q) for q in QS)
BLIND = math.ceil((TARGET_BITS + 256) / 16 / DEG)   # blinding ring elements
NB = BLIND * DEG

def _psi(q):
    for g in range(2, 1000):
        psi = pow(g, (q - 1) // (2*DEG), q)
        if pow(psi, DEG, q) == q - 1:
            return psi
    raise ValueError('no primitive 512th root')

_BREV = [int(f'{i:08b}'[::-1], 2) for i in range(DEG)]
ZETAS = [np.array([pow(_psi(q), _BREV[i], q) for i in range(DEG)], dtype=np.int64) for q in QS]

def ntt(a, p):
    """Negacyclic NTT along axis 0 (length 256); entries in [0, q). Products stay below 2^62."""
    q, z = QS[p], ZETAS[p]
    a = a.copy()
    k, ln = 0, DEG // 2
    while ln:
        for st in range(0, DEG, 2*ln):
            k += 1
            t = (z[k] * a[st+ln:st+2*ln]) % q
            a[st+ln:st+2*ln] = (a[st:st+ln] - t) % q
            a[st:st+ln] = (a[st:st+ln] + t) % q
        ln //= 2
    return a

@cache
def key(m):
    """Uniform A in the NTT domain for m ring elements: shape (2, RANK, m, 256)."""
    out = []
    for p, q in enumerate(QS):
        need = RANK * m * DEG
        raw = np.frombuffer(stream('A/v2', f'{m}/{p}', 4*(need + need//64 + 64)), dtype='<u4')
        raw = raw.astype(np.int64) & 0x7fffffff
        raw = raw[raw < q][:need]
        assert raw.size == need
        out.append(raw.reshape(RANK, m, DEG))
    return np.stack(out)

def blinds(cols):
    """Fresh CSPRNG blinding, int64 array (cols, NB), uniform in [-2^15, 2^15)."""
    return np.frombuffer(os.urandom(2*cols*NB), dtype='<i2').astype(np.int64).reshape(cols, NB)

def commit_cols(data, r):
    """A [w || r] for each column, in the NTT domain: int64 array (cols, 2, RANK, 256)."""
    X = np.array(data, dtype=np.int64)
    cols, n = X.shape
    md = -(-n // DEG)
    X = np.concatenate([X, np.zeros((cols, md*DEG - n), np.int64), np.asarray(r, np.int64)], axis=1)
    m = md + BLIND
    A = key(m)
    out = np.empty((cols, 2, RANK, DEG), np.int64)
    for p, q in enumerate(QS):
        xh = ntt((X % q).reshape(cols*m, DEG).T, p).T.reshape(cols, m, DEG)
        acc = np.zeros((cols, RANK, DEG), np.int64)
        for j in range(m):
            acc = (acc + A[p][:, j][None] * xh[:, j][:, None]) % q
        out[:, p] = acc
    return out

def fold_commit(C, alpha):
    """sum_k alpha[t][k] C_k mod q for each t."""
    a = np.array(alpha, dtype=np.int64)
    out = (a @ C.reshape(C.shape[0], -1)).reshape(len(a), 2, RANK, DEG)
    for p, q in enumerate(QS):
        out[:, p] %= q
    return out

def fold_blinds(R, alpha):
    return np.array(alpha, dtype=np.int64) @ R

def cdig(C):
    return hashlib.sha256(np.ascontiguousarray(C).tobytes()).hexdigest()

def commitment_ok(C, cols):
    return (isinstance(C, np.ndarray) and C.dtype == np.int64 and C.shape == (cols, 2, RANK, DEG)
            and all(((C[:, p] >= 0) & (C[:, p] < q)).all() for p, q in enumerate(QS)))

def blinds_ok(rz, coeffs, l2_exact=False):
    """Bounds on folded blinds rz[t] = sum_k coeffs[t][k] r_k. Infinity: ||coeffs_t||_1 2^15.
    Euclidean: 2 ||coeffs_t||^2 E[r^2] NB for independent columns (honest failure
    probability is negligible at 7,168 coordinates); with l2_exact, the worst case
    ||coeffs_t||_1^2 2^30 NB for one repeated blind."""
    a = np.array(coeffs, dtype=np.int64)
    if not (isinstance(rz, np.ndarray) and rz.dtype == np.int64 and rz.shape == (len(a), NB)):
        return False
    for row, c in zip(rz, a):
        l1, l2 = int(np.abs(c).sum()), int((c*c).sum())
        sq = int((row.astype(object)**2).sum())
        if int(np.abs(row).max()) > l1 * BLIND_BOUND:
            return False
        if (sq > l1*l1 * (1 << 30) * NB) if l2_exact else (3*sq > 2 * l2 * (1 << 30) * NB):
            return False
    return True

# --- first-order Core-SVP heuristic for the binding report -------------------
def chen_delta(b):
    return (((math.pi * b) ** (1.0 / b)) * b / (2.0 * math.pi * math.e)) ** (1.0 / (2.0 * (b - 1)))

def msis_bits(n_sis, q, beta):
    delta = math.exp(math.log(beta) ** 2 / (4.0 * n_sis * math.log(q)))
    lo, hi = 50, 100000
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if chen_delta(mid) <= delta else (mid + 1, hi)
    return lo, 0.265 * lo

def commitment_report(n=M):
    """Hiding: leftover hash distance. Binding of one folded opening (z, rz): two openings
    accepted under V3 differ by a vector of Euclidean norm at most beta."""
    lhl = (16 * NB - TARGET_BITS) / 2 + 1
    bz2 = (128*K)**2 * n
    br2 = 2 * K * 128**2 * (1 << 30) * NB / 3
    beta = 2 * math.sqrt(bz2 + br2)
    inf = 2 * max(128*K*isqrt(n) + 1, K*128*BLIND_BOUND)
    assert inf < QQ // 2 and beta < QQ
    bkz, bits = msis_bits(RANK * DEG, QQ, beta)
    assert bits >= 128
    return (f'commitment: rank {RANK} over Z_q[X]/(X^256+1), q = {QS[0]} * {QS[1]}, '
            f'{BLIND} blinding ring elements of int16\n'
            f'  hiding: leftover-hash distance <= 2^-{lhl:.0f} (assumes a universal family; '
            f'needs the ring regularity lemma for this split ring)\n'
            f'  folded-opening binding: beta = 2^{math.log2(beta):.1f}, infinity 2^{math.log2(inf):.1f} '
            f'< q/2, MSIS n = {RANK*DEG}: BKZ-{bkz}, about {bits:.0f} quantum bits (first-order)')

def ntt_self_test():
    rng = random.Random(1)
    for p, q in enumerate(QS):
        a = [rng.randrange(-2**15, 2**15) for _ in range(DEG)]
        b = [rng.randrange(q) for _ in range(DEG)]
        c = [0] * DEG
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if i + j < DEG:
                    c[i+j] += x*y
                else:
                    c[i+j-DEG] -= x*y
        na, nb_, nc = (ntt(np.array(v, dtype=np.int64)[:, None] % q, p)[:, 0] for v in (a, b, [x % q for x in c]))
        assert np.array_equal((na * nb_) % q, nc)

# ---------------------------------------------------------------------------

def projection(seed, n):
    raw = stream('Bin1', seed, PROJ*n)
    lut = (0, 1, -1, 0)*64
    return T(T(map(lut.__getitem__, raw[i:i+n])) for i in range(0,len(raw),n))

def int8(tag, seed, n):
    buf = stream(tag, seed, TAU*n)
    return T(T(x-128 for x in buf[i:i+n]) for i in range(0,len(buf),n))

def ctr(x):
    return (x + P//2) % P - P//2

def fold(cols, alphas):
    rows = T(zip(*cols, strict=True))
    return T(T(dot(r,a) for r in rows) for a in alphas)

def bits(x, n):
    check(0 <= x < 1 << n, 'encode')
    return T((x >> i) & 1 for i in range(n))

def val(v):
    return sum(x << i for i,x in enumerate(v))

def interval(lo,hi,x):
    """Bit witness for [lo,hi]. Last weight closes an arbitrary interval."""
    check(lo<=x<=hi, 'interval')
    n = (hi-lo).bit_length()
    if n==0:
        return (),()
    top = hi-lo-(1<<(n-1))+1
    take = int(x-lo >= top)
    return (bits(x-lo-top*take,n-1)+(take,),
            T(1<<i for i in range(n-1))+(top,))

def lut_forms(w):
    # T, e, p, four little-endian input bits, output, unit
    t,e,p,x,y,u = w[:16], w[16:32], w[32:48], w[48:52], w[52], w[53]
    virtual = T(a+b-2*c for a,b,c in zip(t,e,p))
    eq = (sum(e)-u, dot(e,range(16))-val(x), sum(p)-y)
    # Q = L^t L + R^t R. ell sums only L. Expanding the virtual
    # squares includes 2<T,e>. No potentially signed residual is summed.
    return w + virtual + eq, sum(w) + sum(virtual)

def forms(w):
    return lut_forms(w) if len(w) == LUT_M else (w, sum(w))

@dataclass(frozen=True)
class Proof:
    C: object       # (K, 2, RANK, 256) blinded column commitments
    Y: tuple
    G: tuple
    Z: tuple
    RZ: object      # (TAU, NB) folded blinds

def challenges(statement, C, Y, G):
    seed = digest('proj-v1', statement, cdig(C))
    fs = digest('fold-v1', seed, Y, G)
    return seed, fs, int8('alpha', fs, K)

def prove(W, statement, fake_diagonal=None, R=None):
    R = blinds(len(W)) if R is None else R
    C = commit_cols(W, R)
    seed = digest('proj-v1', statement, cdig(C))
    J = projection(seed, len(W[0]))
    Y = T(T(ctr(dot(r,w)) for r in J) for w in W)
    V,lin = zip(*map(forms,W))
    G = T(T(dot(x,y) if i != j or i != fake_diagonal else lin[i]
            for j,y in enumerate(V)) for i,x in enumerate(V))
    alpha = challenges(statement, C, Y, G)[2]
    return Proof(C,Y,G,fold(W,alpha),fold_blinds(R,alpha))

def shape(X, rows, cols, bound):
    return (type(X) is tuple and len(X)==rows and
            all(type(v) is tuple and len(v)==cols and
                all(type(x) is int and abs(x)<=bound for x in v) for v in X))

def verify_fold(pi, statement, n):
    C,Y,G,Z = pi.C,pi.Y,pi.G,pi.Z
    check(commitment_ok(C,K) and shape(Y,K,PROJ,P//2) and shape(G,K,K,G_MAX)
          and shape(Z,TAU,n,2**63-1), 'encoding')
    check(all(dot(y,y)<=PROJ*n for y in Y), 'V1')
    check(G==T(zip(*G)), 'V2')
    seed, fs, alpha = challenges(statement, C, Y, G)
    check(all(dot(z,z)<=(128*K)**2*n for z in Z) and blinds_ok(pi.RZ, alpha), 'V3')
    check(np.array_equal(commit_cols(Z, pi.RZ), fold_commit(C, alpha)), 'V4')
    J = projection(seed,n)
    for z,y in zip(Z,fold(Y,alpha)):
        check(all((dot(r,z)-v)%P==0 for r,v in zip(J,y)), 'V5')
    diag = T(G[i][i] for i in range(K))
    V,lin = zip(*map(forms,Z))
    check(lin==T(dot(diag,a) for a in alpha), 'V6')
    GA = fold(G,alpha)
    check(all(dot(v,w)==dot(a,b) for v,a in zip(V,alpha)
              for w,b in zip(V,GA)), 'V7')
    return alpha,fs

# GLWE (a,b) has phase b-a*s. Polynomials in ascending degree order.
def rot(p, k):
    return T(p[(j-k)%N] * (-1 if ((j-k)//N)%2 else 1) for j in range(N))

def rotate(x,k):
    return rot(x[:N],k) + rot(x[N:],k)

def mul(p,r):
    z = [0]*N
    for i,a in enumerate(p):
        for j,b in enumerate(r):
            if i+j<N:
                z[i+j] += a*b
            else:
                z[i+j-N] -= a*b
    return T(z)

def glwe(rng, sk, msg):
    a = T(rng.randrange(Q) for _ in sk)
    b = T((z+m+rng.randrange(-1,2))%Q for z,m in zip(mul(a,sk),msg))
    return a+b

def ggsw(rng, sk, bit):
    cols = []
    for j in range(2*LEVELS):
        v = list(glwe(rng,sk,(0,)*N))
        i = N*(j//LEVELS)
        v[i] = (v[i] + bit*D*B**(j%LEVELS))%Q
        cols.append(T(v))
    return T(cols)

def external(key,d):
    out = [0]*S
    for j,col in enumerate(key):
        for offset in (0,N):
            z = mul(col[offset:offset+N], d[j*N:(j+1)*N])
            for i,v in enumerate(z):
                out[offset+i] += v
    return T(out)

def linear_key(key):
    # Columns of the integer negacyclic matrix, independently of mul().
    return T(rotate(col,i) for col in key for i in range(N))

def diff(x,k):
    return T((a-b)%Q for a,b in zip(rotate(x,k),x))

def round_div(c, delta):
    y = (c + delta//2)//delta
    return y,c-delta*y

def gadget(c):
    z,r = round_div(c,D)
    digits = []
    for _ in range(LEVELS):
        z,t = divmod(z+B//2,B)
        digits.append(t-B//2)
    return T(digits),r,z

def digit_order(i,j):
    return (i//N*LEVELS+j)*N + i%N

def split(cs):
    d = [0]*(S*LEVELS)
    rem,wrap = [],[]
    for i,c in enumerate(cs):
        ds,r,z = gadget(c)
        for j,t in enumerate(ds):
            d[digit_order(i,j)] = t
        rem.append(r)
        wrap.append(z)
    return T(d),T(rem),T(wrap)

def pack(d,r,w,y,h,a,t):
    data = []
    for xs,n,bias in ((d,LOG_B,B//2),(r,D.bit_length()-1,D//2),(w,1,0),
                      (y,BITS,0),(h,H,1<<(H-1)),((a,),S.bit_length(),0),
                      ((t,),SW.bit_length()-1,SW//2)):
        for v in xs:
            data.extend(bits(v+bias,n))
    check(len(data)==M,'width')
    return T(data)

def decode(z,unit):
    # Offset-binary biases are affine. Folding multiplies each bias by sum(alpha).
    pos = 0
    def take(count,n,bias=0):
        nonlocal pos
        pos += count*n
        return T(val(z[i:i+n])-bias*unit for i in range(pos-count*n,pos,n))
    return (take(S*LEVELS,LOG_B,B//2),take(S,D.bit_length()-1,D//2),
            take(S,1),take(S,BITS),take(S,H,1<<(H-1)),
            take(1,S.bit_length())[0],take(1,SW.bit_length()-1,SW//2)[0])

@dataclass(frozen=True)
class Job:
    initial: tuple
    mask: tuple
    keys: tuple
    nonce: str

def fixture(seed=42):
    rng = random.Random(seed)
    sk = T(rng.randrange(2) for _ in range(N))
    controls = T(rng.randrange(2) for _ in range(K))
    mask = (SW//2, Q-1, 0) + T(rng.randrange(Q) for _ in range(K-3))
    msg = T((Q//8)*(1 if rng.randrange(2) else -1) for _ in sk)
    start = glwe(rng,sk,msg)
    keys = T(ggsw(rng,sk,b) for b in controls)
    ideal = rot(msg,sum(b*round_div(c,SW)[0] for b,c in zip(controls,mask)))
    return Job(start,mask,keys,'demo-job-'+str(seed)), sk, ideal

def execute(job, corrupt=None):
    x,W,states = job.initial,[],[]
    for i,(c,key) in enumerate(zip(job.mask,job.keys)):
        a,t = round_div(c,SW)
        d,r,w = split(diff(x,a))
        raw = [v+z for v,z in zip(x,external(key,d))]
        if i==corrupt:
            raw[N] += 1  # recompute the entire suffix after a unit body fault
        h,y = zip(*(divmod(v,Q) for v in raw))
        W.append(pack(d,r,w,y,h,a,t))
        states.append(y)
        x = y
    return T(states),T(W)

def statement(job, states, output):
    return digest('cmux-v1',N,BITS,LOG_B,LEVELS,K,TAU,D,P,job.nonce,job.initial,
                  job.mask,job.keys,states,output)

def verify(job,states,output,pi):
    """Folded checks on a public CMUX trace.

    Each step multiplies by its own GGSW matrix M_i, so sum_i alpha_i U^t M_i d_i is not a
    function of the folded witness Z. This verifier therefore derives the unique centered
    gadget digits d_i of every step from the public trace, pins them to Z, and evaluates
    the per-step maps (a Freivalds check with a random left projection U). That is
    statement-side work comparable to replaying the CMUX products. Without it, a prover
    could fold false GGSW products. A replay-free verifier needs private intermediate states
    and a sumcheck reducing the column-specific forms to an authenticated evaluation of the
    committed witness. Neither is implemented here.
    """
    check(shape(states,K,S,Q-1) and all(min(y)>=0 for y in states)
          and output==states[-1], 'boundary')
    alpha,fs = verify_fold(pi,statement(job,states,output),M)
    xs = (job.initial,) + states[:-1]
    shifts = T((c+SW//2)//SW for c in job.mask)
    cs = T(diff(x,a) for x,a in zip(xs,shifts))
    bias = (B//2)*sum(B**j for j in range(LEVELS))
    ds = T(T(((((c+ D//2)//D+bias) >> (j*LOG_B)) % B)-B//2
             for off in (0,N) for j in range(LEVELS) for c in row[off:off+N])
           for row in cs)
    rhs = []
    for z,u,c,d,x,y in zip(pi.Z,alpha,fold(cs,alpha),fold(ds,alpha),
                           fold(xs,alpha),fold(states,alpha)):
        dz,r,w,yz,h,a,t = decode(z,sum(u))
        check(a==dot(shifts,u) and SW*a+t==dot(job.mask,u), 'switch')
        check(yz==y, 'link')
        check(dz==d, 'digits')
        for i in range(S):
            rec = sum(B**j*dz[digit_order(i,j)] for j in range(LEVELS))
            check(c[i]==D*rec+r[i]+Q*w[i], 'round')
        rhs.append(T(o+Q*q-v for o,q,v in zip(yz,h,x)))
    # Full U^t E Alpha over Z. Compute (U^t M_i)d_i before mixing columns.
    left = int8('left',fs,S)
    # Fail closed even on the exceptional all-zero row. A single nonzero
    # residual entry then produces a nonzero outer product in every accepted
    # challenge configuration. General residuals still need a probability bound.
    check(all(map(any,zip(*left))) and all(map(any,zip(*alpha))), 'empty probe')
    projected = []
    for key,d in zip(job.keys,ds):
        cols = linear_key(key)
        projected.append(T(dot(T(dot(u,col) for col in cols),d) for u in left))
    check(fold(projected,alpha)==T(T(dot(u,b) for u in left) for b in rhs), 'Freivalds')
    return True

def exact_replay(job,states,output,W):
    """Inspector with all openings. Independently multiply each dense matrix."""
    check(shape(W,K,M,1) and all(min(w)>=0 for w in W), 'bits')
    check(shape(states,K,S,Q-1) and states[-1]==output, 'boundary')
    x = job.initial
    for col,c,key,y in zip(W,job.mask,job.keys,states):
        d,r,w,out,h,a,t = decode(col,1)
        check(out==y and SW*a+t==c, 'switch/link')
        for i,v in enumerate(diff(x,a)):
            s = sum(B**j*d[digit_order(i,j)] for j in range(LEVELS))
            check(v==D*s+r[i]+Q*w[i], 'round')
        check(all(dot(row,d)+v==o+Q*q for row,v,o,q in
                  zip(zip(*linear_key(key)),x,y,h)), 'product')
        x = y
    return True

def lut_column(table,i):
    e = bits(1 << i,16)
    return table + e + T(a*b for a,b in zip(table,e)) + bits(i,4) + (table[i],1)

@dataclass(frozen=True)
class LutProof:
    fold: Proof
    rt: object      # sum(alpha_t) r_T, one row per folded column
    rx: object      # folded input blinds
    ry: object      # folded output blinds

def lut_statement(table,cols,r):
    """Blinded commitments to the table, every input and every output."""
    rT,rX,rY = r
    return (commit_cols([table],rT), commit_cols([w[48:52] for w in cols],rX),
            commit_cols([(w[52],) for w in cols],rY))

def lut_digest(pub):
    return digest('4-LUT-v2', *map(cdig, pub))

def prove_lut(pub,W,r,**kw):
    rT,rX,rY = r
    pi = prove(W,lut_digest(pub),**kw)
    alpha = challenges(lut_digest(pub),pi.C,pi.Y,pi.G)[2]
    sums = [[sum(a)] for a in alpha]
    return LutProof(pi,fold_blinds(rT,sums),fold_blinds(rX,alpha),fold_blinds(rY,alpha))

def verify_lut(public,lp):
    table,ins,outs = public
    check(commitment_ok(table,1) and commitment_ok(ins,K) and commitment_ok(outs,K), 'encoding')
    alpha,_ = verify_fold(lp.fold,lut_digest(public),LUT_M)
    sums = [[sum(a)] for a in alpha]
    check(blinds_ok(lp.rt,sums,l2_exact=True) and blinds_ok(lp.rx,alpha)
          and blinds_ok(lp.ry,alpha), 'V3')
    Z = lp.fold.Z
    check(all(z[53]==s for z,(s,) in zip(Z,sums)),'unit')
    check(np.array_equal(commit_cols([z[:16] for z in Z],lp.rt),fold_commit(table,sums)),'table')
    check(np.array_equal(commit_cols([z[48:52] for z in Z],lp.rx),fold_commit(ins,alpha)),'input')
    check(np.array_equal(commit_cols([(z[52],) for z in Z],lp.ry),fold_commit(outs,alpha)),'output')
    return True

def edit(xs,i,v):
    return xs[:i]+(v,)+xs[i+1:]

def toggle(W,i,j):
    return edit(W,i,edit(W[i],j,1-W[i][j]))

def expect(label,fn,*args):
    try:
        fn(*args)
    except Reject as err:
        check(str(err)==label, f'expected {label}, got {err}')
        return
    raise RuntimeError(f'accepted fault {label}')

def lut_setup(table):
    cols = T(lut_column(table,i%16) for i in range(K))
    r = (blinds(1),blinds(K),blinds(K))
    return cols,r,lut_statement(table,cols,r)

def test_lut(table):
    cols,r,pub = lut_setup(table)
    verify_lut(pub,prove_lut(pub,cols,r))
    # Check 16 selections and all single-coordinate flips including unit.
    for i,w in enumerate(cols[:16]):
        check(dot(w[:16],w[16:32])==w[52]==table[i], 'index')
        for j in range(LUT_M):
            v = edit(w,j,1-w[j])
            f,l = lut_forms(v)
            check((dot(f,f)>l or v[53]!=1 or v[:16]!=table), 'LUT flip')
    for j in (16,32,48,52):
        expect('V6',verify_lut,pub,prove_lut(pub,toggle(cols,0,j),r))
    bad = toggle(cols,0,52)
    expect('V7',verify_lut,pub,prove_lut(pub,bad,r,fake_diagonal=0))
    # Locally valid alternative table at an unselected address.
    expect('table',verify_lut,pub,prove_lut(pub,toggle(cols,0,1),r))
    # Openings with the wrong blinds.
    lp = prove_lut(pub,cols,r)
    ry = lp.ry.copy()
    ry[0,0] += 1
    expect('output',verify_lut,pub,replace(lp,ry=ry))
    print('LUT A: all 16 addresses, 864 local flips and 7 folded negatives passed')

def test_lut_hiding_and_leak(table):
    cols,r,pub = lut_setup(table)
    # The statement commitments are randomized. Under the old deterministic scheme a
    # one-bit output was c_0 * a_0^-1; recommitting a guess now matches nothing.
    zero = np.zeros((1,NB),np.int64)
    for y in (0,1):
        check(not np.array_equal(commit_cols([(y,)],zero)[0],pub[2][0]),'output commitment is deterministic')
    check(not np.array_equal(commit_cols([table],blinds(1)),pub[0]),'table commitment is deterministic')
    # LIMITATION, demonstrated: the raw folded witness reveals sum(alpha_t) * T.
    lp = prove_lut(pub,cols,r)
    verify_lut(pub,lp)
    alpha = challenges(lut_digest(pub),lp.fold.C,lp.fold.Y,lp.fold.G)[2]
    t = next(i for i,a in enumerate(alpha) if sum(a))
    recovered = T(x // sum(alpha[t]) for x in lp.fold.Z[t][:16])
    check(recovered==table,'leak demonstration')
    print('LUT hiding: statement commitments are randomized; the raw folded witness still reveals the table')

def phase(ct,sk):
    return T((v-z+Q//2)%Q-Q//2 for v,z in zip(ct[N:],mul(ct[:N],sk)))

def encrypted_lookup(table):
    rng = random.Random(107)
    sk = T(rng.randrange(2) for _ in range(N))
    acc = glwe(rng,sk,T((2*t-1)*(Q//8) for t in table))
    shifts = T((-SW*(1<<j))%Q for j in range(4))
    for i in range(16):
        keys = T(ggsw(rng,sk,b) for b in bits(i,4))
        job = Job(acc,shifts,keys,'lookup')
        states,_ = execute(job)
        check(int(phase(states[-1],sk)[0]>0)==table[i],'encrypted lookup')
    # Demonstrate the same verifier with one K=64 padded encrypted lookup.
    job = Job(acc, shifts+(0,)*(K-4), keys+T(ggsw(rng,sk,0) for _ in range(K-4)),
              'lookup-15')
    states,W = execute(job)
    pi = prove(W,statement(job,states,states[-1]))
    verify(job,states,states[-1],pi)
    exact_replay(job,states,states[-1],W)
    check(int(phase(states[-1],sk)[0]>0)==table[15],'padded lookup')
    print('LUT B: 16/16 GLWE table selections, one padded proof and replay passed')

def test_extra():
    for size in range(1,130):
        lo,hi = -(size//2),(size-1)//2
        for x in range(lo,hi+1):
            b,w = interval(lo,hi,x)
            check(lo+dot(b,w)==x and lo+sum(w)==hi,'interval coverage')
    # A 54-bit non-power-of-two limb uses exactly 54 boolean coordinates.
    for p in (18014398506876929,18014398492311553):
        for x in (0,p//2,p-1):
            b,w = interval(0,p-1,x)
            check(len(b)==54 and dot(b,w)==x and sum(w)==p-1,'C127 range')
    print('Weighted bit intervals of sizes 1..129 and both C127 limbs passed')
    # A rational CKKS coefficient transition. Keep 17, drop 41, add 19.
    # Check the two exact interval slacks and all next-prime congruences.
    drop, keep, add = 41,17,19
    new = keep*add
    def rescale_ok(c,y,r):
        lo,hi = r+drop//2,drop//2-r
        return (0<=y<new and min(lo,hi)>=0 and lo+hi==drop-1
                and (add*c-r)%drop==0 and
                all((drop*y+r-add*c)%p==0 for p in (keep,add)))
    for c in range(keep*drop):
        raw,r = round_div(add*c,drop)
        y = raw%new
        check(rescale_ok(c,y,r) and not rescale_ok(c,(y+1)%new,r)
              and not rescale_ok(c,(y-1)%new,r+drop), 'rescale')
    print('697/697 rational rescale inputs and 1394 negatives passed')
    # C127 arithmetic fixture. Exact quotient + residue for two limbs and
    # both ciphertext components. No ring embedding or key assumptions.
    rng = random.Random(23)
    for p in (18014398506876929,18014398492311553):
        x = T(T(rng.randrange(p) for _ in range(32)) for _ in range(16))
        w = T(T(rng.randrange(-128,128) for _ in range(32)) for _ in range(8))
        values = T(T(divmod(dot(v,row),p) for v in w) for row in x)
        l,r = int8('l','gemm',16), int8('r','gemm',8)
        def valid(vals):
            z = T(T(p*h+y for h,y in row) for row in vals)
            return all(dot(a,b)==dot(u,v) for a,u in zip(fold(x,l),l)
                       for b,v in zip(fold(w,r),fold(T(zip(*z)),r)))
        check(valid(values), 'GEMM')
        h,y = values[2][1]
        check(not valid(edit(values,2,edit(values[2],1,(h,y+1)))), 'GEMM fault')
    for a in range(16):
        for b in range(16):
            for c in range(16):
                total = a+b+c
                carry = (a%4+b%4+c%4)//4
                check((a//4+b//4+c//4+carry)%4==(total%16)//4,'carry')
    print('C127 two-prime GEMM and faults passed; 4096/4096 divisible carry cases')

def test_verifier(job,states,W,pi,R):
    output = states[-1]
    st = statement(job,states,output)
    def change(name,a,b,x):
        rows = getattr(pi,name)
        return replace(pi,**{name:edit(rows,a,edit(rows[a],b,x))})
    expect('V1',verify_fold,change('Y',0,0,10**6),st,M)
    expect('V2',verify_fold,change('G',1,0,pi.G[1][0]+1),st,M)
    expect('V3',verify_fold,change('Z',0,0,10**8),st,M)
    big = pi.RZ.copy()
    big[0,0] = 1 << 40
    expect('V3',verify_fold,replace(pi,RZ=big),st,M)
    expect('V4',verify_fold,change('Z',0,0,pi.Z[0][0]+1),st,M)
    off = pi.RZ.copy()
    off[0,0] += 1
    expect('V4',verify_fold,replace(pi,RZ=off),st,M)
    # Compile a coherent transcript with one false projection; V4 must still pass.
    altered = change('Y',0,0,pi.Y[0][0]+1)
    alpha = challenges(st,pi.C,altered.Y,pi.G)[2]
    expect('V5',verify_fold,replace(altered,Z=fold(W,alpha),RZ=fold_blinds(R,alpha)),st,M)
    nonbit = edit(W,0,edit(W[0],0,2))
    expect('V6',verify_fold,prove(nonbit,st),st,M)
    expect('V7',verify_fold,prove(nonbit,st,0),st,M)
    expect('V4',verify,replace(job,nonce='unrelated'),states,output,pi)
    expect('boundary',verify,job,states,edit(output,0,output[0]^1),pi)
    print('Independent V1-V7 (including blind range and opening), job replay and output substitution negatives passed')

def main(sweep):
    import platform
    print(platform.python_version(), platform.machine(), 'K',K,'tau',TAU,'M',M,'bits',K*M)
    ntt_self_test()
    print(commitment_report())
    for x in range(Q):
        z,r = round_div(x,D)
        check(-D//2<=r<D//2 and x==D*z+r, 'rounding')
        a,t = round_div(x,SW)
        check(-SW//2<=t<SW//2 and x==SW*a+t, 'switching')
    for x in range(0,Q,D):
        ds,r,w = gadget(x)
        check(w in (0,1) and x==D*sum(v*B**i for i,v in enumerate(ds))+r+Q*w
              and all(-B//2<=v<B//2 for v in ds),'gadget')
    print('All 2^20 rounding inputs and 2^16 gadget classes passed')
    job,sk,ideal = fixture()
    t0 = perf_counter()
    states,W = execute(job)
    out = states[-1]
    t1 = perf_counter()
    R = blinds(K)
    pi = prove(W,statement(job,states,out),R=R)
    t2 = perf_counter()
    verify(job,states,out,pi)
    t3 = perf_counter()
    exact_replay(job,states,out,W)
    t4 = perf_counter()
    error = max(abs(x-y) for x,y in zip(phase(out,sk),ideal))
    check(error<Q//8,'toy noise budget')
    print('64 chained CMUX passed; final phase max error',error)
    times = (t0,t1,t2,t3,t4)
    print('ms execute/prove/verify/replay (Python model, not a benchmark)',
          *(round((b-a)*1000,2) for a,b in zip(times,times[1:])))
    test_verifier(job,states,W,pi,R)
    faults = (('digits',0),('round',S*LEVELS*LOG_B),('round',S*BITS),
              ('link',S*(BITS+1)),('Freivalds',S*(2*BITS+1)),('switch',M-1))
    for i,(expected,j) in enumerate(faults):
        bad = toggle(W,i,j)
        expect(expected,verify,job,states,out,prove(bad,statement(job,states,out)))
        expect({'round':'round','digits':'round','link':'switch/link',
                'Freivalds':'product','switch':'switch/link'}[expected],
               exact_replay,job,states,out,bad)
    indices = range(K) if sweep else (0,31,63)
    for i in indices:
        states2,W2 = execute(job,i)
        proof = prove(W2,statement(job,states2,states2[-1]))
        expect('Freivalds',verify,job,states2,states2[-1],proof)
        expect('product',exact_replay,job,states2,states2[-1],W2)
    print(f'Both paths rejected 6/6 witness faults and {len(indices)}/{len(indices)} re-proved CMUX body faults')
    table = bits(0xCA53,16)
    test_lut(table)
    test_lut_hiding_and_leak(table)
    encrypted_lookup(table)
    test_extra()
    print('PASS (functional fixtures only)')

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',action='store_true',help='inject one body error at every step in separate proofs')
    main(parser.parse_args().sweep)
