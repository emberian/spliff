"""Rebuild the W4A8 byte model using CPU PyTorch and the repository license.

Run from the repository root. The output is a raw, row-major signed-byte file.
Quantization-aware training uses straight-through rounding and dense gradients
through the two selected experts. Only the Rust integer evaluator defines inference.
"""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(2203)
print(torch.__version__)
corpus = torch.tensor(list(Path("LICENSE").read_bytes()), dtype=torch.long)
tokens = 32
batch = 12
params = []


def tensor(*shape, scale=0.10):
    w = nn.Parameter(torch.randn(shape) * scale)
    params.append(w)
    return w


emb = tensor(256, 64, scale=0.45)
pos = tensor(64, 64, scale=0.08)
q, k, v, o = [tensor(64, 64) for _ in range(4)]
router = tensor(16, 64)
experts = tensor(16, 3, 64, 64)
lm = tensor(256, 64)
optimizer = torch.optim.AdamW(params, lr=0.005)


def quant(x, low=-128, high=127):
    x = x.clamp(low / 16, high / 16)
    return x + ((x * 16).round() / 16 - x).detach()


def weight(w):
    return quant(w, -8, 7)


def project(x, w):
    return quant(F.linear(x, weight(w)))


def norm(x):
    return quant(F.rms_norm(x, (64,), eps=5/256))


def train():
    i = torch.randint(len(corpus) - tokens, (batch, 1))
    start = torch.randint(65 - tokens, (batch, 1))
    j = torch.arange(tokens)
    x = quant(emb, -64, 63)[corpus[i + j]] + quant(pos, -64, 63)[start + j]
    n = norm(x)
    heads = [project(n, w).view(batch, tokens, 4, 16).transpose(1, 2)
             for w in [q, k, v]]
    a = F.scaled_dot_product_attention(*heads, is_causal=True)
    x = (x + project(quant(a.transpose(1, 2).reshape_as(x)), o)).flatten(0, 1)
    x = quant(x)
    n = norm(x)
    logits = project(n, router)
    top, idx = logits.topk(2, dim=1)
    mix = top.softmax(1)
    count = F.one_hot(idx, 16).float().mean((0, 1))
    balance = (count * logits.softmax(1).mean(0)).sum() * 16
    z = torch.zeros_like(x)
    for expert, (gate, up, down) in enumerate(experts.unbind()):
        row, slot = torch.where(idx == expert)
        h = n[row]
        gated = quant(quant(F.silu(project(h, gate))) * project(h, up))
        z = z.index_add(0, row, project(gated, down) * mix[row, slot, None])
    y = F.linear(quant(x + quant(z)), weight(lm))
    return F.cross_entropy(y, corpus[i + j + 1].flatten()) + 0.02 * balance


for step in range(1201):
    if step in (900, 1100):
        optimizer.param_groups[0]["lr"] *= 0.3
    optimizer.zero_grad()
    loss = train()
    loss.backward()
    nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()
    if step % 100 == 0:
        print(step, round(loss.item(), 4), flush=True)

with torch.no_grad():
    data = torch.cat([(quant(x, -64, 63) if i < 2 else weight(x)).flatten()
                      for i, x in enumerate(params)])
    Path(sys.argv[1]).write_bytes((data * 16).to(torch.int8).numpy().tobytes())
