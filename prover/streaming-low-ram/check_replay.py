"""Fault only the replay after the first, canonical proof has been accepted."""
import os
import subprocess
import uuid
from pathlib import Path

from run import REFERENCE, check, digest, exclusive, invoke

HEADER = (2048 + 512) * 256 * 4
OPENING = 27648 * 64 * 36


def send(dst, path, first=0, length=None, flip_last=False):
    with path.open('rb') as src:
        src.seek(first)
        left = path.stat().st_size - first if length is None else length
        while left:
            block = src.read(min(left, 65536))
            check(block, 'short fixture')
            left -= len(block)
            if not left and flip_last:
                block = block[:-1] + bytes([block[-1] ^ 1])
            dst.write(block)


def exercise(fd, pub, receipt, fault):
    # SHA 16K has one 64-lane stripe. Its replay order equals file order.
    child = subprocess.Popen(['./stream', 'verify', 'sha', '16384', 'pipe', 'pipe'],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             pass_fds=(fd,))
    with child.stdin as dst:
        send(dst, pub)
        send(dst, receipt)
        send(dst, pub, flip_last=fault == 'public')
        if fault != 'public':
            send(dst, receipt, HEADER, OPENING, flip_last=fault == 'opening')
    child.wait()
    reason = child.stderr.read().decode().strip()
    if fault:
        check(child.returncode == 1 and reason == f'REJECT {fault} replay', reason)
    else:
        check(child.returncode == 0 and b'VERIFIED' in child.stdout.read(), 'valid pipe')
    print(reason or 'ACCEPT identical replay', flush=True)


def main():
    base = Path('tmp') / uuid.uuid4().hex
    pub, wire = base.with_suffix('.public'), base.with_suffix('.proof')
    with exclusive() as fd:
        args = ['sha', '16384', str(pub), str(wire)]
        invoke(fd, ['stream', *args])
        invoke(fd, ['verify', *args])
        try:
            check(digest(pub) == REFERENCE['sha.public'], 'public fixture')
            check(digest(wire) == REFERENCE['sha.proof'], 'proof fixture')
            for fault in ('', 'public', 'opening'):
                exercise(fd, pub, wire, fault)
        finally:
            wire.unlink()
            pub.unlink()


if __name__ == '__main__':
    main()
