"""Cross-check the logged Turbo measurements against local captures and all 8 negative controls."""
import json
import re
import argparse
from pathlib import Path

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--capture-dir", type=Path, required=True)
parser.add_argument("--results", type=Path, default=base / "results")
options = parser.parse_args()
data, source = options.results, options.capture_dir
rejections = dict(
    wrong_post='public tuple',
    rollback='world undo bus',
    mpt='capture',
    alu='opcode operands/results vs execution',
    mul='opcode operands/results vs execution',
    ecrecover='ECDSA witness vs recovered key',
    fold='mul256 transpose',
    poly_carry='mul256 polynomial carry',
)


def parse(path):
    raw = path.read_text()
    rec = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        key = line.split()[0]
        if key == "KECCAK":
            labels, counts = re.findall(r'\[([^\]]+)\]', line)
            rec[key] = dict(zip(labels.split(), map(int, counts.split()), strict=True))
        elif key in ("BLOCK", "ROOTS", "PRESENT", "TRACE", "FRAMES", "SIG", "HIST", "REPLAY_MS",
                     "RAM", "HASH", "BUS", "ARITH", "DRIVER_MS", "STAGES_MS", "LEAF", "PROVED", "ACCEPT"):
            if key == "LEAF":
                key = line.split()[1]
            rec[key] = {}
            for field, value in re.findall(r'(\w+)=(\S+)', line):
                if value.isdigit():
                    value = int(value)
                elif re.fullmatch(r'\d+\.\d+', value):
                    value = float(value)
                rec[key][field] = value
        elif key == "PROCESS_WALL_S":
            rec["PROCESS_WALL_S"] = float(line.split()[1])
    return rec


def check(height):
    number = str(height)
    prove = parse(data / (number + '.prove.log'))
    verify = parse(data / (number + '.verify.log'))
    target = json.loads((source / number / 'block.json').read_text())
    b = prove['BLOCK']
    assert target['number'] == height
    assert target['hash'] == b['hash']
    assert b['gas'] == target['receipts'][-1]['cumulativeGasUsed']
    assert len(target['transactions']) == b['tx']
    assert len(target['withdrawals']) == b['withdrawals']
    assert len(target['touched']) == b['touched']
    assert sum(len(a['slots']) for a in target['touched']) == b['slots']
    assert sum(len(r['logs']) for r in target['receipts']) == b['logs']
    assert sum(r['status'] == 0 for r in target['receipts']) == b['failed']
    assert [b['parent'], b['hash'], b['computed_post'], str(b['gas'])] == (base / 'inputs' / number).read_text().split()
    assert prove['TRACE']['opcodes'] == sum(prove['HIST'].values())
    assert prove['HASH']['permutations'] == sum(prove['KECCAK'].values()) == prove['keccak']['count']
    assert prove['HASH']['opcode_outputs'] == prove['HIST']['20']
    for key in ['BLOCK', 'ROOTS', 'PRESENT', 'TRACE', 'FRAMES', 'SIG', 'HIST', 'RAM', 'KECCAK', 'HASH', 'BUS', 'ARITH']:
        assert prove[key] == verify[key], key
    nbytes = prove['DRIVER_MS']['first_leaf']
    nshards = 0
    for key in ['records', 'add_cmp', 'logic', 'mul256', 'mul_reduce', 'secp_modulus', 'keccak']:
        leaf = prove[key]
        assert max(1, (leaf['count'] + leaf['capacity'] - 1) // leaf['capacity']) == leaf['shards']
        assert leaf['wire_bytes'] == verify[key]['wire_bytes']
        nbytes += leaf['wire_bytes']
        nshards += leaf['shards']
    assert nbytes == prove['PROVED']['bytes'] == verify['ACCEPT']['bytes']
    assert nshards == prove['PROVED']['shards'] == verify['ACCEPT']['shards']
    for name, expected in rejections.items():
        raw = (data / f'{height}.{name}.log').read_text()
        assert 'REJECT ' + expected in raw and 'ACCEPT' not in raw, (name, raw[-300:])
    assert not (base / 'tmp' / (number + '.proof')).exists()
    print(height, nshards, 'verified shards,', nbytes, 'bytes (%.2f MiB),' % (nbytes / (1024 * 1024)),
          len(rejections), 'expected rejections')
    out = {'prove': prove, 'verify': verify, 'rejections': rejections}
    sync_log = data / (number + '.prove_sync.log')
    if sync_log.exists():
        out['prove_sync'] = parse(sync_log)
    return out


if __name__ == '__main__':
    report = {height: check(height) for height in [26651203, 26652316]}
    (data / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
