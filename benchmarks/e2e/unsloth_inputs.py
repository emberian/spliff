"""Pack or install the public two-token integer inputs. No model weights or outputs."""
import argparse
import hashlib
from pathlib import Path
import struct


def layout():
    yield "0-tokens", 8
    for p in range(2):
        for layer in range(40):
            for name, size in (("ffn_moe_probs", 1024), ("ffn_moe_topk", 32),
                               ("xk", 2336), ("x8", 2176), ("downk", 4672), ("down8", 544)):
                yield f"{p}-{name}-{layer}", size


def check(root, fields):
    """Check every public input occurrence against the published packet.

    Run alongside the native/Wasm readers. No GGUF or receipt decoding here.
    """
    flip = bytes(i ^ 128 for i in range(256))
    router = (root / "routers/statement.bin").read_bytes()
    for index in range(80):
        pos, layer = divmod(index, 40)

        def get(name):
            return fields[f"{pos}-{name}-{layer}"]

        public = (root / f"p{pos}-l{layer}/statement.bin").read_bytes()
        header = router[344*index:344*(index+1)]
        start = 344*80 + 3156*index
        if public[:3500] != header + router[start:start+3156]:
            raise ValueError(f"routing mismatch at {index}")
        ranks = struct.unpack("<8I", get("ffn_moe_topk"))
        if header[16:24] != bytes(ranks):
            raise ValueError(f"changed schedule at {index}")
        scores = get("ffn_moe_probs")
        for i in range(256):
            at = 344 + 12*i + (0 if i in ranks else 4)
            if public[at:at+4] != scores[4*i:4*i+4]:
                raise ValueError(f"changed score at {index}, expert {i}")

        # Rows are grouped by ggml_type, then rank, projection, channel
        # group and activation block. Each contains x, d and signed outputs.
        gate = 23 if layer < 8 else 12 if layer < 32 else 13
        down = 13 if layer < 32 else 14
        matrices = [(8, 8, j) for j in range(3)] + [
            (down if j == 2 else gate, slot, j) for slot in range(8) for j in range(3)]
        at = 3500
        for kind, slot, proj in sorted(matrices):
            shared = kind == 8
            raw = get(("down" if proj == 2 else "x") + ("8" if shared else "k"))
            if not shared and proj == 2:
                raw = raw[584*slot:584*(slot+1)]
            width, size = (32, 34) if shared else (256, 292)
            step = width + 4 + (1024//width) * (8 if kind in (12, 13) else 4)
            parts = []
            for off in range(0, len(raw), size):
                d = struct.pack("<f", struct.unpack_from("<e", raw, off)[0]) if shared else raw[off:off+4]
                begin = off + (2 if shared else 4)
                parts.append(raw[begin:begin+width].translate(flip) + d)
            for row in range(1024):
                if not public.startswith(parts[row % len(parts)], at):
                    raise ValueError(f"changed activation at {index}, {slot}, {proj}, {row}")
                at += step
        if not public.startswith(b"SPLIFF-APP\x01", at):
            raise ValueError("unexpected public endpoint layout")
    print("80 decisions and 2,211,840 activation broadcasts match")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["pack", "install", "check", "blocks"])
    ap.add_argument("root", type=Path)
    ap.add_argument("packet", type=Path)
    args = ap.parse_args()
    path = args.root / "trace"
    if args.mode == "pack":
        packet = bytearray(b"UDINPUT1")
        for name, size in layout():
            data = (path / name).read_bytes()
            if len(data) != size:
                raise ValueError(f"bad length of {name}")
            packet.extend(data)
        if packet[8:16] != struct.pack("<II", 9419, 1814):
            raise ValueError("expected the two tokens of Hello world")
        with args.packet.open("xb") as f:
            f.write(packet)
    else:
        packet = args.packet.read_bytes()
        if hashlib.sha256(packet).hexdigest() != "9210fc484cfcb8fdb4276f3dc6387b6333b5eb5b97d237d40ac5dfe6643dc91f":
            raise ValueError("unexpected public input packet")
        if args.mode == "install":
            path.mkdir(parents=True, exist_ok=False)
        fields = {}
        at = 8
        for name, size in layout():
            fields[name] = packet[at:at+size]
            if args.mode == "install":
                (path / name).write_bytes(fields[name])
            at += size
        if args.mode == "check":
            check(args.root, fields)
        if args.mode == "blocks":
            # Two single-token epochs. Each Q8_K block carries a scale,
            # 256 signed bytes and 16 group sums. Use only its signed bytes.
            with (args.root / "inputs.q8").open("xb") as out:
                for pos, token in enumerate(struct.unpack("<II", fields["0-tokens"])):
                    out.write(struct.pack("<QQIB", 42, pos, token, 1))
                    for layer in range(40):
                        raw = fields[f"{pos}-xk-{layer}"]
                        for off in range(0, len(raw), 292):
                            out.write(raw[off+4:off+260])
    print(hashlib.sha256(packet).hexdigest())


if __name__ == "__main__":
    main()
