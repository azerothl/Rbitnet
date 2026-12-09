"""Read GGUF header only: architecture and tensor-type histogram."""
import os
import struct
from collections import Counter
from pathlib import Path

PATH = Path(os.environ.get("GGUF_PATH", ""))
if not os.environ.get("GGUF_PATH"):
    raise SystemExit("Set GGUF_PATH to a local GGUF before running this helper")
NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0",
}


def main():
    handle = PATH.open("rb")

    def take(n):
        blob = handle.read(n)
        if len(blob) != n:
            raise EOFError(n)
        return blob

    def u32():
        return struct.unpack("<I", take(4))[0]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    def string():
        length = u64()
        return take(length).decode("utf-8", "replace")

    def skip_value(kind):
        if kind == 8:
            string()
        elif kind == 9:
            item = u32()
            count = u64()
            for _ in range(count):
                skip_value(item)
        elif kind in (0, 1, 7):
            take(1)
        elif kind in (2, 3):
            take(2)
        elif kind in (4, 5, 6):
            take(4)
        elif kind in (10, 11, 12):
            take(8)
        else:
            raise RuntimeError(f"unknown gguf value type {kind}")

    assert take(4) == b"GGUF"
    version = u32()
    n_tensors = u64()
    n_kv = u64()
    wanted = {}
    for _ in range(n_kv):
        key = string()
        kind = u32()
        keep = key in {
            "general.architecture", "general.name", "general.basename", "general.size_label",
        } or key.endswith((
            "block_count", "embedding_length", "parameter_count", "file_type",
            "context_length", "feed_forward_length", "head_count",
        ))
        if keep and kind == 8:
            wanted[key] = string()
        elif keep and kind in (4, 5):
            wanted[key] = u32()
        elif keep and kind in (10, 11):
            wanted[key] = u64()
        else:
            skip_value(kind)
    types = Counter()
    samples = []
    for index in range(n_tensors):
        name = string()
        dims = u32()
        shape = [u64() for _ in range(dims)]
        ty = u32()
        u64()
        types[ty] += 1
        if index < 6 or name in ("blk.0.attn_q.weight", "output.weight", "token_embd.weight"):
            samples.append((name, NAMES.get(ty, str(ty)), shape))
    print("version", version, "tensors", n_tensors, "kv", n_kv, "header_pos", handle.tell(), "bytes", PATH.stat().st_size)
    for key, value in wanted.items():
        print(key, value)
    print("types", {NAMES.get(k, str(k)): v for k, v in sorted(types.items())})
    for item in samples:
        print(*item)


if __name__ == "__main__":
    main()
