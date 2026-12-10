"""Read routed expert weights at their GGUF offsets on Windows."""

import argparse
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
from pathlib import Path
import platform
import time

from gguf import GGUFReader


ALIGNMENT = 4096
GENERIC_READ = 0x80000000
FILE_SHARE_READ = 1
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000


class UnbufferedFile:
    def __init__(self, path, max_bytes):
        api = c.WinDLL("kernel32", use_last_error=True)
        api.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
        api.CreateFileW.restype = w.HANDLE
        api.SetFilePointerEx.argtypes = [w.HANDLE, c.c_longlong, c.c_void_p, w.DWORD]
        api.ReadFile.argtypes = [w.HANDLE, c.c_void_p, w.DWORD, c.POINTER(w.DWORD), c.c_void_p]
        api.CloseHandle.argtypes = [w.HANDLE]
        self.api = api
        self.buffer = c.create_string_buffer(max_bytes + 3 * ALIGNMENT)
        self.address = (c.addressof(self.buffer) + ALIGNMENT - 1) & -ALIGNMENT
        self.handle = api.CreateFileW(
            str(path), GENERIC_READ, FILE_SHARE_READ, None, 3, FILE_FLAG_NO_BUFFERING, None
        )
        if self.handle == w.HANDLE(-1).value:
            raise c.WinError(c.get_last_error())

    def read(self, offset, size):
        start = offset & -ALIGNMENT
        end = (offset + size + ALIGNMENT - 1) & -ALIGNMENT
        actual = w.DWORD()
        if not self.api.SetFilePointerEx(self.handle, start, None, 0):
            raise c.WinError(c.get_last_error())
        if not self.api.ReadFile(self.handle, self.address, end - start, c.byref(actual), None):
            raise c.WinError(c.get_last_error())
        if actual.value != end - start:
            raise EOFError(f"short direct read at {start}")
        return actual.value

    def verify(self, file, offset, size):
        self.read(offset, size)
        file.seek(offset)
        payload = c.string_at(self.address + offset % ALIGNMENT, size)
        assert payload == file.read(size)
        return hashlib.sha256(payload).hexdigest()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.api.CloseHandle(self.handle)


def ranges(path, keys, group_bytes_by_layer):
    reader = GGUFReader(path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    groups = []
    for layer, expert in keys:
        group = []
        for projection in ("gate", "up", "down"):
            tensor = tensors[f"blk.{layer}.ffn_{projection}_exps.weight"]
            experts = int(tensor.shape[-1])
            assert 0 <= expert < experts and tensor.n_bytes % experts == 0
            width = tensor.n_bytes // experts
            group.append((int(tensor.data_offset) + expert * width, int(width)))
        assert sum(size for _, size in group) == group_bytes_by_layer[str(layer)]
        groups.append(group)
    return groups


def measure_model(path, model):
    groups = ranges(path, model["io_sample"], model["group_bytes_by_layer"])
    max_bytes = max(size for group in groups for _, size in group)
    buffer = memoryview(bytearray(max_bytes))
    recording = []
    with path.open("rb", buffering=0) as cached, UnbufferedFile(path, max_bytes) as direct:
        hashes = [direct.verify(cached, start, size) for group in groups for start, size in group]
        for trial in range(4):
            modes = ("unbuffered", "warm_file_cache")
            if trial % 2:
                modes = modes[::-1]
            order = list(range(len(groups)))
            shift = trial * 7 % len(groups)
            order = order[shift:] + order[:shift]
            for mode in modes:
                for index in order:
                    start_ns = time.perf_counter_ns()
                    read_bytes = 0
                    for offset, size in groups[index]:
                        if mode == "unbuffered":
                            read_bytes += direct.read(offset, size)
                        else:
                            cached.seek(offset)
                            count = cached.readinto(buffer[:size])
                            if count != size:
                                raise EOFError(f"short buffered read at {offset}")
                            read_bytes += count
                    recording.append({"trial": trial, "mode": mode, "group": index,
                                      "bytes": read_bytes, "ns": time.perf_counter_ns() - start_ns})
    return {"file": path.name, "model_file_bytes": path.stat().st_size, "groups": groups,
            "payload_hashes": hashes, "readings": recording}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay = json.loads(args.replay.read_bytes())
    models = json.loads(args.models.read_bytes())["models"]
    results = {model["id"]: measure_model(Path(model["gguf"]), replay[model["id"]])
               for model in models if model["id"] in replay}
    report = {"platform": platform.platform(), "alignment": ALIGNMENT, "models": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
