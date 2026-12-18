"""Compare two full-vocabulary dumps from qwen4_prefill_digest (requires NumPy)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    data = np.fromfile(path, dtype="<f4").reshape(60, -1).astype(np.float64)
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"Invalid logit dump: {path}")
    return data


def log_softmax(x):
    shifted = x - x.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def compare(reference, candidate):
    a, b = load(reference), load(candidate)
    if a.shape != b.shape:
        raise ValueError("Vocabulary sizes differ")
    p = log_softmax(a)
    kl = (np.exp(p) * (p - log_softmax(b))).sum(axis=1)
    eq = a.argmax(axis=1) == b.argmax(axis=1)
    return {
        "top1": int(eq.sum()),
        "changed": np.flatnonzero(~eq).tolist(),
        "rmse": float(np.sqrt(((a - b) ** 2).mean())),
        "kl": float(kl.mean()),
        "maxkl": float(kl.max()),
        "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
