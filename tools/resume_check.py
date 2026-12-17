"""Compare two runs bit for bit (exact-resume check): log.npz arrays and score.json.

    .venv/bin/python tools/resume_check.py <run_a> <run_b> [--from-t T]

For each log.npz array: identical, or the first differing frame (time) and the max |difference| from there. score.json
is compared as JSON (total, items, events, ...), ignoring nothing. With --from-t only frames at t >= T are compared
(contacts: their frames). Exit code 0 when everything compared is identical.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _first_diff(x: np.ndarray, y: np.ndarray):
    if x.shape != y.shape:
        return "shape", x.shape, y.shape
    if x.tobytes() == y.tobytes():
        return None
    xv = x.reshape(len(x), -1) if x.ndim and len(x) else x.reshape(1, -1)
    yv = y.reshape(len(y), -1) if y.ndim and len(y) else y.reshape(1, -1)
    rows = np.flatnonzero([a.tobytes() != b.tobytes() for a, b in zip(xv, yv)])
    i = int(rows[0]) if len(rows) else 0
    with np.errstate(invalid="ignore"):
        d = np.nanmax(np.abs(xv[i:].astype(float) - yv[i:].astype(float))) if xv.dtype.kind in "fiu" else float("nan")
    return "row", i, float(d)


def _json_diff(a, b, path=""):
    if type(a) is not type(b):
        return [f"{path}: {a!r} != {b!r}"[:200]]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'b' if k not in a else 'a'}")
            else:
                out += _json_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _json_diff(x, y, f"{path}[{i}]")]
    return [] if a == b or (a != a and b != b) else [f"{path}: {a!r} != {b!r}"[:200]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--from-t", type=float, default=None)
    o = ap.parse_args(argv)
    A, B = Path(o.a), Path(o.b)
    za, zb = np.load(A / "log.npz"), np.load(B / "log.npz")
    ta = za["t"]
    k0 = 0 if o.from_t is None else int(np.searchsorted(ta, o.from_t - 1e-9))
    ok = True
    keys = sorted(set(za.files) | set(zb.files))
    for k in keys:
        if k not in za.files or k not in zb.files:
            print(f"{k}: only in {'a' if k in za.files else 'b'}")
            ok = False
            continue
        x, y = za[k], zb[k]
        if k.startswith("contact_") and k0:
            fa, fb = za["contact_frame"], zb["contact_frame"]
            x, y = x[fa >= k0], y[fb >= k0]
        elif k0 and x.ndim and len(x) == len(ta):
            x, y = x[k0:], y[k0:]
        d = _first_diff(x, y)
        if d is not None:
            ok = False
            if d[0] == "shape":
                print(f"{k}: shape {d[1]} != {d[2]}")
            else:
                fr = d[1] + (k0 if not k.startswith("contact_") else 0)
                tt = f" (t = {ta[fr]:.3f} s)" if not k.startswith("contact_") and fr < len(ta) else ""
                print(f"{k}: first differing row {fr}{tt}, max |diff| from there {d[2]:.3g}")
    print(f"log.npz: {'IDENTICAL' if ok else 'DIFFERENT'} ({len(keys)} arrays, frames {k0}..{len(ta) - 1})")
    sa, sb = A / "score.json", B / "score.json"
    if sa.exists() and sb.exists():
        diffs = _json_diff(json.loads(sa.read_text()), json.loads(sb.read_text()))
        for d in diffs[:20]:
            print("score", d)
        print(f"score.json: {'IDENTICAL' if not diffs else f'DIFFERENT ({len(diffs)} fields)'}")
        ok = ok and not diffs
    else:
        print("score.json: missing in one run (not compared)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
