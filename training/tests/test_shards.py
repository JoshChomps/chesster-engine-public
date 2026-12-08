"""binpack-shards (Rust) must produce exactly the rows of the Python path (binpack_data.parse_line + data.quiet_mask).

Uses the 3-position sample shipped with the sfbinpack crate, and a real binpack when CHESSTER_BINPACK points to one.
"""
import glob
import os
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chesster import binpack_data, shards  # noqa: E402
from chesster.data import _quiet_chunk  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "binpack-dump", "target", "release")
EXE = ".exe" if os.name == "nt" else ""

import pytest  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(REL, "binpack-shards" + EXE)),
                                reason="build it first: cargo build --release --manifest-path training/binpack-dump/Cargo.toml")


def sample():
    real = os.environ.get("CHESSTER_BINPACK")
    if real:
        return real, ["--every", "500000"]  # whole file, about 2,700 rows
    home = os.path.expanduser("~/.cargo/registry/src")
    return glob.glob(os.path.join(home, "*", "sfbinpack-0.6.5", "test", "ep1.binpack"))[0], []


def test_rust_rows_match_python():
    path, opts = sample()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        subprocess.run([os.path.join(REL, "binpack-shards" + EXE), "--out", d, "--val-every", "7", *opts, path],
                       check=True, capture_output=True)
        tr = np.concatenate(shards.open_rows(d, "train"))
        va = shards.open_rows(d, "val")
        va = np.concatenate(va) if va else tr[:0]
        dump = subprocess.run([os.path.join(REL, "binpack-dump" + EXE), *opts, path], check=True, capture_output=True,
                              text=True).stdout.splitlines()
    py = [r for r in (binpack_data.parse_line(l) for l in dump) if r is not None]
    assert len(py) == len(tr) + len(va) > 0
    is_val = [zlib.crc32(np.asarray(p[0], np.int16).tobytes() + bytes([int(p[1])])) % 7 == 0 for p in py]
    rows = iter(tr), iter(va)  # each split keeps the file order
    quiet = _quiet_chunk((np.stack([p[0] for p in py]), np.array([p[3] for p in py])))
    for p, q, v in zip(py, quiet, is_val):
        r = next(rows[v])
        assert (r["idx"] == p[0]).all() and r["x"] == p[1] and r["pol"] == p[3] and r["ply"] == p[5]
        assert (r["flags"] & 3) / 2 == p[4]
        assert ((r["flags"] & 12) == 0) == q, "quiet flag differs from data.quiet_mask"
        if abs(int(r["score"])) < shards.CLIP:  # beyond it the shard targets are clipped, like the Lichess labels
            assert abs(float(shards.targets(np.array([r["score"]]), shards.SCALE)[0]) - p[2]) < 1e-5


def test_stream_covers_every_row_once():
    path, opts = sample()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        subprocess.run([os.path.join(REL, "binpack-shards" + EXE), "--out", d, "--shard-rows", "2", *opts, path],
                       check=True, capture_output=True)
        s = shards.Stream(d, bs=1, block=1, group=2)
        got = [b["idx"] for b in s.batches(0, 0, "cpu")]
        assert len(got) == s.steps(0, 0) == s.rows
        resumed = [b["idx"] for b in s.batches(0, 0, "cpu", start=1)]
        assert all(torch.equal(a, b) for a, b in zip(got[1:], resumed))


def test_validation_legal_masks_contain_the_stored_move():
    path, opts = sample()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        subprocess.run([os.path.join(REL, "binpack-shards" + EXE), "--out", d, "--val-every", "1", *opts, path],
                       check=True, capture_output=True)
        v = shards.validation(d)
    legal = v["va_legal"]
    assert len(legal) > 0 and legal[torch.arange(len(legal)), v["va_pol"][:len(legal)]].all()
