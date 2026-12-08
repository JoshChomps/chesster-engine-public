"""Build the Lichess training set on its own (CPU only), e.g. on a PC, then copy the .pt file to Drive.

    python -m chesster.build_data --n 8000000 --out data/lichess_8000000.pt --procs 3
    python -m chesster.build_data --n 32000000 --out data/lichess_32m_mq.pt --keep-mates --quiet --jobs 20 --procs 4   # run 4

The work is cut into one job per Lichess file shard (default 20), run on a few low-priority processes, and each finished
job is saved. Stop it any time; running the same command again continues with the jobs that are left.
"""
import argparse
import os

from .data import load, quiet_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8_000_000, help="training positions (validation is n/10 more)")
    ap.add_argument("--out", required=True, help="output .pt file; its .shards folder holds the resumable pieces")
    ap.add_argument("--jobs", type=int, default=20, help="number of pieces (at most the dataset's file shards)")
    ap.add_argument("--procs", type=int, default=3, help="processes at once (the CPU load)")
    ap.add_argument("--keep-mates", action="store_true", help="keep mate-scored rows, labelled +-2000 cp")
    ap.add_argument("--quiet", action="store_true", help="keep only quiet rows (not in check, best move not a capture)")
    a = ap.parse_args()
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)  # children inherit it
    except Exception as e:
        print(f"could not lower priority ({e}); continuing", flush=True)
    d = load("lichess", a.n, a.n // 10, a.out, workers=a.jobs, procs=a.procs, keep_mates=a.keep_mates, quiet=a.quiet)
    print(f"done: {len(d['tr_idx'])} train / {len(d['va_idx'])} val -> {a.out}", flush=True)
    m = quiet_mask(d["tr_idx"], d["tr_pol"], a.out + ".quiet.pt")  # for chesster.train --quiet; saved so Colab need not compute it
    print(f"quiet mask: {int(m.sum())}/{len(m)} quiet -> {a.out}.quiet.pt", flush=True)
    v = quiet_mask(d["va_idx"], d["va_pol"], a.out + ".quiet_val.pt")  # the trainer reports validation on quiet rows too
    print(f"quiet validation mask: {int(v.sum())}/{len(v)} quiet -> {a.out}.quiet_val.pt", flush=True)


if __name__ == "__main__":
    main()
