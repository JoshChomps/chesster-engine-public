"""Trains fp32 and ternary variants of the two-headed net on identical data; resumable, GPU-saturating.

    python -m chesster.train --source synthetic --n 20000 --epochs 3 --bs 512 --hidden 256 128 64          # smoke test
    python -m chesster.train --source lichess --n 2000000 --epochs 8 --cache D/ds.pt --out-dir D/run1 --parallel

Resume: rerun the identical command. Finished variants are skipped (<name>.done.json); an unfinished variant continues
from its last checkpoint (<name>.ckpt, written atomically every --save-every seconds and every epoch). Ctrl-C / interrupting
the cell saves a checkpoint first. --parallel trains the variants as separate processes sharing the GPU.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from . import bitlinear
from .data import load, quiet_mask
from .model import PAD, ChessNet

VARIANTS = {"fp32": "none", "ternary-hidden": "hidden", "ternary-trunk": "trunk", "ternary-all": "all"}
PHASES = {"opening(>=26 pieces)": (26, 99), "middle(14-25)": (14, 25), "endgame(<=13)": (0, 13)}
TRAIN_KEYS = ("hidden", "bs", "lr", "pw", "epochs", "n", "seed", "limit", "quiet", "no_mates", "teacher", "teacher_weight",
              "extra", "unsigned_act", "fp16_quant", "counters", "counter_oversample", "result_weight", "shards", "scale", "kbuckets", "unc", "unc_weight")


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(net, d, dev, amp=False, bs=16384):
    """Validation metrics, always computed in fp32: that is what the engine plays (its integer path equals fp32 PyTorch).
    With amp, `val_mse_fp16` is added so the half/full precision gap is visible. `q_*` are the same metrics on quiet rows
    only (not in check, best move not a capture): the positions the search actually asks the net about."""
    net.eval()
    idx, y, ext, cnt = d["va_idx"], d["va_y"], d.get("va_x"), d.get("va_c")
    n_pol = len(d["va_legal"])
    v_all, v_half, u_all, top1, top3 = [], [], [], 0, 0
    for i in range(0, len(idx), bs):
        b_idx = idx[i:i + bs].to(dev)
        b_ext = None if ext is None else ext[i:i + bs].to(dev)
        b_cnt = None if cnt is None else cnt[i:i + bs].to(dev)
        v, p, u = net.forward_sparse_all(b_idx, b_ext, b_cnt)
        v_all.append(v.float())
        if u is not None:
            u_all.append(u.float())
        if amp:
            with torch.autocast("cuda", dtype=torch.float16):
                v_half.append(net.value_sparse(b_idx, b_ext, b_cnt).float())
        j1 = min(i + bs, n_pol)
        if j1 > i:
            mask = d["va_legal"][i:j1].to(dev)
            p = p[: j1 - i].float().masked_fill(~mask, float("-inf"))
            top = p.topk(3, dim=1).indices
            tgt = d["va_pol"][i:j1].to(dev)[:, None]
            top1 += (top[:, :1] == tgt).sum().item()
            top3 += (top == tgt).any(dim=1).sum().item()
    v = torch.cat(v_all)
    yv = y.to(dev)
    err = (torch.sigmoid(v) - yv) ** 2
    cp_err = (400 * v - 400 * torch.logit(yv.clamp(1e-4, 1 - 1e-4))).abs()
    pieces = (idx.to(dev) != PAD).sum(dim=1)
    out = dict(val_mse=err.mean().item(), val_cp_mae=cp_err.mean().item(),
               policy_top1=top1 / max(n_pol, 1), policy_top3=top3 / max(n_pol, 1))
    if u_all:  # does the uncertainty probe know where the value is wrong? correlation with the actual error, and top-decile lift
        u, a = torch.cat(u_all), (torch.sigmoid(v) - yv).abs()
        out["unc_corr"] = torch.corrcoef(torch.stack([u, a]))[0, 1].item()
        top = u >= u.quantile(0.9)
        out["unc_top10_err"] = a[top].mean().item() / max(a.mean().item(), 1e-9)
    if v_half:
        out["val_mse_fp16"] = ((torch.sigmoid(torch.cat(v_half)) - yv) ** 2).mean().item()
    if d.get("va_quiet") is not None:
        q = d["va_quiet"].to(dev)
        out.update(q_val_mse=err[q].mean().item(), q_cp_mae=cp_err[q].mean().item())
    if cnt is not None:  # where the counter inputs can matter: halfmove clock >= 20 or a repeated position
        c = cnt.to(dev).long()
        rare = ((c & 15) >= 2) | ((c >> 4) > 0)
        if rare.any():
            out.update(rare_val_mse=err[rare].mean().item(), rare_n=int(rare.sum()))
    for name, (lo, hi) in PHASES.items():
        m = (pieces >= lo) & (pieces <= hi)
        if m.any():
            out[f"cp_mae[{name}]"] = cp_err[m].mean().item()
    net.train()
    return out


def gpu_stats(dev):
    """Peak memory of this process and whole-GPU utilisation/memory (all variants share the GPU)."""
    if dev != "cuda":
        return {}
    out = {"gpu_mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    try:
        u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.split(",")
        out.update(gpu_util_pct=int(u[0]), gpu_mem_used_gb=round(int(u[1]) / 1024, 1))
    except Exception:
        pass
    return out


def run(name, quantize, d, args, dev, amp):
    out = args.out_dir
    done_path, ck_path = os.path.join(out, f"{name}.done.json"), os.path.join(out, f"{name}.ckpt")
    key = {k: getattr(args, k) for k in TRAIN_KEYS}
    if os.path.exists(done_path):
        res = json.load(open(done_path))
        if res.get("key") == key:
            print(f"{name}: already finished, skipping", flush=True)
            return res
    torch.manual_seed(args.seed)
    net = ChessNet(tuple(args.hidden), quantize, extra=args.extra, act_unsigned=args.unsigned_act, counters=args.counters,
                   kbuckets=args.kbuckets or None, unc=args.unc).to(dev)
    try:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0, fused=dev == "cuda")
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0)
    stream = None
    if args.shards:  # rows stay on disk (memory-mapped) and arrive in shuffled groups: chesster/shards.py
        from .shards import Stream

        stream = Stream(args.shards, args.bs, quiet=args.quiet, scale=args.scale)
        n = stream.rows
        steps = [stream.steps(ep, args.seed) for ep in range(args.epochs)]
    else:
        n = len(d["tr_idx"])
        steps = [n // args.bs] * args.epochs
    if min(steps) < 1:
        raise ValueError(f"batch size {args.bs} larger than the {n} training positions")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=sum(steps))
    scaler = (torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=amp))
    ep0, step0, history, spent = 0, 0, [], 0.0
    if os.path.exists(ck_path):
        try:
            ck = torch.load(ck_path, map_location=dev)
            if ck["key"] == key and ck["amp"] == amp:
                net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
                scaler.load_state_dict(ck["scaler"])
                ep0, step0, history, spent = ck["epoch"], ck["step"], ck["history"], ck["spent"]
                print(f"{name}: resuming at epoch {ep0 + 1}, step {step0}/{steps[min(ep0, args.epochs - 1)]}", flush=True)
            else:
                print(f"{name}: checkpoint is for different settings, starting fresh", flush=True)
        except Exception as e:  # truncated / corrupt checkpoint
            print(f"{name}: could not load checkpoint ({type(e).__name__}: {e}); starting fresh", flush=True)
    if stream is None:
        cols = {k: d[f"tr_{k}"].to(dev) for k in ("idx", "y", "pol", "x", "c", "res") if d.get(f"tr_{k}") is not None}
        if args.extra and "x" not in cols:
            raise ValueError("--extra needs a dataset with the castling/en-passant byte (rebuild with chesster.build_data)")
        if args.result_weight and "res" not in cols:
            raise ValueError("--result-weight needs game results: use a game-based dataset (chesster.games_data)")

    def epoch_batches(ep, start):
        """Batches of this epoch from `start` on, as dicts of device tensors (idx, y, pol, and x / c / res when present)."""
        if stream is not None:
            yield from stream.batches(ep, args.seed, dev, start)
            return
        g = torch.Generator().manual_seed(args.seed * 1000 + ep)
        perm = torch.randperm(n, generator=g).to(dev)
        for i in range(start, steps[ep]):
            b = perm[i * args.bs:(i + 1) * args.bs]
            yield {k: v[b] for k, v in cols.items()}

    teacher = None
    if args.teacher:  # distillation: the value target becomes w * sigmoid(teacher) + (1 - w) * Stockfish label
        tc = torch.load(args.teacher, map_location=dev, weights_only=False)
        teacher = ChessNet.from_config(tc["config"]).to(dev)
        teacher.load_state_dict(tc["state"])
        teacher.eval().requires_grad_(False)
        print(f"{name}: teacher {args.teacher} ({tc['config']['hidden']}), weight {args.teacher_weight}", flush=True)

    def save(epoch, step):
        atomic_save(dict(key=key, amp=amp, model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), epoch=epoch, step=step, history=history,
                         spent=spent + time.time() - t0), ck_path)

    t0, last_save, bad, total_steps = time.time(), time.time(), 0, 0
    cur = [ep0, step0]  # where an interrupt should resume
    mid = {}
    try:
        for ep in range(ep0, args.epochs):
            start = step0 if ep == ep0 else 0
            acc, cnt = torch.zeros(2, device=dev), 0  # running training losses this epoch (no per-step sync)
            for i, b in enumerate(epoch_batches(ep, start), start):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    v, p, u = net.forward_sparse_all(b["idx"], b.get("x"), b.get("c"))
                y = b["y"]
                if args.result_weight:  # Stockfish-trainer style: part engine eval, part game outcome (side-to-move view)
                    y = (1 - args.result_weight) * y + args.result_weight * b["res"]
                if teacher is not None:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        tv = teacher.value_sparse(b["idx"], b.get("x"), b.get("c"))
                    y = args.teacher_weight * torch.sigmoid(tv.float()) + (1 - args.teacher_weight) * y
                mse = F.mse_loss(torch.sigmoid(v.float()), y)
                ce = F.cross_entropy(p.float(), b["pol"])
                loss = mse + args.pw * ce
                if u is not None:  # uncertainty probe: learns the size of this batch's value error (trunk gradients stopped)
                    loss = loss + args.unc_weight * F.mse_loss(u.float(), (torch.sigmoid(v.float()) - y.float()).abs().detach())
                acc[0] += mse.detach()
                acc[1] += ce.detach()
                cnt += 1
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                cur[0], cur[1] = ep, i + 1
                if i == steps[ep] // 2:  # sample GPU load mid-epoch, while all variants are busy
                    mid = gpu_stats(dev)
                total_steps += 1
                if total_steps % 100 == 0 and not torch.isfinite(loss):
                    bad += 1
                    if bad > 20:
                        raise RuntimeError(f"{name}: loss is not finite (NaN/inf) repeatedly; lower --lr or use --no-amp")
                if time.time() - last_save > args.save_every:
                    save(ep, i + 1)
                    last_save = time.time()
                if args.stop_after and total_steps >= args.stop_after:  # test hook: simulate a disconnect
                    save(ep, i + 1)
                    print(f"{name}: stopped after {total_steps} steps (test)", flush=True)
                    sys.exit(3)
            m = evaluate(net, d, dev, amp)
            m.update(epoch=ep + 1, train_sec=round(spent + time.time() - t0, 1), train_mse=acc[0].item() / max(cnt, 1),
                     train_ce=acc[1].item() / max(cnt, 1), **mid)
            history.append(m)
            print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
            save(ep + 1, 0)
            cur[0], cur[1] = ep + 1, 0
            last_save = time.time()
    except KeyboardInterrupt:
        save(*cur)
        print(f"{name}: interrupted, checkpoint saved; rerun the same command to continue", flush=True)
        sys.exit(130)
    fp32_b, packed_b = net.storage_bytes()
    res = dict(name=name, quantize=quantize, key=key, amp=amp, final=history[-1], history=history,
               zero_frac=net.ternary_fraction(), params=sum(p.numel() for p in net.parameters()),
               fp32_bytes=fp32_b, packed_bytes=packed_b)
    # meta travels inside the file, so a download that lost its name can still be identified (python -m chesster.export --info X.pt)
    meta = dict(run=args.run_name or os.path.basename(os.path.normpath(out)), variant=name, key=key, amp=amp,
                script_id=os.environ.get("CHESSTER_SCRIPT_ID", ""), finished=time.strftime("%Y-%m-%d %H:%M"), final=history[-1])
    atomic_save(dict(state=net.state_dict(), config=net.config(), meta=meta), os.path.join(out, f"{name}.pt"))
    json.dump(res, open(done_path, "w"), indent=2)
    return res


def summarize(out_dir, names):
    rows = [json.load(open(os.path.join(out_dir, f"{n}.done.json"))) for n in names
            if os.path.exists(os.path.join(out_dir, f"{n}.done.json"))]
    json.dump(rows, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
    print("\nvariant            val_mse  cp_mae  top1   top3   packed_KB   (fp32; diagnostics only: the harness and games decide)")
    for r in rows:
        f = r["final"]
        print(f"{r['name']:<18} {f['val_mse']:.4f}  {f['val_cp_mae']:6.1f}  {f['policy_top1']:.3f}  {f['policy_top3']:.3f}  {r['packed_bytes'] / 1024:8.0f}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="synthetic", choices=["synthetic", "lichess"])
    p.add_argument("--n", type=int, default=20000, help="training positions (validation = n/10)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=8192)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--pw", type=float, default=0.2, help="policy loss weight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--cache", default=None, help="path to save/load the processed dataset (use a Drive path)")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--workers", type=int, default=None, help="dataset-build processes (default: all CPU cores)")
    p.add_argument("--parallel", action="store_true", help="train the variants as concurrent processes on one GPU")
    p.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    p.add_argument("--save-every", type=float, default=120, help="seconds between checkpoints")
    p.add_argument("--limit", type=int, default=0, help="train on only the first N training positions (after --quiet)")
    p.add_argument("--quiet", action="store_true", help="drop training positions in check or whose best move is a capture")
    p.add_argument("--no-mates", action="store_true", help="drop mate-labelled training rows (|cp| > 1800, built with --keep-mates)")
    p.add_argument("--teacher", default="", help="checkpoint of a trained net whose value the student learns (distillation)")
    p.add_argument("--teacher-weight", type=float, default=0.5, help="share of the value target taken from the teacher")
    p.add_argument("--unc", action="store_true", help="add the uncertainty probe (predicts |value - target|; does not change the value net)")
    p.add_argument("--unc-weight", type=float, default=1.0, help="loss weight of the uncertainty probe")
    p.add_argument("--extra", action="store_true", help="add the 12 castling / en-passant inputs (needs a dataset built with them)")
    p.add_argument("--unsigned-act", action="store_true", help="quantise activations to 0..255 instead of -127..127")
    p.add_argument("--fp16-quant", action="store_true",
                   help="old behaviour: round activations in fp16 under mixed precision (default: the quantised path runs in fp32)")
    p.add_argument("--counters", action="store_true",
                   help="add the 12 halfmove-clock / repetition inputs (needs --extra and a game-based dataset)")
    p.add_argument("--counter-oversample", type=int, default=1,
                   help="repeat training rows with halfmove clock >= 20 or a repetition this many times in total (game data)")
    p.add_argument("--result-weight", type=float, default=0.0,
                   help="value target = (1 - W) x eval + W x game result (game data only)")
    p.add_argument("--kbuckets", default="", help="king-bucket map for the inputs (model.KING_BUCKETS, e.g. kb8); default none")
    p.add_argument("--shards", default="", help="directory of row shards (training/binpack-dump, binary binpack-shards): train from disk")
    p.add_argument("--scale", type=float, default=1028.0, help="shards: y = sigmoid(score / scale); 1028 matches the cp/400 sets")
    p.add_argument("--run-name", default="", help="stored inside the checkpoint (default: the out-dir name)")
    p.add_argument("--stop-after", type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args()
    bitlinear.FP32_QUANT = not args.fp16_quant

    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda" and not args.no_amp
    ncpu = os.cpu_count() or 1
    torch.backends.cudnn.benchmark = True
    child = len(args.variants) == 1 and os.environ.get("CHESSTER_CHILD") == "1"
    print(f"device={dev} amp={amp} cpus={ncpu} variants={args.variants}", flush=True)

    if args.shards:
        from .shards import manifest, validation

        if args.limit or args.no_mates or args.counters or args.counter_oversample > 1:
            raise ValueError("--shards takes no --limit / --no-mates / --counters / --counter-oversample (filter when writing shards)")
        d = validation(args.shards, scale=args.scale)
        print(f"shards {args.shards}: validation {len(d['va_idx'])} rows ({int(d['va_quiet'].sum())} quiet), "
              f"scale {args.scale}, quiet training rows only: {args.quiet}", flush=True)
    else:
        d = load(args.source, args.n, args.n // 10, args.cache, args.workers)
    if args.shards:
        print(f"train={manifest(args.shards)['train_rows']} rows on disk (before the quiet filter) val={len(d['va_idx'])}", flush=True)
    else:
        if "tr_pol_played" in d:  # game-based dataset (chesster.games_data)
            from .games_data import adapt

            d = adapt(d)
            print(f"game-based dataset: {len(d['tr_idx'])} labelled training rows, {len(d['va_idx'])} validation", flush=True)
        if args.counters and d.get("tr_c") is None:
            raise ValueError("--counters needs a game-based dataset (chesster.games_data): position sets have no counters")
        tr_keys = [k for k in ("tr_idx", "tr_y", "tr_pol", "tr_x", "tr_c", "tr_res") if k in d]
        if args.quiet:
            keep = quiet_mask(d["tr_idx"], d["tr_pol"], args.cache + ".quiet.pt" if args.cache else None)
            print(f"quiet filter keeps {int(keep.sum())}/{len(keep)} training positions", flush=True)
            for k in tr_keys:
                d[k] = d[k][keep]
            d["va_quiet"] = quiet_mask(d["va_idx"], d["va_pol"], args.cache + ".quiet_val.pt" if args.cache else None)
            print(f"quiet validation rows: {int(d['va_quiet'].sum())}/{len(d['va_quiet'])} (reported as q_val_mse / q_cp_mae)", flush=True)
        if args.no_mates:
            keep = (d["tr_y"] > 0.0110) & (d["tr_y"] < 0.9890)  # 1800 cp; ordinary evals are clipped at 1500 cp, mates are 2000
            print(f"no-mates keeps {int(keep.sum())}/{len(keep)} training positions", flush=True)
            for k in tr_keys:
                d[k] = d[k][keep]
        if args.limit:
            for k in tr_keys:
                d[k] = d[k][: args.limit]
        if args.counter_oversample > 1 and d.get("tr_c") is not None:
            c = d["tr_c"].long()
            rare = torch.nonzero(((c & 15) >= 2) | ((c >> 4) > 0)).squeeze(1)
            extra_rows = rare.repeat(args.counter_oversample - 1)
            for k in tr_keys:
                d[k] = torch.cat([d[k], d[k][extra_rows]])
            print(f"counter oversample x{args.counter_oversample}: {len(rare)} rare rows, +{len(extra_rows)} copies", flush=True)
        print(f"train={len(d['tr_idx'])} val={len(d['va_idx'])} policy-eval={len(d['va_legal'])}", flush=True)

    if args.parallel and len(args.variants) > 1 and not child:
        if not args.cache and not args.shards:  # children read the dataset from disk
            args.cache = os.path.join(args.out_dir, "dataset.pt")
            torch.save(d, args.cache)
        del d
        base = [sys.executable, "-m", "chesster.train", "--source", args.source, "--n", str(args.n), "--epochs", str(args.epochs),
                "--bs", str(args.bs), "--lr", str(args.lr), "--pw", str(args.pw), "--seed", str(args.seed),
                "--hidden", *map(str, args.hidden), *(["--cache", args.cache] if args.cache else []), "--out-dir", args.out_dir,
                *(["--shards", args.shards, "--scale", str(args.scale)] if args.shards else []),
                "--limit", str(args.limit)] + (["--quiet"] if args.quiet else []) + (["--no-mates"] if args.no_mates else []) + (
                ["--teacher", args.teacher, "--teacher-weight", str(args.teacher_weight)] if args.teacher else []) + [
                "--save-every", str(args.save_every)] + (["--no-amp"] if args.no_amp else []) + (
                ["--extra"] if args.extra else []) + (["--unsigned-act"] if args.unsigned_act else []) + (
                ["--fp16-quant"] if args.fp16_quant else []) + (["--run-name", args.run_name] if args.run_name else []) + (
                ["--counters"] if args.counters else []) + (["--kbuckets", args.kbuckets] if args.kbuckets else []) + [
                "--counter-oversample", str(args.counter_oversample), "--result-weight", str(args.result_weight)] + (
                ["--unc", "--unc-weight", str(args.unc_weight)] if args.unc else [])
        env = dict(os.environ, CHESSTER_CHILD="1", OMP_NUM_THREADS=str(max(1, ncpu // len(args.variants))))
        procs = [(v, subprocess.Popen(base + ["--variants", v], env=env)) for v in args.variants]
        try:
            codes = {v: pr.wait() for v, pr in procs}
        except KeyboardInterrupt:
            for _, pr in procs:
                pr.send_signal(2)
            for _, pr in procs:
                pr.wait(timeout=120)
            print("interrupted; rerun the same command to continue", flush=True)
            sys.exit(130)
        bad = {v: c for v, c in codes.items() if c != 0}
        summarize(args.out_dir, args.variants)
        if bad:
            sys.exit(f"variant process(es) failed or stopped: {bad}")
        return

    for name in args.variants:
        run(name, VARIANTS[name], d, args, dev, amp)
    if not child:
        summarize(args.out_dir, args.variants)


if __name__ == "__main__":
    main()
