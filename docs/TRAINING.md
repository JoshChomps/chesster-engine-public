# Training a net

The training code is in [training/](../training/): Python 3.10+ and PyTorch. A GPU helps a lot but is not required for
small runs.

```
cd training
pip install -r requirements.txt
```

## 1. Build a dataset

The shipped net learned from the [Lichess evaluation database](https://huggingface.co/datasets/Lichess/chess-position-evaluations)
(positions analysed by Stockfish, CC0). This downloads and processes 40 million positions. It can be resumed if
interrupted.

```
python -m chesster.build_data --n 40000000 --out data/lichess_40m.pt --keep-mates --jobs 20 --procs 4
```

`--quiet` keeps only quiet positions (not in check, best move not a capture). The trainer can also apply that filter
itself, as below. Other sources:
- **PGN games with evaluations:** `chesster/games_data.py`.
- **Stockfish `.binpack` files:** for hundreds of millions of positions. `binpack-dump/` (Rust) writes memory-mapped
  shards, and the trainer reads them with `--shards DIR`.

## 2. Train

The recipe for the shipped net (trained on one T4 GPU):

```
python -m chesster.train --source lichess --n 40000000 --cache data/lichess_40m.pt \
    --hidden 1024 32 32 --variants ternary-hidden --epochs 8 --bs 2048 --lr 0.002 --pw 0.02 --seed 0 \
    --quiet --no-mates --out-dir out/mynet
```

- `--variants ternary-hidden` trains the hidden layers with ternary weights (quantisation-aware: the forward pass uses
  the −1/0/+1 weights, and the gradients update float copies).
- `--quiet` trains on quiet positions only. Those are the ones the engine evaluates, at the end of its quiescence search.
  This gave about +230 Elo (±150) at the same data size.
- `--no-mates` drops mate-scored positions.
- `--pw` is the weight of an optional policy (move) loss.

Training writes a checkpoint every few minutes and resumes from it if rerun. The scores it prints (`val_mse`, `cp_mae`)
are diagnostics only. Nets that looked better on them lost in games more than once.

## 3. Export and use

```
python -m chesster.export out/mynet/ternary-hidden.pt mynet.chnet
target/release/chesster bench training/mynet.chnet          # from the repository root
target/release/chesster --net training/mynet.chnet          # play with it
```

`python training/tests/test_rust_net.py` checks that the Rust engine and PyTorch compute the same values on the same
nets. Run it after changing either side.

## 4. Judge it in games

Compare a new net with the shipped one in games against Stockfish, not by training loss. See [TESTING.md](TESTING.md):

```
A_NET=training/mynet.chnet B_EXE=target/release/chesster tools/gauntlet_ab.sh mynet_vs_default
```

## Tests

```
cd training && python -m pytest -q tests
```

Some tests need the shard tool (`cargo build --release --manifest-path training/binpack-dump/Cargo.toml`) and are
skipped without it.
