---
license: agpl-3.0
tags:
  - chess
  - nnue
  - uci
  - game-playing
library_name: chesster
---

# Chesster

Chesster is a UCI chess engine written in Rust. It pairs a small neural-network evaluation (NNUE-style, with ternary
hidden layers) with an alpha-beta search. It plays at **about 2600 against Stockfish 19** at its `UCI_Elo` strength
setting.

## Files

| File | What |
|---|---|
| `chesster-run5d.chnet` | the evaluation net (3.2 MB), the one built into the engine |
| `chesster-1.0.0-windows-x86-64-v3.exe` | engine for Windows with AVX2, net built in |
| `chesster-1.0.0-linux-x86-64` | engine for Linux, any 64-bit x86 CPU (uses AVX2 when present), net built in |
| `chesster-report.pdf` | the technical report (6 pages): methods, results and how changes were tested |

The source, builds for other systems, the training code and the report's LaTeX source are on
[GitHub](https://github.com/JoshChomps/chesster-engine-public).

## The net

- Shape **768 → 1024 → 32 → 32 → 1**. The inputs are piece-square features from the side to move's view, and the
  output is a value read as a win-probability logit.
- The first layer has 16-bit integer weights and is updated incrementally as moves are made. The two hidden layers have
  ternary weights (−1, 0, +1, one scale per group of 64) and 8-bit activations.
- **Training data:** 40 million positions from the
  [Lichess evaluation database](https://huggingface.co/datasets/Lichess/chess-position-evaluations) (Stockfish
  evaluations, CC0). Only quiet positions were used (not in check, best move not a capture), with mate scores dropped.
- **Training:** 8 epochs in PyTorch on one T4 GPU, quantisation-aware for the ternary layers, value loss plus a small
  policy loss (weight 0.02).
- **Format:** `.chnet` (Chesster's own format, version 1). Load it with the engine (`--net` or the `EvalFile` UCI option).

## Strength

Games against Stockfish 19 at its `UCI_Elo` setting: 10 s + 0.1 s per move, one thread each, UHO openings with
colours reversed.

| Stockfish setting | Chesster's score | Games |
|---|---|---|
| `UCI_Elo` 2500 | 72.3% | 500 |
| `UCI_Elo` 2600 | 58.9% | 500 |
| `UCI_Elo` 2700 | 45.4% | 500 |

Later runs of the same engine scored 48.7–51.6% over the three settings together, so read the strength as about 2600 on this
scale. It is not a CCRL or FIDE rating. The [report](chesster-report.pdf) covers how each change was tested.

## Use

```
chesster                 # UCI engine; add it to any chess GUI
chesster bench           # 886815 nodes: the build signature
chesster --net other.chnet
```

One thread; no pondering; `stop` is not supported yet. x86 CPUs without AVX2 run about 6 times slower; Apple
silicon and other ARM CPUs also use this slower path (not measured there).

## License

AGPL-3.0-or-later. Anyone who runs a modified Chesster as a network service must offer its source to its users.
