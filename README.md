# Chesster: A Ternary-Weight Neural Chess Engine

**Author:** Josh ([@JoshChomps](https://github.com/JoshChomps)) · **CMPE 401 · Self-defined Project** · Rust 2021 (engine) ·
Python 3.12 + PyTorch (training) · AGPL-3.0 · [Technical report (PDF)](paper/main.pdf)

Chesster is a UCI chess engine written from scratch in Rust. A small NNUE-style network evaluates positions, with
ternary {−1, 0, +1} weights in its hidden layers, and an alpha-beta search picks the moves. It was trained on 40 million
public Stockfish evaluations and runs on **one laptop CPU thread at about 440k positions per second**. It plays at
**about 2600 on Stockfish 19's `UCI_Elo` scale** (range 2590–2665), up from about 1610 for the first Rust engine.

The project asks three questions:

- **Q1.** Can a network with ternary hidden layers, trained on public data, drive a from-scratch engine to master-level
  play on one CPU thread?
- **Q2.** Which levers actually move playing strength: data filtering, data scale, network shape, raw speed, or search
  heuristics?
- **Q3.** How should a change be judged when the cheap signals (training loss, offline benchmarks, self-play matches)
  disagree with each other?

| Step | What changed | Strength (`UCI_Elo` scale, 10+0.1) |
| :--- | :--- | :---: |
| First Rust engine (run3a) | 1024-wide net, basic alpha-beta | ≈ 1610 |
| Quiet-position data (Q3) | Train only on positions the engine evaluates at its leaves | 1880–2080 |
| Wide first layer, 40M positions (run5d) | 1024 → 32 → 32 shape, 10× the data, mate scores dropped | 2340–2400 |
| + six search changes | Futility, time management, quiescence SEE, reverse futility, aspiration windows, history penalties | 2500–2580 |
| **2.5× faster engine (s10, v1.0.0)** | **Lazy accumulator, Finny cache, AVX2 kernels, allocation-free search** | **2590–2665** |

![Estimated strength after each major step](docs/figures/strength_progression.png)

*Each step was measured in a separate test against Stockfish 19 at fixed `UCI_Elo` levels, one thread each, 10 s + 0.1 s
per move. Ranges show the spread of estimates across tests, so read the line as a trend. `UCI_Elo` is Stockfish's own
strength limiter, not a CCRL or FIDE rating (see [Limitations](#limitations-and-future-work)).*

### The engine at work

A game from the test that adopted the final engine: Chesster (White) against Stockfish 19 at `UCI_Elo` 2700, 10 s +
0.1 s per move. Games in these tests start from the UHO opening book, whose positions are unbalanced on purpose so that
fewer games end in draws; here White starts about one pawn ahead.

A full-strength Stockfish 19 analysis after the game (depth 24) shows where it was won. The weakened Stockfish lost about
two pawns with each of 9... Bb6 and 13... Nh6, and White was about six pawns up by move 15; Chesster's own worst moves,
12. Nd5 and 16. Rc1, gave back about 1.3 and 1.5. From there Chesster converted, playing the analysis's first choice on
23 of its 29 moves. **23. Nxf6** takes a pawn and opens the f-file onto the black queen, and after 23... Rxh4
24. Nxd7+ Nxd7 25. Rxf7+ Kxf7 the black king has lost its cover. White has a forced mate from 30. Qxd7+; Chesster first
reports it at move 34 and mates on move 36. Chesster's own scores run below the analysis but rise with it.

![Chesster against Stockfish UCI_Elo 2700: the key move, Chesster's evaluation against a full-strength analysis, and the final mate](docs/figures/showcase_game.png)

Chesster's search on the position before 23. Nxf6 (release build, `go movetime 2500`). It settles on the sacrifice from
depth 3 on (`d5f6`, scores in centipawns for White; node counts are the same on every machine):

```
position fen r4k2/bb1p1q1p/p2P1p1p/1p1Nn2r/1P2P2N/3B4/P5PP/2RQ1R1K w - - 0 23
go movetime 2500
info depth 1 score cp 676 nodes 116 pv h4f5
info depth 2 score cp 523 nodes 414 pv f1f6
info depth 3 score cp 601 nodes 923 pv d5f6
info depth 4 score cp 601 nodes 1721 pv d5f6
info depth 5 score cp 558 nodes 4354 pv d5f6
info depth 6 score cp 443 nodes 11554 pv d5f6
info depth 7 score cp 676 nodes 18047 pv d5f6
info depth 8 score cp 809 nodes 46264 pv d5f6
bestmove d5f6
```

Try it yourself: download an executable from [Releases](../../releases) and load it in any chess GUI.

---

## Key Findings

1. **A ternary-hidden network reaches master-level play on one thread (Q1).** The shipped 768 → 1024 → 32 → 32 → 1
   net is 3.2 MB, and its ternary hidden layers cost 0.7–3.9% in centipawn error against a full-precision twin. At
   1024 width the ternary kernel is 2.7× faster than the float one because it moves fewer bytes.
2. **Data filtering mattered more than data size (Q2).** Training only on *quiet* positions (not in check, best move
   not a capture) gained **+227 Elo** at equal data and compute. Dropping mate-scored positions helped both times it was
   tried.
3. **Speed is part of the evaluation (Q2).** Wider hidden layers (1024 → 512 → 256) scored better offline but ran 6×
   slower, searched about two plies less, and lost games. A wide first layer, which is updated incrementally and so is
   nearly free, with tiny later layers won by +203 Elo.
4. **The largest single gain came from speed, not a new heuristic (Q2).** A 2.5× speed-up gained **+92 Elo**, cutting
   decisive errors from 30.3 to 21.9 per 100 games, more than any search feature tested.
5. **Three cheap signals mis-ranked candidates (Q3).** Validation loss favoured weaker nets twice; a fixed-depth offline
   benchmark rewarded slow nets that lost timed games; and self-play SPRT overstated search gains. One batch of search
   changes measured +377 Elo against itself but +147 against outside opponents, and one change that passed its SPRT
   gained nothing.
6. **A paired external gauntlet makes reliable decisions (Q3).** Candidate and control play the same Stockfish
   opponents from the same openings at the same time, and a pass rule is written down before the first game. This
   resolves about ±1.5 score points per test. Two of seven tested changes passed.

## Contents

- [Project Deliverables](#project-deliverables)
- [Objective and Approach](#objective-and-approach)
- [Quickstart](#quickstart)
- [Methods](#methods)
- [Results](#results)
- [Verification and Reproducibility](#verification-and-reproducibility)
- [Limitations and Future Work](#limitations-and-future-work)
- [Repository Layout](#repository-layout)
- [References](#references)
- [AI Disclosure](#ai-disclosure)

## Project Deliverables

| Deliverable | Where |
| :--- | :--- |
| Technical report (6 pages, double-column IEEE format: Introduction, Related Work, Methods, Results, Discussion, Conclusion) | [`paper/main.pdf`](paper/main.pdf), with its LaTeX source and figure script in [`paper/`](paper/); this README follows the same structure |
| Code and project repository | This repository: engine ([`src/`](src/)), training ([`training/`](training/)), test tools ([`tools/`](tools/)), CI ([`.github/workflows/`](.github/workflows/)) |
| Trained model | [`nets/chesster-run5d.chnet`](nets/chesster-run5d.chnet), also built into every executable; recipe in [Train a net](#4-train-a-net) |
| Experimental results | [Results](#results); figures regenerated by [`docs/figures/make_readme_figures.py`](docs/figures/make_readme_figures.py) |

---

## Objective and Approach

**Objective.** Build a chess engine whose evaluation is a learned network cheap enough to run inside an alpha-beta
search on one CPU thread, then find out which changes actually make it stronger, measured in games.

**Approach.** The project is a loop: train a net in PyTorch with quantization in the loop, export it to a compact
binary format, load it in the Rust engine, and judge it in games. Offline metrics and self-play matches are used only
to filter candidates. A change is adopted only when a paired gauntlet against fixed outside opponents says so, under a
rule written down before the first game.

```mermaid
flowchart LR
    A["Lichess evaluations<br/>40M positions, depth ≥ 20"] --> B["Quiet filter,<br/>drop mates"]
    B --> C["PyTorch training<br/>ternary hidden layers (STE)"]
    C --> D["Export<br/>.chnet"]
    D --> E["Rust engine<br/>bitboards · int32 accumulator<br/>AVX2 ternary kernels · alpha-beta"]
    D --> H["Offline harness<br/>puzzles, agreement, wp loss<br/>(filter only)"]
    E --> G["Paired A/B gauntlet<br/>vs Stockfish 19 at UCI_Elo 2500/2600/2700<br/>(decides adoption)"]
    G --> X["Error diagnostics<br/>cause, phase, depth"]
    X -. "adopt / reject, next change" .-> C
```

**Hardware.** All games ran on one laptop: Intel Core i7-12650H (10 cores), 16 GB RAM, one thread per engine. Nets
were trained on a single Google Colab T4 GPU.

---

## Quickstart

### 1. Download

Prebuilt engines (net included, one file) are on the [Releases](../../releases) page:

| File | For |
|---|---|
| `chesster-1.0.0-windows-x86-64-v3.exe` | Windows, most PCs from 2015 on (AVX2) |
| `chesster-1.0.0-windows-x86-64.exe` | Windows, any 64-bit PC (use this one if the v3 file won't start) |
| `chesster-1.0.0-linux-x86-64-v3` | Linux, AVX2 |
| `chesster-1.0.0-linux-x86-64` | Linux, any 64-bit x86 CPU |
| `chesster-1.0.0-macos-aarch64` | macOS on Apple silicon (slower, see [Limitations](#limitations-and-future-work)) |
| `chesster-1.0.0-macos-x86-64` | macOS on Intel |

On Linux and macOS, make the file executable first: `chmod +x chesster-*`. The net and builds are also on the
[Hugging Face model page](https://huggingface.co/JoshChomps/chesster).

### 2. Build from source

You need [Rust](https://rustup.rs) (stable). From the repository root:

```
cargo build --release
```

The engine is `target/release/chesster` (`chesster.exe` on Windows). This build runs on any CPU of its type and picks
AVX2 at run time when the CPU has it. For a build tuned to your own CPU (a few percent faster):

```
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### 3. Check and play

```
target/release/chesster bench        # fixed-depth search of 10 positions; prints "<nodes> nodes <speed> nps"
target/release/chesster perft-suite  # move generation against the published perft table
cargo test --release                 # unit tests: move generation, net inference, search
```

On every build, `bench` must print **886815 nodes** (depth 9). The same count means the same search, whatever the CPU
or compiler settings.

Chesster speaks UCI: add the executable to any UCI chess GUI (Cute Chess, Arena, Banksia, En Croissant, ...) or match
runner (fastchess, cutechess-cli).

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 64 | transposition table size in MB (1–4096) |
| `EvalFile` | `<default>` | a different `.chnet` net file; `<default>` is the net built into the executable |

From the command line, `chesster --net my.chnet --hash 256` sets the same options.

### 4. Train a net

The training code is Python 3.10+ and PyTorch ([`docs/TRAINING.md`](docs/TRAINING.md) has the full guide). The recipe
for the shipped net:

```
cd training
pip install -r requirements.txt
python -m chesster.build_data --n 40000000 --out data/lichess_40m.pt --keep-mates --jobs 20 --procs 4
python -m chesster.train --source lichess --n 40000000 --cache data/lichess_40m.pt \
    --hidden 1024 32 32 --variants ternary-hidden --epochs 8 --bs 2048 --lr 0.002 --pw 0.02 --seed 0 \
    --quiet --no-mates --out-dir out/mynet
python -m chesster.export out/mynet/ternary-hidden.pt mynet.chnet
```

`build_data` downloads and filters the [Lichess evaluation database](https://huggingface.co/datasets/Lichess/chess-position-evaluations)
(CC0) and resumes if interrupted. Training runs 8 epochs on one T4 GPU and resumes from its last checkpoint.

### 5. Judge it in games

You need [fastchess](https://github.com/Disservin/fastchess), [Stockfish](https://stockfishchess.org/download/) and a
UHO opening book. From a POSIX shell (Git Bash works on Windows):

```
export FASTCHESS=/path/to/fastchess STOCKFISH=/path/to/stockfish BOOK=/path/to/UHO_Lichess_4852_v1.epd
A_NET=training/mynet.chnet B_EXE=target/release/chesster tools/gauntlet_ab.sh mynet_vs_default 250
python tools/gauntlet_ab.py results/mynet_vs_default              # paired difference and the decision
python tools/loss_report.py results/mynet_vs_default/A/games.pgn  # costliest move of each lost game, by cause
```

See [`docs/TESTING.md`](docs/TESTING.md) for the full protocol.

---

## Methods

### Network and quantization

| Layer | Shape | Weights | Notes |
| :--- | :--- | :--- | :--- |
| Input | 768 | — | One bit per (piece type, colour, square), from the side to move's view; about 30 active |
| First layer (accumulator) | 768 → 1024 | int16, one global scale | Updated incrementally as moves are made; int32 sums, exact |
| Hidden 1 | 1024 → 32 | **ternary** {−1, 0, +1}, scale per group of 64 | 8-bit activations (absmax), AVX2 kernels |
| Hidden 2 | 32 → 32 | **ternary** | ReLU after every hidden layer |
| Value head | 32 → 1 | higher precision | Output is a win-probability logit |

**Incremental first layer.** A move changes only a few input features, so instead of a full matrix product the engine
adds and subtracts one to three weight columns:

$$a' = a - \sum_{f \in R} W_1[:, f] + \sum_{f \in A} W_1[:, f]$$

Because the arithmetic is integer, the incremental result equals a from-scratch computation exactly (zero drift over
171k plies of random games). The engine also delays the update until a node is actually evaluated, and caches
accumulators (a "Finny" cache).

**Ternary hidden layers** follow BitNet b1.58: for each group *g* of up to 64 input weights of an output unit,
γ<sub>g</sub> = mean |w| and w̃ = γ<sub>g</sub> · clip(round(w / γ<sub>g</sub>), −1, 1). Training uses w̃ in the forward
pass and a straight-through estimator to update full-precision shadow weights.

**Objective.** With *c* the Stockfish evaluation in centipawns (clipped to ±1500) and *v* the network's output, the
target is a win probability *y* = σ(*c*/400):

$$\mathcal{L} = (\sigma(v) - y)^2 + \lambda \, \mathrm{CE}(\pi, m^\star), \qquad \lambda = 0.02$$

An auxiliary 4096-way move (policy) head, trained on Stockfish's best move *m\**, acts as a regularizer; the engine
does not use it at play time.

### Training data

Positions come from the [Lichess evaluation database](https://huggingface.co/datasets/Lichess/chess-position-evaluations):
positions analysed by Stockfish at depth 20 or more, released under CC0. 40M training positions plus 4M for validation.

- The **quiet filter** keeps positions not in check whose best move is not a capture: the positions the engine
  evaluates at the leaves of its quiescence search. About 69% of positions are quiet.
- **Mate-scored positions are dropped**: they would need a fixed ±2000 cp label beyond the ±1500 clip, which distorts
  the value scale.

The shipped net (run5d) was trained for 8 epochs, batch 2048, learning rate 2×10⁻³, on one T4 GPU.

### Search

About 3,400 lines of Rust with no dependencies, built on 64-bit bitboards. The move generator reproduces every published
perft count. The search is iterative-deepening principal variation search with:

- a transposition table and aspiration windows;
- null-move pruning, late-move reductions, reverse futility pruning, futility and late-move pruning of quiet moves;
- static-exchange (SEE) pruning of losing captures, also in quiescence, with delta pruning;
- singular extensions with multi-cut, and check extensions;
- move ordering by hash move, captures by most valuable victim, killers, and history with penalties;
- time allocation of about 1/30 of the clock plus most of the increment.

Every feature can be turned off from the command line, so an ablation is a matter of flags. More detail:
[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

### Evaluation protocol

| Stage | Test | Role |
| :--- | :--- | :--- |
| Offline harness | 1,000 Lichess puzzles in five rating bands; 1,000 positions from Chesster's own games labelled by Stockfish at depth 16 (best-move agreement, win-probability loss) | Filter |
| Self-play SPRT | Candidate against the engine without the change; fastchess, UHO book, H₀: 0 Elo, H₁: 10 Elo, α = β = 0.05 | Filter |
| **Paired external gauntlet** | Candidate A and control B play Stockfish 19 at `UCI_Elo` 2500/2600/2700 at the same time, from the same openings, never against each other | **Decision** |
| Error diagnostics | For each game not won, the move with the largest drop in win probability, classified by cause | Explanation |

**Paired gauntlet.** Game *k* of A is paired with the game of B that has the same opponent, opening and colour. The
statistic is the mean paired difference *D* = mean(*s*<sub>A,k</sub> − *s*<sub>B,k</sub>), with its standard error
clustered by colour-reversed opening pair. The rule is fixed before the first game: adopt if *D* > 1.87 SE; if
0 < *D* ≤ 1.87 SE, run one declared extension of the same size and judge on all games; otherwise reject. (1.87 rather
than 1.645 keeps the false-adopt rate of the two-look rule at 5%; every verdict below is the same at either bound.)
With 1,500 pairs, SE ≈ 1.5 points, so effects of about +3 points (about +20 Elo) can be detected. Running A and B at
the same time means both see the same machine load.

**Error diagnostics.** A drop of 0.20 or more in win probability (by the opponent's own evaluation) is a *decisive
error*. It is a **blind spot** if Chesster's own evaluation still gave it at least 50% while the opponent's gave it under
35%; **already worse** if the opponent's evaluation before the move was under 40%; otherwise **saw it, too shallow**.

---

## Results

### Offline metrics mis-rank networks

![Validation loss and fixed-depth benchmarks against game results](docs/figures/offline_metrics_misrank.png)

**(a) Data ladder.** Four 256 → 128 → 64 nets trained with the same compute on 250k, 1M or 4M positions, or 4M *quiet*
positions, ranked by a 180-game round robin:

| Net | Data | Val. MSE ↓ | Puzzles ↑ | wp loss ↓ | Elo (games) |
| :--- | :--- | :---: | :---: | :---: | ---: |
| N1 | 250k | 0.0205 | 60.5% | 3.54 | 0 |
| N2 | 1M | 0.0158 | 71.5% | 2.62 | +568 |
| N3 | 4M | **0.0150** | 74.1% | 2.08 | +647 |
| Q3 | 4M quiet | 0.0166 | **76.0%** | **1.62** | **+874** |

*Elo relative to N1 by maximum likelihood over 6 pairings × 30 games at 10+0.1 (±95–244). Val. MSE is on win
probability; wp loss is in percentage points per move.*

Validation loss prefers N3, yet Q3 is the strongest net by +227 ± 150 Elo. The two metrics computed *through the
engine* (best-move agreement and win-probability loss) order all six nets of that period consistently with the games,
so from then on trainer metrics were treated as diagnostics only.

**(b) Network shape.** At a fixed search depth of 4, the harness ranked wide 1024 → 512 → 256 nets above Q3 (puzzles
81.8% against 76.0%). In timed games they lost to it:

| Net | Shape (data) | Speed | Score vs Q3 | Elo |
| :--- | :--- | ---: | :---: | ---: |
| run4a | 1024-512-256 (40M) | 29k nodes/s | 15.5/60 | −183 |
| run4b | 1024-512-256, no mates | 29k nodes/s | 25/60 | −58 |
| run4d | 256-128-64 (40M) | 179k nodes/s | 31/60 | +12 |
| run5c | 256-128-64, 12 epochs | 179k nodes/s | 80.5/120 | +124 |
| **run5d** | **1024-32-32, no mates** | **146k nodes/s** | **91.5/120** | **+203** |

*All quiet-filtered, 10+0.1, one thread. 95% ranges about ±90 Elo for 60 games and ±65 for 120. Speeds measured with
the engine of that time.*

A 1024 → 512 → 256 net evaluates about 6× slower, so in a timed game it searches about two plies less. Switching the
harness to 0.3 s per move restored the true game ranking. Keeping the incrementally updated first layer wide and
shrinking the dense layers to 32 units gave run5d, the shipped net.

**Ternary against full precision.** On 8M positions, ternary hidden layers came within 0.7–3.9% of a full-precision
twin on centipawn error and within 1–3 points on move matching. Making *every* layer ternary cost 9–11%, so the first
layer stays 16-bit. A fully ternary 1024-32-32 net packs to 714 KB against 3,612 KB, a size gain left for larger-data
training.

### Self-play overstates search gains

![The same changes measured by self-play SPRT and against Stockfish](docs/figures/selfplay_vs_external.png)

| Feature (switched on) | Self-play Elo ± 95% | Games | SPRT |
| :--- | ---: | ---: | :--- |
| Time management (soft limit) | +116.6 ± 34.9 | 306 | pass |
| Futility / late-move pruning | +108.5 ± 33.9 | 334 | pass |
| Aspiration windows | +45.1 ± 21.1 | 760 | pass |
| Quiescence SEE + delta | +42.3 ± 20.0 | 792 | pass |
| History with penalties | +41.3 ± 19.7 | 794 | pass |
| Reverse futility pruning | +30.9 ± 20.9 | 800 | cap ¹ |
| Singular extensions | +21.5 ± 13.7 | 1,728 | pass |
| SEE pruning of captures | +19.4 ± 12.7 | 1,920 | pass |
| Continuation history | +18.6 ± 12.2 | 1,926 | pass ² |
| SEE capture ordering | +16.2 ± 11.3 | 2,386 | pass ³ |
| Internal iterative reduction | −1.3 ± 20.4 | 800 | cap |
| Improving-flag pruning | −2.6 ± 20.0 | 800 | cap |
| Static-eval correction history | −2.6 ± 20.3 | 800 | cap |

*H₀: 0, H₁: 10 Elo, α = β = 0.05, 10+0.1. "cap": game cap reached without a decision. ¹ Passed when added to the other
four (+109.3 ± 32.3). ² Rejected by the paired gauntlet. ³ Kept off: it prunes sacrifices a separate test set relies on.*

Five of the first batch combined measured **+377 ± 68 Elo** against the old search in self-play. Against Stockfish
(900 games at four levels) the same change gained +20.3 score points, about **+147 Elo**: large, but under half the
self-play figure. Continuation history passed its SPRT at +18.6 Elo and then measured −0.51 ± 1.51 points in the
paired gauntlet. Self-play rewards whatever exploits the engine's own weaknesses; a change that beats the old version in
the old version's blind spots need not beat anyone else.

Machine load also biases absolute results: two gauntlets of nearly the same engine differed by 12–17 points, the main
difference being nine games at once instead of six. That is why A and B now always run at the same time.

### Paired gauntlet results

![All paired A/B gauntlets against Stockfish UCI_Elo 2500/2600/2700](docs/figures/paired_gauntlets.png)

*Gold: adopted under the pre-declared rule. 1,309–3,004 pairs per test. A score point converts to roughly 7 Elo near a
50% score.*

| Change | A − B (points per 100 pairs) | Pairs | Decision |
| :--- | :---: | ---: | :--- |
| s10 speed work: lazy accumulator, Finny cache, AVX2 kernels, allocation-free search | **+13.20 ± 1.56** (≈ +92 Elo) | 1,500 | adopted |
| SEE pruning + singular extensions | **+3.13 ± 1.53** (≈ +23 Elo) | 1,500 | adopted |
| Quiescence evasions | +0.80 ± 1.10 | 3,004 | rejected |
| Quiescence move count | −0.10 ± 1.61 | 1,500 | rejected |
| Continuation history | −0.51 ± 1.51 | 1,677 | rejected |
| Combined candidate (s11) | −1.23 ± 1.60 | 1,500 | rejected |
| Stand-pat damping | −1.38 ± 1.71 | 1,309 | rejected |

*± is one standard error.*

The s10 speed work raised throughput from 86–96k to 209–244k nodes/s under test load (438–444k on an idle machine).
Rejected switches stay in the code, off by default, to be re-tested when the network changes: a heuristic that fails
with a weak evaluation can pay off with a stronger one.

### Why the speed-up won: error breakdown

![Score per level and decisive errors by cause, before and after the speed-up](docs/figures/speedup_error_profile.png)

| | Before (s8) | After (s10) | Change |
| :--- | :---: | :---: | :---: |
| Score vs 2500 / 2600 / 2700 | 57.2 / 43.7 / 36.1% | **72.3 / 58.9 / 45.4%** | +15.1 / +15.2 / +9.3 |
| Decisive errors per 100 games | 30.3 | **21.9** | −28% |
| — blind spots | 14.4 | 10.3 | −28.5% |
| — saw it, too shallow | 11.5 | 8.4 | −27.0% |
| — already worse | 3.9 | 2.3 | −41.0% |
| Rook-ending errors per 1,000 moves | 2.4 | 1.0 | −58% |
| Mean search depth (plies) | 7.5 | 8.4 | +0.9 |

About one extra ply of search reduced every kind of error and gained more than any single search heuristic.

### Answers to the questions

- **Q1:** Yes. A 3.2 MB ternary-hidden net with a from-scratch search reaches about 2600 on Stockfish's `UCI_Elo`
  scale on one thread.
- **Q2:** Quiet-position filtering (+227 Elo at equal data), a wide-first-layer shape trained on 10× the data without
  mates (+203 Elo over Q3), and a 2.5× speed-up (+92 Elo). Beyond standard alpha-beta pruning, extra search
  heuristics added little.
- **Q3:** Validation loss, fixed-depth benchmarks and self-play SPRT each mis-ranked candidates at least once. The
  paired external gauntlet with a pre-declared rule gave consistent decisions at about ±1.5 points resolution.

---

## Verification and Reproducibility

| Check | How | Result |
| :--- | :--- | :--- |
| Chess rules | `chesster perft-suite`: published perft counts, including castling, en passant and promotions | All match |
| Search signature | `chesster bench`: fixed-depth search of 10 positions at depth 9 | 886,815 nodes on every build and platform |
| Rust–PyTorch parity | [`training/tests/test_rust_net.py`](training/tests/test_rust_net.py): same positions through both, random and trained nets | Max difference < 2.3×10⁻³ logit, mean ≈ 10⁻⁶ |
| Accumulator exactness | Incremental against from-scratch accumulators along random games | Zero drift over 171k plies |
| SIMD against scalar | Unit test of the AVX2 ternary kernels against the scalar code; `bench` on the no-AVX2 path | Same integer sums; the same 886,815 nodes |
| Unit tests | `cargo test --release`; `pytest training/tests` | All pass |
| Continuous integration | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs build, tests, perft and the bench signature on Linux, Windows and macOS | Every push |
| Release builds | [`.github/workflows/release.yml`](.github/workflows/release.yml) builds six executables, net included | v1.0.0 |

Every match in this README was played with fastchess from a fixed opening seed. The raw game files are not in this
repository; the per-test numbers above are the ones in the report. The figures are regenerated with
`python docs/figures/make_readme_figures.py` (needs `matplotlib` and `chess`).

---

## Limitations and Future Work

- **`UCI_Elo` is not a rating list.** It is Stockfish's own strength limiter: every move comes from Stockfish's full
  search, but it sometimes picks a weaker move on purpose. A 50% score places Chesster near that setting on that scale
  at 10+0.1. It is not a CCRL or FIDE rating, and the scale is compressed at this time control (run5d's estimate rose
  +435 over Q3 while the two scored +203 head to head).
- **Measurement noise.** The 2590–2665 spread across runs of the same binary is larger than any single run's standard
  error. Machine load is the likely cause (it moved results by 12–17 points) but has not been isolated. Paired tests
  are robust to it; absolute strength figures are not.
- **Threats to validity.** One machine, one opening book and one opponent family. Three levels, colour-reversed openings
  and error diagnostics reduce opponent-specific bias but cannot remove it. The early tables have wide intervals.
- **Engine limits.** One thread; no `stop` or pondering (the engine searches until its time is up, and `go infinite`
  thinks for 5 seconds); no endgame tablebases. CPUs without AVX2, including Apple silicon, run the scalar path, about
  6× slower on x86 (ARM not measured): same moves at the same depth, but less depth in the same time.
- **Future work.** Training on about a billion positions, self-play data generation, using the policy head for move
  ordering, multi-threaded search, tablebases, ARM SIMD kernels, and a CCRL 40/15 rating against fixed-strength engines.

## Repository Layout

| Path | What |
|---|---|
| [`src/`](src/) | The engine (Rust): move generation (`position.rs`, `attacks.rs`), net inference (`net.rs`), search (`search.rs`), UCI (`uci.rs`) |
| [`nets/`](nets/) | The net built into the engine (`chesster-run5d.chnet`, 3.2 MB) |
| [`training/`](training/) | Python training code: datasets, quiet filter, ternary layers (`bitlinear.py`), trainer, export to `.chnet`, offline harness, tests |
| [`training/binpack-dump/`](training/binpack-dump/) | Rust tool that turns Stockfish `.binpack` files into memory-mapped training shards |
| [`tools/`](tools/) | Match scripts: paired A/B gauntlet against Stockfish, decision rule, loss diagnostics |
| [`docs/`](docs/) | [How it works](docs/HOW_IT_WORKS.md), [training](docs/TRAINING.md), [testing](docs/TESTING.md), [release notes](docs/RELEASE_NOTES.md), README figures |
| [`paper/`](paper/) | The technical report: [`main.pdf`](paper/main.pdf), LaTeX source, references and the script that draws its figures |
| [`hf/`](hf/) | Hugging Face model card, and a browser demo app (Gradio; not hosted yet) |
| [`.github/workflows/`](.github/workflows/) | CI on three platforms; release builds |

## References

- C. E. Shannon, "Programming a Computer for Playing Chess," *Philosophical Magazine*, 1950.
- D. E. Knuth, R. W. Moore, "An Analysis of Alpha-Beta Pruning," *Artificial Intelligence*, 1975.
- Y. Nasu, "Efficiently Updatable Neural-Network-Based Evaluation Functions for Computer Shogi," 2018.
- D. Silver et al., "A General Reinforcement Learning Algorithm that Masters Chess, Shogi, and Go through Self-Play,"
  *Science*, 2018.
- A. Ruoss et al., "Grandmaster-Level Chess Without Search," 2024.
- S. Ma et al., "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits" (BitNet b1.58), 2024.
- F. Li, B. Zhang, B. Liu, "Ternary Weight Networks," 2016.
- Y. Bengio, N. Léonard, A. Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional
  Computation," 2013.
- A. Wald, "Sequential Tests of Statistical Hypotheses," *Annals of Mathematical Statistics*, 1945.
- [Stockfish](https://stockfishchess.org), [Leela Chess Zero](https://lczero.org),
  [fastchess](https://github.com/Disservin/fastchess), [Lichess evaluation database](https://huggingface.co/datasets/Lichess/chess-position-evaluations),
  [CCRL](https://computerchess.org.uk/ccrl/).

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE). In short: you may use, change and share Chesster, but changed versions you
share, or run as a service for others, must stay open under the same licence.

---

## AI Disclosure

AI tools were used to verify results and analysis, to help develop some of the code, and to proofread and edit this
README and the documentation in `docs/`.
