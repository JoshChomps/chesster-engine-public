# How Chesster is tested

## The rule: games decide

Every change to the engine or the net was kept only if it won more games. Training scores and search depth don't count.

**The A/B gauntlet.** A candidate (A) and the current engine (B) each play the same Stockfish opponents with the same
openings, at the same time. They never play each other.

- **Opponents:** Stockfish 19, one thread, at `UCI_LimitStrength` with `UCI_Elo` 2500, 2600 and 2700.
- **Time control:** 10 seconds plus 0.1 seconds per move, one thread, 64 MB hash.
- **Openings:** the UHO Lichess book (`UHO_Lichess_4852_v1.epd`), random order from a fixed seed. Each opening is
  played with both colours.
- **Pairing:** every A game has a B twin with the same opponent, opening and colour. The test statistic is the mean
  difference of those pairs, which removes most of the luck of the openings. Its standard error treats the two games of
  a colour-reversed opening as one cluster (they share the opening, so they are not independent).
- **Decision, written down before the test:** adopt if A − B is above 1.87 standard errors. If it is positive but below
  that bound, run one declared extension of the same size and judge on all games by the same bound. Otherwise reject.
  The bound is 1.87 rather than 1.645 because the rule can look twice: 1.645 at both looks adopts a change with no real
  effect 7.9% of the time, 1.87 keeps that at 5%. (The tests below were judged at 1.645; each verdict is the same at 1.87.)
- **Size:** 1,300 to 3,000 game pairs per test.

Results from the shipped engine's own test:

| Change | A − B | Decision |
|---|---|---|
| Speed work (accumulator caching, AVX2 kernels): 2.5× nodes per second | +13.2 ± 1.6 points (about +92 Elo) | adopted |
| Static-exchange pruning plus singular extensions | +3.1 points (about +23 Elo) | adopted |
| Continuation history, three quiescence variants, a combined candidate | between −1.4 and +0.8 points | not adopted |

## Run it yourself

You need [fastchess](https://github.com/Disservin/fastchess), [Stockfish](https://stockfishchess.org/download/) and an
opening book (the UHO books are published by Stefan Pohl). Then, from the repository root, in a POSIX shell (Git Bash
works on Windows):

```
export FASTCHESS=/path/to/fastchess STOCKFISH=/path/to/stockfish BOOK=/path/to/UHO_Lichess_4852_v1.epd

# Chesster alone against the three levels (100 pairs each):
tools/gauntlet_ab.sh my_run 100

# A/B: a candidate engine or net against the default
A_EXE=path/to/candidate B_EXE=target/release/chesster tools/gauntlet_ab.sh my_ab 250
```

Games and logs go to `results/NAME/`. `python tools/gauntlet_ab.py results/NAME` prints the scores per level and, for an
A/B run, the paired difference and the decision. `python tools/loss_report.py results/NAME/A/games.pgn` finds the
costliest move in each lost game, judged by the opponent's evaluation, and sorts it by phase and cause.

## Engine checks

- `chesster perft-suite`: move generation matches the published perft counts.
- `chesster bench`: 886815 nodes at depth 9. A change that alters the search changes this number.
- `cargo test --release`: unit tests of move generation, net inference and search.
- `python training/tests/test_rust_net.py`: the Rust net matches PyTorch on the same positions.

## What the numbers are and are not

`UCI_Elo` is Stockfish's own strength setting. It limits Stockfish's strength (it sometimes picks weaker moves on
purpose), but each move still comes from Stockfish's full search and evaluation. A score of 50% against a setting means
Chesster plays about that strong on that scale. This is not a CCRL or FIDE rating. Those lists rate engines against
other engines at their full strength and under their own conditions. Chesster has not been rated there yet.
