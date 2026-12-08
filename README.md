# Chesster

Chesster is a UCI chess engine written in Rust. It pairs a small neural-network evaluation (NNUE-style, with ternary
hidden layers) with an alpha-beta search. It plays at **about 2600 against Stockfish 19**, measured against Stockfish
at its `UCI_Elo` strength setting.

Play it in the browser on [Hugging Face](https://huggingface.co/spaces/JoshChomps/chesster-play). The net and builds are also on the [model page](https://huggingface.co/JoshChomps/chesster).

The net is built into the executable, so one file is all you need. Load it in any UCI chess GUI (Cute Chess, Arena,
Banksia, En Croissant, ...) or a match runner (fastchess, cutechess-cli).

## Download

Prebuilt engines are on the [Releases](../../releases) page. Pick the file for your system:

| File | For |
|---|---|
| `chesster-1.0.0-windows-x86-64-v3.exe` | Windows, most PCs from 2015 on (AVX2) |
| `chesster-1.0.0-windows-x86-64.exe` | Windows, any 64-bit PC (use this one if the v3 file won't start) |
| `chesster-1.0.0-linux-x86-64-v3` | Linux, AVX2 |
| `chesster-1.0.0-linux-x86-64` | Linux, any 64-bit x86 CPU |
| `chesster-1.0.0-macos-aarch64` | macOS on Apple silicon (slower, see below) |
| `chesster-1.0.0-macos-x86-64` | macOS on Intel |

On Linux and macOS, make the file executable first: `chmod +x chesster-*`.

The net runs fastest with AVX2. Without it (Apple silicon, ARM, x86 CPUs from before about 2013) the engine uses plain
code that is about 6 times slower. It plays the same moves at the same depth, but reaches less depth in the same time, so
it plays weaker there.

## Build from source

You need [Rust](https://rustup.rs) (stable). From the repository root:

```
cargo build --release
```

The engine is `target/release/chesster` (`chesster.exe` on Windows). This build runs on any CPU of its type and picks AVX2
at run time when the CPU has it. For a build tuned to your own CPU (a few percent faster):

```
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Check the build:

```
target/release/chesster bench        # fixed-depth search of 10 positions; prints "<nodes> nodes <speed> nps"
target/release/chesster perft-suite  # move generation against the published perft table
```

On every build, `bench` must print **886815 nodes** (depth 9, the default). The same count means the same search, whatever
the CPU or compiler settings.

## Using it

Chesster speaks UCI. Add the executable to your GUI as a UCI engine. Options:

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 64 | transposition table size in MB |
| `EvalFile` | `<default>` | a different `.chnet` net file; `<default>` is the net built into the executable |

From the command line: `chesster --net my.chnet --hash 256` sets the same options.

Current limits:
- **One thread.** There is no multi-threaded search yet.
- **No `stop` and no pondering.** The engine searches until its time is up and ignores `stop`. `go infinite` thinks for
  5 seconds. Use timed searches in analysis GUIs.
- **No endgame tablebases.**

## Strength

All figures come from games against Stockfish 19 at its `UCI_Elo` setting: 10 seconds plus 0.1 seconds per move, one
thread each, openings from the UHO book, colours reversed for every opening.

| Stockfish setting | Chesster's score | Games |
|---|---|---|
| `UCI_Elo` 2500 | 72.3% | 1,000 |
| `UCI_Elo` 2600 | 58.9% | 1,000 |
| `UCI_Elo` 2700 | 45.4% | 1,000 |

Later runs of the same engine on the same PC scored 48.7–51.6% over the three settings together, so read the strength as
**about 2600** on this scale. This is not a CCRL or FIDE rating: those scales differ, and Chesster has not been rated on
them yet. See [docs/TESTING.md](docs/TESTING.md) for how the tests were run.

## How it works

- **Evaluation:** a 768 → 1024 → 32 → 32 → 1 network. The first layer reads which piece stands on which square and is
  updated incrementally as moves are made (16-bit integers). The two small hidden layers use ternary weights (−1, 0 or +1
  with a scale per group of 64), computed with AVX2 when the CPU has it. The net file is 3.2 MB.
- **Search:** principal variation search with iterative deepening and aspiration windows, a transposition table, null-move
  pruning, late-move reductions, reverse futility and futility pruning, static-exchange pruning, singular extensions, check
  extensions, killer and history move ordering, and a quiescence search.
- **Training:** the net learned from 40 million positions evaluated by Stockfish on Lichess, in PyTorch. The training code
  is in [training/](training/).

More detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) and [docs/TRAINING.md](docs/TRAINING.md).

## Repository layout

| Path | What |
|---|---|
| `src/` | the engine (Rust): move generation, net inference, search, UCI |
| `nets/` | the net built into the engine |
| `training/` | Python training code: datasets, trainer, export to `.chnet`, tests |
| `tools/` | match scripts used to test the engine against Stockfish |
| `docs/` | how the engine works, how to train a net, how it was tested |

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE). In short: you may use, change and share Chesster, but changed versions you share, or run as a service for others, must stay open under the same licence.
