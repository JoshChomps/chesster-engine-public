Chesster 1.0.0: the first public release.

- About 2600 against Stockfish 19 at its `UCI_Elo` setting (10 s + 0.1 s per move, one thread). See docs/TESTING.md.
- The net is built into the executable: one file, no setup. `EvalFile` loads a different `.chnet` net.
- Pick the `-v3` file if your CPU has AVX2 (most PCs from 2015 on). The plain `x86-64` file runs on any 64-bit x86 CPU
  and still uses AVX2 when it finds it.
- Apple silicon and other CPUs without AVX2 run the plain code path, which is several times slower. They play the same
  moves at the same depth, but reach less depth in the same time.
- One thread; no pondering; `stop` is not supported yet.
- Bench: 886815 nodes (`chesster bench`).
- A malformed `position fen` (no king, a pawn on the first or last rank, the side not to move in check, bad fields) is
  reported with `info string` and `go` answers `bestmove 0000`; it no longer crashes the engine.

Known issues, kept so that this build is exactly the one that was measured; fixed in the development engine and due in the
next release once games confirm it:
- Mate scores are never taken from the hash table (they are stored without adjusting for distance from the root, so the
  search ignores them). Reported mate lengths are right; mates are only found more slowly, because they are searched again.
- A null move counts toward the 50-move rule, so a position at halfmove 99 can be scored as a draw one ply early. For the
  same reason a repetition can be counted across a null move.
- With nets that have castling / en passant inputs (not the built-in net), a null move leaves the en passant input stale.

Also attached: `chesster-run5d.chnet`, the net on its own, for training experiments.

## Since 1.0.0 (on `main`, not in the 1.0.0 executables)

None of these changes the search: `bench` still prints 886815 nodes.
- A net file whose layer sizes do not fit together is refused when it loads. Such files used to crash the engine, give
  wrong evaluations without a warning, or write past a buffer.
- An illegal move in `position ... moves` now rejects the whole position (`info string`, then `bestmove 0000`), as a bad
  FEN does. The engine used to search the position before the bad move, so it could answer for the wrong side.
- `Hash` is held to its advertised range (1 to 4096 MB); a larger value used to crash the engine.
- `setoption name EvalFile` reads the file again, so a net re-exported under the same name is picked up without a restart.
- `chesster bench` times only the searches, so its nodes per second read about 20% higher than in 1.0.0.
- `go depth N` or `go nodes N` together with a clock or `movetime` now keeps the time limit; the first limit reached ends
  the search. 1.0.0 dropped the time limit whenever `depth` or `nodes` was given, so `go depth 30 wtime ...` could lose on time.
