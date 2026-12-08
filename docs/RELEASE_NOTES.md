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
- Mate scores in the hash table are not adjusted for distance from the root, so a reported mate length can be off.
- A null move counts toward the 50-move rule, so a position at halfmove 99 can be scored as a draw one ply early.
- With nets that have castling / en passant inputs (not the built-in net), a null move leaves the en passant input stale.

Also attached: `chesster-run5d.chnet`, the net on its own, for training experiments.
