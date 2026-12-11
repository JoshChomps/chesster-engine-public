# How Chesster works

## Evaluation network

The shipped net (`nets/chesster-run5d.chnet`, 3.2 MB) has the shape **768 → 1024 → 32 → 32 → 1**.

- **Inputs (768):** one per (piece type, colour, square), seen from the side to move.
- **First layer (1024 units):** 16-bit integer weights. The engine keeps this layer's output (the *accumulator*) and
  updates it when a move is made, adding and subtracting the few rows of the pieces that moved. It does not recompute
  it from scratch. Integer arithmetic makes the incremental result exactly equal to a fresh one: no drift over a game
  (`chesster drift` checks this).
- **Hidden layers (32, 32):** ternary weights, each −1, 0 or +1, with one float scale per group of 64 weights.
  Activations are quantised to 8 bits, so a layer is a sum of added and subtracted bytes. With AVX2 the engine computes
  them with SIMD kernels, chosen at run time.
- **Output:** a value for the side to move, read as a win-probability logit and converted to centipawns for UCI.

Most of the cost of a net is in the layers after the first, because the first layer is updated incrementally. So the
net is wide where it is cheap (1024) and small where it is expensive (32, 32). A 1024-512-256 net judged positions
better at a fixed depth, but searched about 5× slower and lost the games.

The training side ([training/chesster/model.py](../training/chesster/model.py)) also supports nets the shipped one does
not use: castling and en-passant inputs, halfmove and repetition counters, king buckets, a policy head, and ternary
first layers. `.chnet` versions 1 to 3 load in the engine.

## Search

A single-threaded alpha-beta search on bitboards (move generation checked by perft):

- iterative deepening, principal variation search, aspiration windows at the root
- transposition table (`Hash` option)
- null-move pruning, late-move reductions, reverse futility pruning, futility and late-move pruning of quiet moves
- static exchange evaluation: pruning of losing captures, also in quiescence (with delta pruning)
- singular extensions with multi-cut, check extensions
- move ordering: table move, captures by MVV-LVA, killers, history with penalties
- quiescence search of captures and promotions
- time use: about 1/30 of the remaining clock plus most of the increment per move. The best move of an unfinished
  iteration is kept, and no new iteration starts after half the move's time.

Every feature can be switched off for testing with `--off name` (for example `chesster --off nmp,lmr`). A few
switches that did not pass testing are kept and can be turned on with `--off +name`. The full list is in
[src/uci.rs](../src/uci.rs).

## Speed

About 0.45 million nodes per second on one thread of a laptop (Intel Core i7-12650H) with this net. `chesster bench` measures it, and
`chesster eval-bench` measures the net alone.
