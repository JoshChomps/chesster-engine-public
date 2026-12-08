#!/usr/bin/env bash
# Gauntlet against Stockfish: Chesster plays Stockfish at several UCI_Elo levels with colour-reversed opening pairs.
# With B_EXE set it is an A/B test: a candidate (A) and a control (B) each play the same levels with the same openings,
# at the same time, and never each other. This is how every change to Chesster was judged (docs/TESTING.md).
#
# Usage: tools/gauntlet_ab.sh NAME [ROUNDS=250] [CONC=3]      ROUNDS per level and side; each round is a colour-reversed pair.
# Needs: FASTCHESS (path to fastchess), STOCKFISH (path to Stockfish), BOOK (an .epd opening book, e.g. UHO_Lichess_4852_v1.epd)
# Env:   A_EXE (default target/release/chesster), A_FLAGS, A_NET; B_EXE, B_FLAGS, B_NET (optional control);
#        NET (both sides; default: the net built into the engine), ELOS (default "2500 2600 2700"), TC (default 10+0.1),
#        SRAND (opening seed, default 4242). CONC games at once per side.
# Output: results/NAME/{A,B}/games.pgn and a summary from tools/gauntlet_ab.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
NAME=${1:?usage: tools/gauntlet_ab.sh NAME [ROUNDS] [CONC]}; ROUNDS=${2:-250}; CONC=${3:-3}
ELOS=${ELOS:-"2500 2600 2700"}; TC=${TC:-10+0.1}; SRAND=${SRAND:-4242}
FC=${FASTCHESS:?set FASTCHESS to the fastchess executable}
SF=${STOCKFISH:?set STOCKFISH to the Stockfish executable}
BOOK=${BOOK:?set BOOK to an .epd opening book}
A_EXE=${A_EXE:-target/release/chesster}
abs() { [ -z "$1" ] && return 0; (cd "$(dirname "$1")" && echo "$(pwd)/$(basename "$1")"); }
FC=$(abs "$FC"); SF=$(abs "$SF"); BOOK=$(abs "$BOOK")
D="results/$NAME"; mkdir -p "$D/A"
cat > "$D/meta.txt" <<EOF
name=$NAME elos=[$ELOS] tc=$TC rounds=$ROUNDS conc=$CONC srand=$SRAND started=$(date '+%F %T')
A: exe=$A_EXE flags=[${A_FLAGS:-}] net=${A_NET:-${NET:-built-in}}
EOF
if [ -n "${B_EXE:-}" ]; then echo "B: exe=$B_EXE flags=[${B_FLAGS:-}] net=${B_NET:-${NET:-built-in}}" >> "$D/meta.txt"; fi
run() {  # side exe flags net
  local side=$1 exe net flags=$3
  exe=$(abs "$2"); net=$(abs "$4")
  local args=""
  [ -n "$net" ] && args="--net $net"
  [ -n "$flags" ] && args="$args --off $flags"
  local eng=(-engine "cmd=$exe" name=chesster)
  [ -n "$args" ] && eng+=("args=$args")
  local opp=()
  for e in $ELOS; do
    opp+=(-engine "cmd=$SF" "name=sf$e" option.UCI_LimitStrength=true "option.UCI_Elo=$e" option.Threads=1 option.Hash=64)
  done
  mkdir -p "$D/$side"
  (cd "$D/$side" && "$FC" "${eng[@]}" "${opp[@]}" \
        -each tc="$TC" proto=uci -tournament gauntlet -seeds 1 -srand "$SRAND" \
        -openings "file=$BOOK" format=epd order=random \
        -rounds "$ROUNDS" -games 2 -repeat -concurrency "$CONC" -recover \
        -pgnout file=games.pgn > log.txt 2> err.txt)
}
run A "$A_EXE" "${A_FLAGS:-}" "${A_NET:-${NET:-}}" &
if [ -n "${B_EXE:-}" ]; then run B "$B_EXE" "${B_FLAGS:-}" "${B_NET:-${NET:-}}" & fi
wait
echo "finished=$(date '+%F %T')" >> "$D/meta.txt"
python "$HERE/gauntlet_ab.py" "$D"
