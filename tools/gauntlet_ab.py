"""Reads an A/B gauntlet (tools/gauntlet_ab.sh): each side's score per Stockfish level, and the difference A - B with a
standard error from games paired by (opponent, opening, colour),
clustered by colour-reversed opening pair. Applies the adoption rule in docs/TESTING.md.

    python tools/gauntlet_ab.py results/NAME
"""
import math
import os
import re
import sys


def games(path):
    """{(opponent, opening FEN, chesster colour, occurrence): chesster's points}"""
    out, seen = {}, {}
    if not os.path.exists(path):
        return out
    for g in re.split(r"(?=\[Event )", open(path, encoding="utf-8", errors="replace").read()):
        tag = dict(re.findall(r'\[(\w+) "([^"]*)"\]', g))
        if tag.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
            continue
        white = tag.get("White") == "chesster"
        opp = tag.get("Black") if white else tag.get("White")
        pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[tag["Result"]]
        k = (opp, tag.get("FEN", "startpos"), "w" if white else "b")
        seen[k] = seen.get(k, 0) + 1
        out[k + (seen[k],)] = pts if white else 1 - pts
    return out


def elo(s):
    return -400 * math.log10(1 / s - 1) if 0 < s < 1 else float("nan")


def main():
    d = sys.argv[1]
    a, b = games(os.path.join(d, "A", "games.pgn")), games(os.path.join(d, "B", "games.pgn"))
    print(open(os.path.join(d, "meta.txt"), encoding="utf-8").read().strip())
    print(f"games: A {len(a)}, B {len(b)}")
    for opp in sorted({k[0] for k in a} | {k[0] for k in b}):
        sa = [v for k, v in a.items() if k[0] == opp]
        sb = [v for k, v in b.items() if k[0] == opp]
        f = lambda s: f"{100 * sum(s) / len(s):5.1f}% ({len(s)})" if s else "  -"
        print(f"  {opp:8s} A {f(sa)}   B {f(sb)}")
    sa, sb = list(a.values()), list(b.values())
    if not sa or not sb:
        return
    ma, mb = sum(sa) / len(sa), sum(sb) / len(sb)
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    n = len(diffs)
    md = sum(diffs) / n
    # The two games of a colour-reversed opening pair share the opening, so they are not independent: the standard error
    # treats each pair (opponent, opening, occurrence) as one cluster. On the 13 gauntlets so far it was 0.89 to 1.04 times
    # the per-game figure, within 4% on the large runs.
    clusters = {}
    for k, x in zip(keys, diffs):
        c = (k[0], k[1], k[3])
        clusters[c] = clusters.get(c, 0.0) + x - md
    m = len(clusters)
    se = math.sqrt(sum(v * v for v in clusters.values()) * m / (m - 1)) / n if m > 1 else float("inf")
    # Elo of the difference, read at the control's mean score.
    delo = elo(min(max(mb + md, 1e-6), 1 - 1e-6)) - elo(mb)
    print(f"A {100 * ma:.1f}% ({elo(ma):+.0f} vs the field), B {100 * mb:.1f}% ({elo(mb):+.0f})")
    print(f"paired games {n} ({m} opening pairs): A - B = {100 * md:+.2f} points +/- {100 * se:.2f} (1 SE), about {delo:+.0f} Elo")
    bound = 1.645 * se
    if n < 0.9 * min(len(sa), len(sb)):
        print("note: fewer than 90% of games paired; check that both sides used the same SRAND and book")
    verdict = ("ADOPT (A - B above the one-sided 95% bound)" if md > bound else
               "INCONCLUSIVE (above zero, below the bound): one declared extension of the same size, then judge on all games"
               if md > 0 else "REJECT (A not better than B)")
    print(f"rule: bound {100 * bound:.2f} points -> {verdict}")


if __name__ == "__main__":
    main()
