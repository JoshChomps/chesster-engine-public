"""Figures for the README. Every number is copied from the project's match records (the same figures as the report).

Run from the repository root:  python docs/figures/make_readme_figures.py
Needs matplotlib and python-chess (pip install matplotlib chess). Writes PNGs next to this file.
"""
import io
import os

import chess
import chess.pgn
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
NAVY, GOLD, GREY, LIGHT, RED = "#1F3B63", "#C8962E", "#8A8F98", "#C9CED6", "#B23A3A"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "savefig.dpi": 160, "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Showcase: Chesster (White) against Stockfish 19 at UCI_Elo 2700, 10+0.1, from the s10 adoption gauntlet (round 36).
# The game starts from a UHO book position (unbalanced by design: White is ahead out of the book). Comments are each
# engine's own "score/depth time", from its own point of view.
DEMO_PGN = """[White "Chesster"]
[Black "Stockfish 19, UCI_Elo 2700"]
[Result "1-0"]
[SetUp "1"]
[FEN "r1bqk1nr/ppppn1pp/5p2/2bPp3/2P1P3/2N2N2/PP1B1PPP/R2QKB1R b KQkq - 0 7"]

7... a6 { -1.08/16 } 8. Qa4 { +1.17/8 } 8... Kf8 { -1.04/15 } 9. b4 { +1.43/9 } 9... Bb6 { -1.53/15 } 10. c5 { +2.44/10 }
10... Ba7 { -3.04/17 } 11. d6 { +2.37/10 } 11... Nc6 { -2.99/19 } 12. Nd5 { +2.42/9 } 12... cxd6 { -2.71/15 }
13. cxd6 { +2.19/10 } 13... Nh6 { -2.52/15 } 14. Bxh6 { +3.57/9 } 14... b5 { -3.36/15 } 15. Qd1 { +4.09/10 }
15... gxh6 { -3.84/15 } 16. Rc1 { +3.56/10 } 16... Bb7 { -3.27/16 } 17. Bd3 { +3.54/8 } 17... Qe8 { -3.52/16 }
18. Nh4 { +3.89/8 } 18... Qf7 { -3.96/16 } 19. O-O { +3.94/8 } 19... Rg8 { -4.60/14 } 20. Kh1 { +3.90/8 }
20... Rg5 { 0.00/14 } 21. f4 { +4.87/9 } 21... Rh5 { -5.60/13 } 22. fxe5 { +6.25/9 } 22... Nxe5 { -7.07/13 }
23. Nxf6 { +7.76/9 } 23... Rxh4 { -7.43/13 } 24. Nxd7+ { +7.60/8 } 24... Nxd7 { -8.13/12 } 25. Rxf7+ { +7.83/9 }
25... Kxf7 { -7.67/13 } 26. Rc7 { +8.19/10 } 26... Bc8 { -8.77/13 } 27. Qb3+ { +8.86/8 } 27... Kg7 { -8.38/12 }
28. Qe6 { +10.49/9 } 28... Rf4 { -8.18/13 } 29. Rxc8 { +11.91/9 } 29... Rb8 { -12.34/13 } 30. Qxd7+ { +17.11/8 }
30... Kf6 { -14.86/15 } 31. Qe7+ { +21.42/7 } 31... Kg6 { -M16/24 } 32. e5+ { +24.84/8 } 32... Kh5 { -16.58/16 }
33. d7 { +23.18/7 } 33... Re4 { -M12/15 } 34. Qf7+ { +M7/4 } 34... Kg5 { -M6/47 } 35. d8=Q+ { +M3/2 }
35... Kg4 { -M2/1 } 36. Qf3# { +M1/1 } 1-0
"""
# Full-strength Stockfish 19 analysis of the same game after it was played: the score (centipawns for White, or "M<n>":
# White mates in n) of the position before each move above, in order from 7... a6 to 36. Qf3#. Depth 24, 6 threads,
# 1 GB hash, no strength limit (python-chess `engine.analyse`). The in-game comments of the weakened Stockfish are not
# plotted: in `UCI_Elo` mode it often plays a move other than the one its score belongs to, and it logged one stray 0.00
# (20... Rg5, where this analysis gives +6.57 and a 3-minute search finds no defence better than +6.14).
ANALYSIS = [103, 114, 83, 155, 152, 365, 374, 375, 402, 416, 287, 306, 322, 531, 549, 602, 612, 612, 457, 474,
            480, 554, 601, 633, 647, 659, 657, 712, 753, 966, 985, 1056, 1079, 1148, 1130, 1211, 1221, 1217, 1235,
            1375, 1322, 1489, 1349, 1582, 1666, "M8", "M7", "M7", "M6", "M6", "M5", "M5", "M5", "M4", "M3", "M2",
            "M1", "M1"]
GLYPH = {"k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
SQ_LIGHT, SQ_DARK = "#E9ECF1", "#9AA8BD"


def draw_board(ax, board, arrow=None, highlight=(), mark=None, title=""):
    for f in range(8):
        for r in range(8):
            c = SQ_LIGHT if (f + r) % 2 else SQ_DARK
            ax.add_patch(Rectangle((f, r), 1, 1, color=c, lw=0))
    for sq in highlight:
        ax.add_patch(Rectangle((chess.square_file(sq), chess.square_rank(sq)), 1, 1, color=GOLD, alpha=0.45, lw=0))
    if mark is not None:
        ax.add_patch(Rectangle((chess.square_file(mark), chess.square_rank(mark)), 1, 1, color=RED, alpha=0.55, lw=0))
    for sq, p in board.piece_map().items():
        white = p.color == chess.WHITE
        t = ax.text(chess.square_file(sq) + 0.5, chess.square_rank(sq) + 0.46, GLYPH[p.symbol().lower()],
                    ha="center", va="center", fontsize=21, color="white" if white else "#111",
                    family="DejaVu Sans")
        if white:
            t.set_path_effects([pe.withStroke(linewidth=1.6, foreground="#111")])
    if arrow:
        a, b = arrow
        x0, y0 = chess.square_file(a) + 0.5, chess.square_rank(a) + 0.5
        x1, y1 = chess.square_file(b) + 0.5, chess.square_rank(b) + 0.5
        ax.add_patch(FancyArrow(x0, y0, (x1 - x0) * 0.82, (y1 - y0) * 0.82, width=0.13, head_width=0.42,
                                head_length=0.36, length_includes_head=True, color=GOLD, alpha=0.9, zorder=5))
    for i in range(8):
        ax.text(i + 0.5, -0.28, "abcdefgh"[i], ha="center", va="center", fontsize=8, color="#555")
        ax.text(-0.28, i + 0.5, str(i + 1), ha="center", va="center", fontsize=8, color="#555")
    ax.set_xlim(-0.5, 8)
    ax.set_ylim(-0.5, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10.5)


CLIP, MATE_Y = 18.0, 21.0  # pawns shown up to +18; mate scores drawn on their own band above


def to_y(v):
    """Plot height for a score: pawns for White, clipped at CLIP; mates on the mate band."""
    if isinstance(v, str):
        return MATE_Y if not v.startswith("-") else -MATE_Y
    return max(-CLIP, min(CLIP, v))


def chesster_score(comment):
    """Chesster's in-game score from a comment such as '+7.76/9' or '+M7/4' (pawns, or 'M7' for a mate)."""
    s = comment.strip().split("/")[0]
    return s.lstrip("+") if "M" in s else float(s)


def showcase():
    game = chess.pgn.read_game(io.StringIO(DEMO_PGN))
    board = game.board()
    before = None
    ch_x, ch_y, sf_x, sf_y = [], [], [], []
    for i, node in enumerate(game.mainline()):
        if board.fullmove_number == 23 and board.turn == chess.WHITE:
            before = board.copy()
        x = board.fullmove_number + (0.5 if board.turn == chess.BLACK else 0.0)
        a = ANALYSIS[i]
        sf_x.append(x)
        sf_y.append(to_y(a / 100 if isinstance(a, int) else a))
        if board.turn == chess.WHITE:  # Chesster plays White
            ch_x.append(x)
            ch_y.append(to_y(chesster_score(node.comment)))
        board.push(node.move)
    final = board
    last = game.end().move

    fig = plt.figure(figsize=(13.2, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.45, 1], wspace=0.32)
    a, b, c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    draw_board(a, before, arrow=(chess.D5, chess.F6), title="Move 23: Chesster plays Nxf6")
    b.axhline(0, color="#333", lw=0.6)
    b.plot(sf_x, sf_y, color=GOLD, lw=2, marker="s", ms=2.8,
           label="Stockfish 19, full strength,\nanalysing after the game (depth 24)")
    b.plot(ch_x, ch_y, color=NAVY, lw=1.6, marker="o", ms=3.5, label="Chesster, during the game")
    for x, y, ty, txt in [(10, 3.65, -1.6, "Black's mistake 9... Bb6"), (14, 5.31, 0.6, "Black's mistake 13... Nh6")]:
        b.annotate(txt, xy=(x, y), xytext=(x + 0.4, ty), fontsize=8, color=RED,
                   arrowprops=dict(arrowstyle="-", color=RED, lw=0.7))
    b.text(36.8, 1.2, "Chesster's +21 to +25\nat moves 31-33 are\ndrawn at +18", fontsize=7.5, color="#555", ha="right")
    b.axvline(23, color=GREY, lw=0.8, ls="--")
    b.text(23.3, -3.3, "23. Nxf6", fontsize=9, color="#444")
    b.set_ylim(-4, MATE_Y + 1.2)
    b.set_yticks([0, 4, 8, 12, 16, MATE_Y], ["0", "+4", "+8", "+12", "+16", "mate"])
    b.set_xlabel("Move number")
    b.set_ylabel("Evaluation for White (pawns)")
    b.set_title("Evaluations, move by move", fontsize=10.5)
    b.legend(frameon=False, loc="upper left", fontsize=8)
    b.grid(axis="y", color="#E6E6E6", lw=0.6)
    b.set_axisbelow(True)
    draw_board(c, final, highlight=(last.from_square, last.to_square), mark=final.king(chess.BLACK),
               title="36. Qf3#: checkmate, 1-0")
    save(fig, "showcase_game.png")


# ---------------------------------------------------------------------------------------------------------------------
def progression():
    rows = [("First Rust engine\n(run3a)", 1610, 1610), ("Quiet-position\ndata (Q3)", 1880, 2080),
            ("Wide first layer,\n40M positions (run5d)", 2340, 2400), ("+ six search\nchanges", 2500, 2580),
            ("2.5x faster engine\n(s10, v1.0.0)", 2590, 2665)]
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    for i, (lab, lo, hi) in enumerate(rows):
        col = GOLD if i == len(rows) - 1 else NAVY
        if hi > lo:
            ax.plot([i, i], [lo, hi], color=col, lw=9, solid_capstyle="butt")
        else:
            ax.plot(i, lo, "o", color=col, ms=9)
        ax.text(i + 0.13, (lo + hi) / 2, f"{lo}" if hi == lo else f"{lo}-{hi}", va="center", fontsize=9.5)
    ax.plot(range(len(rows)), [(lo + hi) / 2 for _, lo, hi in rows], color=LIGHT, lw=1, ls="--", zorder=0)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.set_xlim(-0.4, len(rows) - 0.15)
    ax.set_ylim(1500, 2750)
    ax.set_ylabel("Strength on Stockfish's UCI_Elo scale")
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "strength_progression.png")


def proxies():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(wspace=0.32))
    # (a) data ladder, 256-128-64 at equal compute: validation MSE against Elo from a round robin.
    ladder = [("N1  250k", 0.0205, 0), ("N2  1M", 0.0158, 568), ("N3  4M", 0.0150, 647), ("Q3  4M quiet", 0.0166, 874)]
    for name, mse, elo in ladder:
        q = name.startswith("Q3")
        a.plot(mse, elo, "s" if q else "o", color=GOLD if q else NAVY, ms=9)
        a.annotate(name, (mse, elo), textcoords="offset points", xytext=(8, -12 if q else 4), fontsize=9)
    a.set_xlabel("Validation loss (lower looks better)")
    a.set_ylabel("Elo from games, relative to N1")
    a.set_title("(a) Validation loss picks N3; games pick Q3 (+227 Elo)", fontsize=10)
    a.invert_xaxis()
    a.set_xlim(0.0215, 0.0143)
    a.set_ylim(-80, 980)
    a.grid(color="#E6E6E6", lw=0.6)
    a.set_axisbelow(True)
    # (b) shape: speed in the engine against Elo in games versus Q3.
    shapes = [("1024-512-256", 29, -183), ("1024-512-256, no mates", 29, -58), ("256-128-64", 179, 12),
              ("256-128-64, 12 epochs", 179, 124), ("run5d: 1024-32-32, no mates", 146, 203)]
    offs = [(8, -4), (8, -4), (-30, -16), (-150, 4), (-90, 10)]
    for (name, nps, elo), off in zip(shapes, offs):
        best = "run5d" in name
        b.plot(nps, elo, "s" if best else "o", color=GOLD if best else NAVY, ms=9)
        b.annotate(name, (nps, elo), textcoords="offset points", xytext=off, fontsize=8.5)
    b.axhline(0, color="#333", lw=0.6)
    b.set_xlabel("Engine speed with this net (thousand nodes/s)")
    b.set_ylabel("Elo against Q3 in games")
    b.set_title("(b) Slow, wide nets scored better offline but lost", fontsize=10)
    b.set_xlim(0, 200)
    b.set_ylim(-230, 260)
    b.grid(color="#E6E6E6", lw=0.6)
    b.set_axisbelow(True)
    save(fig, "offline_metrics_misrank.png")


def selfplay():
    labs = ["Six search changes", "SEE pruning +\nsingular extensions", "Continuation history"]
    self_play = [(377, 68), (37, 18), (19, 12)]
    external = [(147, 42), (23, 22), (-4, 22)]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = range(len(labs))
    w = 0.36
    ax.bar([i - w / 2 for i in x], [v for v, _ in self_play], w, yerr=[e for _, e in self_play], color=LIGHT,
           edgecolor=GREY, lw=0.6, error_kw=dict(lw=0.9, capsize=3), label="Self-play SPRT (against itself)")
    ax.bar([i + w / 2 for i in x], [v for v, _ in external], w, yerr=[e for _, e in external], color=NAVY,
           error_kw=dict(lw=0.9, capsize=3), label="Against Stockfish (outside opponents)")
    for i, ((s, se), (e, ee)) in enumerate(zip(self_play, external)):
        ax.text(i - w / 2, s + se + 9, f"{s:+d}", ha="center", fontsize=9)
        ax.text(i + w / 2, max(e, 0) + ee + 9, f"{e:+d}", ha="center", fontsize=9, color=NAVY)
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(list(x), labs)
    ax.set_ylabel("Elo gain (95% interval)")
    ax.set_ylim(-40, 500)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "selfplay_vs_external.png")


def forest():
    rows = [("s10 speed work", 13.20, 1.56, True), ("SEE pruning + singular ext.", 3.13, 1.53, True),
            ("Quiescence evasions", 0.80, 1.10, False), ("Quiescence move count", -0.10, 1.61, False),
            ("Continuation history", -0.51, 1.51, False), ("Combined candidate (s11)", -1.23, 1.60, False),
            ("Stand-pat damping", -1.38, 1.71, False)]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    for i, (lab, d, se, ok) in enumerate(rows):
        y = len(rows) - 1 - i
        col = GOLD if ok else NAVY
        ax.plot([d - 1.96 * se, d + 1.96 * se], [y, y], color=col, lw=2)
        ax.plot(d, y, "s" if ok else "o", color=col, ms=7)
        ax.text(20.8, y, f"{d:+.1f}", va="center", ha="right", fontsize=9, color=col)
    ax.axvline(0, color="#333", lw=0.7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(-5, 21)
    ax.set_xlabel("Candidate minus control, score points per 100 paired games (95% interval)")
    ax.grid(axis="x", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "paired_gauntlets.png")


def s10_profile():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.4))
    lv = ["2500", "2600", "2700"]
    s10, s8 = [72.3, 58.9, 45.4], [57.2, 43.7, 36.1]
    w = 0.38
    a.bar([i - w / 2 for i in range(3)], s8, w, color=LIGHT, edgecolor=GREY, lw=0.6, label="before (s8)")
    a.bar([i + w / 2 for i in range(3)], s10, w, color=NAVY, label="after (s10)")
    for i in range(3):
        a.text(i + w / 2, s10[i] + 1.5, f"{s10[i]:.1f}", ha="center", fontsize=8.5, color=NAVY)
    a.axhline(50, color=GOLD, lw=1, ls="--")
    a.set_xticks(range(3), lv)
    a.set_xlabel("Stockfish UCI_Elo")
    a.set_ylabel("Score (%)")
    a.set_ylim(0, 100)
    a.legend(frameon=False, loc="upper right", fontsize=9)
    a.set_title("(a) Score against each level", fontsize=10)
    cats = ["Blind spot", "Saw it,\ntoo shallow", "Already\nworse"]
    e8, e10 = [14.4, 11.5, 3.9], [10.3, 8.4, 2.3]
    b.barh([i + w / 2 for i in range(3)], e8, w, color=LIGHT, edgecolor=GREY, lw=0.6, label="before (s8)")
    b.barh([i - w / 2 for i in range(3)], e10, w, color=NAVY, label="after (s10)")
    b.set_yticks(range(3), cats)
    b.invert_yaxis()
    b.set_xlabel("Decisive errors per 100 games")
    b.legend(frameon=False, loc="lower right", fontsize=9)
    b.set_title("(b) Decisive errors by cause", fontsize=10)
    save(fig, "speedup_error_profile.png")


if __name__ == "__main__":
    showcase()
    progression()
    proxies()
    selfplay()
    forest()
    s10_profile()
    print("figures written to", OUT)
