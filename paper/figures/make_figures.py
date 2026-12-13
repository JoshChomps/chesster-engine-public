"""Figures for the Chesster report. Every number here is copied from the project's records (match logs and A/B tables);
run `python make_figures.py` in this folder to regenerate the PDFs."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
NAVY, GOLD, GREY, LIGHT = "#1F3B63", "#C8962E", "#8A8F98", "#C9CED6"
COL = 3.45  # IEEE column width, inches


def progression():
    # (label, low, high, what changed) on Stockfish 19's UCI_Elo scale, 10+0.1 s.
    rows = [("run3a\n(first Rust\nengine)", 1610, 1610), ("Q3\n(quiet data,\nCPU ladder)", 1880, 2080),
            ("run5d\n(wide first\nlayer)", 2340, 2400), ("+ six search\nchanges", 2500, 2580),
            ("s10\n(2.5$\\times$ nodes/s)", 2590, 2665)]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for i, (lab, lo, hi) in enumerate(rows):
        c = GOLD if i == len(rows) - 1 else NAVY
        if hi > lo:
            ax.plot([i, i], [lo, hi], color=c, lw=5, solid_capstyle="butt")
        else:
            ax.plot(i, lo, "o", color=c, ms=5)
        ax.text(i + 0.12, (lo + hi) / 2, f"{lo}" if hi == lo else f"{lo}–{hi}", va="center", fontsize=6.5, color="#333")
    ax.plot(range(len(rows)), [(lo + hi) / 2 for _, lo, hi in rows], color=LIGHT, lw=0.8, zorder=0, ls="--")
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=6.3)
    ax.set_xlim(-0.4, len(rows) - 0.2)
    ax.set_ylim(1500, 2750)
    ax.set_ylabel("Strength (UCI_Elo scale)")
    ax.grid(axis="y", color="#E6E6E6", lw=0.5)
    ax.set_axisbelow(True)
    fig.savefig("progression.pdf")


def forest():
    # Paired A/B gauntlets against Stockfish 2500/2600/2700: A - B in points with 1 SE, and pairs.
    rows = [("s10 speed work", 13.20, 1.56, 1500, True), ("SEE pruning + singular ext.", 3.13, 1.53, 1500, True),
            ("Quiescence evasions (qevl)", 0.80, 1.10, 3004, False), ("Quiescence move-count (qmc)", -0.10, 1.61, 1500, False),
            ("Continuation history", -0.51, 1.51, 1677, False), ("Combined candidate (s11)", -1.23, 1.60, 1500, False),
            ("Stand-pat damping (qfh)", -1.38, 1.71, 1309, False)]
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for i, (lab, d, se, n, ok) in enumerate(rows):
        y = len(rows) - 1 - i
        c = GOLD if ok else NAVY
        ax.plot([d - 1.96 * se, d + 1.96 * se], [y, y], color=c, lw=1.4)
        ax.plot(d, y, "s" if ok else "o", color=c, ms=4)
        ax.text(20.8, y, f"{d:+.1f}", va="center", ha="right", fontsize=6.5, color=c)
    ax.axvline(0, color="#333", lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=6.5)
    ax.set_xlim(-5, 21)
    ax.set_xlabel("A $-$ B, score points per 100 paired games (95% interval)")
    ax.grid(axis="x", color="#E6E6E6", lw=0.5)
    ax.set_axisbelow(True)
    fig.savefig("forest.pdf")


def selfplay():
    # Same change, two measurements: self-play SPRT Elo vs Elo against Stockfish levels (95% half-widths).
    labs = ["Six search\nchanges", "SEE pruning +\nsingular ext.", "Continuation\nhistory"]
    self_play = [(377, 68), (37, 18), (19, 12)]
    external = [(147, 42), (23, 22), (-4, 22)]
    fig, ax = plt.subplots(figsize=(COL, 1.7))
    x = range(len(labs))
    w = 0.36
    ax.bar([i - w / 2 for i in x], [v for v, _ in self_play], w, yerr=[e for _, e in self_play], color=LIGHT,
           edgecolor=GREY, lw=0.5, error_kw=dict(lw=0.7, capsize=2), label="Self-play SPRT")
    ax.bar([i + w / 2 for i in x], [v for v, _ in external], w, yerr=[e for _, e in external], color=NAVY,
           error_kw=dict(lw=0.7, capsize=2), label="Against Stockfish (paired)")
    for i, ((s, se), (e, ee)) in enumerate(zip(self_play, external)):
        ax.text(i - w / 2, s + se + 8, f"{s:+d}", ha="center", fontsize=6.5)
        ax.text(i + w / 2, max(e, 0) + ee + 8, f"{e:+d}", ha="center", fontsize=6.5, color=NAVY)
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(list(x), labs, fontsize=6.8)
    ax.set_ylabel("Elo gain")
    ax.set_ylim(-40, 500)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig("selfplay.pdf")


def s10_profile():
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.45))
    lv = ["2500", "2600", "2700"]
    s10, s8 = [72.3, 58.9, 45.4], [57.2, 43.7, 36.1]
    w = 0.38
    a.bar([i - w / 2 for i in range(3)], s8, w, color=LIGHT, edgecolor=GREY, lw=0.5, label="s8")
    a.bar([i + w / 2 for i in range(3)], s10, w, color=NAVY, label="s10")
    a.axhline(50, color=GOLD, lw=0.8, ls="--")
    a.set_xticks(range(3), lv)
    a.set_xlabel("Stockfish UCI_Elo")
    a.set_ylabel("Score (%)")
    a.set_ylim(0, 100)
    a.legend(frameon=False, loc="upper right", ncol=2, handlelength=1, columnspacing=0.8)
    a.set_title("(a) Score per level", fontsize=7.5)
    cats = ["Blind spot", "Saw it,\ntoo shallow", "Already\nworse"]
    e8, e10 = [14.4, 11.5, 3.9], [10.3, 8.4, 2.3]
    b.barh([i + w / 2 for i in range(3)], e8, w, color=LIGHT, edgecolor=GREY, lw=0.5, label="s8")
    b.barh([i - w / 2 for i in range(3)], e10, w, color=NAVY, label="s10")
    b.set_yticks(range(3), cats, fontsize=6.5)
    b.invert_yaxis()
    b.set_xlabel("Decisive errors per 100 games")
    b.set_title("(b) Errors by cause", fontsize=7.5)
    fig.savefig("s10_profile.pdf")


if __name__ == "__main__":
    progression()
    forest()
    selfplay()
    s10_profile()
    print("figures written")
