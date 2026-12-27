"""Three charts for the README, drawn from reports/metrics.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as cfg

MODEL, QUIZ, INK, MUTED, GRID, BG = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4", "#ffffff"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def finish(fig, ax, title, sub, name):
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.text(0.02, 0.955, title, fontsize=14, weight="bold", ha="left")
    fig.text(0.02, 0.9, sub, fontsize=10, color=MUTED, ha="left")
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.FIGURES / name, dpi=160)
    plt.close(fig)


def headline(m):
    rows = [("2017–Mar 2020\n(main test)", m["test_2017_2020"]), ("2021–2023\n(two questions missing)", m["extra_2021_2023"])]
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.78, bottom=0.16)
    for i, (_, r) in enumerate(rows):
        for off, key, color, label in ((-0.14, "model", MODEL, "This model"), (0.14, "quiz", QUIZ, "ADA quiz")):
            lo, hi = r["ci95"][f"{key}_auc"]
            ax.plot([lo, hi], [i + off] * 2, color=color, lw=2, solid_capstyle="round")
            ax.scatter(r[key]["auc"], i + off, s=80, color=color, edgecolor=BG, lw=2, zorder=3, label=label if i == 0 else None)
            ax.annotate(f"{r[key]['auc']:.2f}", (r[key]["auc"], i + off), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set(yticks=range(2), yticklabels=[n for n, _ in rows], ylim=(1.5, -0.5), xlim=(0.65, 0.9), xlabel="AUC (0.5 = coin flip, 1 = perfect)")
    ax.grid(axis="x", color=GRID)
    ax.legend(frameon=False, loc="lower right")
    finish(fig, ax, "The model ranks people about as well as the doctors' quiz", "Dots are estimates and lines are 95% intervals. They overlap in both periods.", "01_model_vs_quiz.png")


def calibration(m):
    b = pd.DataFrame(m["calibration_bins"]) * [1, 100, 100, 1, 1]
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.subplots_adjust(left=0.12, right=0.95, top=0.85, bottom=0.12)
    ax.plot([0, 22], [0, 22], color=MUTED, lw=1, ls=(0, (4, 4)))
    ax.annotate("Perfect agreement", (15.2, 16), color=MUTED, rotation=41, ha="center", va="bottom")
    ax.scatter(b.predicted, b.observed, s=80, color=MODEL, edgecolor=BG, lw=2, zorder=3)
    ax.set(xlim=(-0.5, 22), ylim=(-0.5, 22), xlabel="Risk the model predicted (%)", ylabel="Share who had undiagnosed diabetes (%)")
    ax.yaxis.label.set_color(MUTED)
    ax.grid(color=GRID)
    finish(fig, ax, "Predicted risk matches what the blood tests found", "Each dot is a tenth of never-diagnosed adults, 2017–Mar 2020.", "02_calibration.png")


def groups(m):
    g = pd.DataFrame(m["subgroups"]).dropna(subset=["sens_model"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.subplots_adjust(left=0.24, right=0.96, top=0.84, bottom=0.11)
    for i, r in g.iterrows():
        ax.plot([r.sens_quiz * 100, r.sens_model * 100], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter(r.sens_quiz * 100, i, s=80, color=QUIZ, edgecolor=BG, lw=2, zorder=2, label="ADA quiz" if i == 0 else None)
        ax.scatter(r.sens_model * 100, i, s=80, color=MODEL, edgecolor=BG, lw=2, zorder=3, label="This model" if i == 0 else None)
    ax.set(yticks=range(len(g)), yticklabels=[f"{'Ages ' if r.kind == 'Age' else ''}{r.group} ({r.cases:.0f} cases)" for r in g.itertuples()], ylim=(len(g) - 0.5, -0.5),
           xlim=(0, 104), xlabel="Share of undiagnosed cases flagged for a test (%)")
    ax.grid(axis="x", color=GRID)
    ax.legend(frameon=False, loc="lower left")
    finish(fig, ax, "Both tools miss about half of undiagnosed Asian adults", "Main test, 2017–Mar 2020. Groups are small, so differences are rough.", "03_groups.png")


if __name__ == "__main__":
    m = json.loads((cfg.REPORTS / "metrics.json").read_text())
    headline(m)
    calibration(m)
    groups(m)
