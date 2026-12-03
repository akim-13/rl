"""AWAC versions of the evidence-brief figures, written as PDFs to report/brief_figs/ next to the originals.

Run from the repository root, after scripts/e7_awac.sh (or .ps1) and the AWAC test-seed evaluations:
    .venv/bin/python scripts/brief/awac_figures.py
Reuses brief_figures.py's helpers, colours and style, so the figures match; that file is not changed.
A figure whose result files are missing is skipped with a message naming them.

    forest_val_awac.pdf     brief_figures' forest plot (VAL, minus the score-gated lr rule) plus the AWAC arms
    curves_test_awac.pdf    the TEST learning curves plus AWAC (mean of 2 AWAC seeds)
    lr_schedule_test_awac.pdf  lr level per block on TEST: score-gated lr, B seeds 0 and 1, AWAC seeds 0 and 1
    awac_training.pdf       AUC per training round for AWAC and B, and the AWAC actor's entropy
"""
from collections import defaultdict
import csv

import matplotlib.pyplot as plt
import numpy as np

from brief_figures import (AQUA, BLUE, GREY, LR_SHADES, ORANGE, RESULTS, WIDTH, YELLOW, auc, bootstrap_ci,
                           column, paired_diff, save, scores)

PURPLE = "#6250d6"  # AWAC, the same in every figure
AWAC_TEST = "p2_awac_lronly_s0+p2_awac_lronly_s1"  # equal-budget AWAC, 2 seeds, as B's 2 seeds on TEST


def _missing(*names: str) -> list[str]:
    """Result CSVs (names may be 'a+b') that do not exist yet."""
    files = [part for name in names for part in name.split("+")]
    return [f"results/{part}.csv" for part in files if not (RESULTS / f"{part}.csv").exists()]


def _skip_if_missing(figure: str, *names: str) -> bool:
    missing = _missing(*names)
    if missing:
        print(f"skipped {figure}: missing {', '.join(missing)}")
    return bool(missing)


def fig_forest_awac() -> None:
    """brief_figures.fig_forest's rows with an AWAC group between the B variants and the hand rules."""
    rows = [
        ("B variants", None),
        ("lr multipliers × ε levels (2 seeds)", "val_ddqn_n10_lv_s0+val_ddqn_n10_lv_s1"),
        ("lr levels × ε levels", "val_e1_lrlv_s0"),
        (" – same, 72 rounds", "val_e2_lrlv_r72_s0"),
        (" – same, dueling", "val_e3_duel_s0"),
        ("lr levels only = final B (2 seeds)", "val_e3_lronly_s0+val_e4_lronly_s1"),
        (" – same, dueling", "val_e4_lronly_duel_s0"),
        (" – same, ensemble of 2 networks", "val_ens2_lronly"),
        (" – same, ensemble of 10 checkpoints", "val_snap10_lronly"),
        ("lr levels × period {100, 400} (2 seeds)", "val_e6_period_s0+val_e6_period_s1"),
        ("AWAC variants", None),
        ("Online, B's budget (2 seeds)", "val_awac_lronly_s0+val_awac_lronly_s1"),
        ("Offline only, e3's data, no runs of A", "val_awac_off_e3"),
        (" – same, temperature 0.03", "val_awac_off_e3_t0.03"),
        (" – same, temperature 0.3", "val_awac_off_e3_t0.3"),
        ("Offline then online (2× B's experience)", "val_awac_off_on_e3"),
        ("Hand rules", None),
        ("Fixed settings", "confirm_noop"),
        ("Threshold 300", "val_lr_gate_t300"),
        ("Threshold 450", "val_lr_gate_t450"),
        ("Cut factor 0.03", "val_lr_gate_f003"),
        ("High lr 2e-3 early", "val_hybrid2e3"),
        ("Period 50 until first 400", "val_period50_sticky"),
        ("Period 400 while score ≥ 400", "val_lr_gate_hp400"),
    ]
    if _skip_if_missing("forest_val_awac", "val_lr_gate", *[name for _, name in rows if name]):
        return
    group_colours = {"B variants": ORANGE, "AWAC variants": PURPLE, "Hand rules": BLUE}
    fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
    y = len(rows)
    ticks, labels = [], []
    colour = ORANGE
    for label, name in rows:
        y -= 1
        ticks.append(y)
        labels.append(label)
        if name is None:
            colour = group_colours[label]
            continue
        mean, lo, hi = paired_diff("val_lr_gate", name)
        ax.errorbar([mean], [y], xerr=[[mean - lo], [hi - mean]], fmt="o", color=colour, markersize=4,
                    capsize=2, linewidth=1.2)
    ax.axvline(0, color="#0b0b0b", linewidth=0.8)
    ax.set_yticks(ticks, labels)
    for tick, (label, name) in zip(ax.get_yticklabels(), rows):
        if name is None:
            tick.set_fontweight("bold")
    ax.set_xlabel("AUC difference to the score-gated lr rule, VAL seeds 30–59 (mean, 95% paired bootstrap CI)")
    ax.grid(axis="y", visible=False)
    save(fig, "forest_val_awac")


def fig_curves_awac() -> None:
    """brief_figures.fig_curves plus AWAC: mean evaluation score per block on TEST, 95% bootstrap bands."""
    curves = [
        ("Fixed settings", "p2_noop", GREY, "-"),
        ("Random on B's lr levels", "p2_random_lronly", YELLOW, "-"),
        ("Score-gated lr", "p2_lr_gate", BLUE, "-"),
        ("Score-gated lr + period 400 (selected on VAL)", "p2_lr_gate_hp400", AQUA, "--"),
        ("Learned controller B (mean of 2 B seeds)", "p2_e3_lronly_s0+p2_e4_lronly_s1", ORANGE, "-"),
        ("AWAC, B's budget (mean of 2 AWAC seeds)", AWAC_TEST, PURPLE, "-"),
    ]
    if _skip_if_missing("curves_test_awac", *[name for _, name, _, _ in curves]):
        return
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    blocks = np.arange(31)
    for label, name, colour, style in curves:
        m = np.stack(list(scores(name).values()))
        band = np.array([bootstrap_ci(m[:, k]) for k in blocks])
        ax.fill_between(blocks, band[:, 0], band[:, 1], color=colour, alpha=0.15, linewidth=0)
        ax.plot(blocks, m.mean(axis=0), color=colour, linestyle=style, label=label)
    ax.axhline(475, color="#8a8984", linewidth=0.8, linestyle=":")
    ax.text(11.5, 480, "475 (solved)", fontsize=7, color="#52514e", va="bottom")
    ax.set_xlabel("Block (1,000 training steps of A each)")
    ax.set_ylabel("Greedy evaluation score of A")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 510)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.set_title("TEST seeds 0–29 (n = 30 runs per curve); bands are 95% bootstrap CIs of the mean", loc="left")
    save(fig, "curves_test_awac")


def fig_lr_schedule_awac() -> None:
    """Share of the 30 TEST runs at each lr level per block, for the hand rule, B and AWAC."""
    # Short titles: five panels share the report's text width
    panels = [("lr_gate", "p2_lr_gate"), ("B, s0", "p2_e3_lronly_s0"), ("B, s1", "p2_e4_lronly_s1"),
              ("AWAC, s0", "p2_awac_lronly_s0"), ("AWAC, s1", "p2_awac_lronly_s1")]
    if _skip_if_missing("lr_schedule_test_awac", *[name for _, name in panels]):
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 2.2), sharey=True)
    blocks = np.arange(1, 31)
    for ax, (title, name) in zip(axes, panels):
        lr = np.stack(list(column(name, "lr").values()))[:, 1:31]
        bottom = np.zeros(30)
        for level, colour in LR_SHADES.items():
            share = np.isclose(lr, level, rtol=1e-6).mean(axis=0)
            ax.bar(blocks, share, bottom=bottom, width=1.0, color=colour, edgecolor="white", linewidth=0.4,
                   label=f"lr {level:.0e}".replace("e-0", "e-"))
            bottom += share
        ax.set_title(title, loc="left")
        ax.set_xlim(0.5, 30.5)
        ax.set_xticks([1, 10, 20, 30])
        ax.set_xlabel("Block")
        ax.grid(False)
    axes[0].set_ylabel("Share of the 30 runs")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "lr_schedule_test_awac")


def _training_log(name: str) -> tuple[dict[int, list[float]], dict[int, list[float]]]:
    """round -> AUCs of the round's runs of A, and round -> the AWAC actor's mean entropy per run (AWAC logs only)."""
    aucs, entropies = defaultdict(list), defaultdict(list)
    with open(RESULTS / "outer" / name / "train_log.csv") as f:
        for row in csv.DictReader(f):
            aucs[int(row["round"])].append(float(row["auc"]))
            if "entropy" in row:
                entropies[int(row["round"])].append(float(row["entropy"]))
    return aucs, entropies


def fig_awac_training() -> None:
    """AUC of A's runs per training round, AWAC's 2 seeds against B's 2 seeds, and AWAC's exploration.

    B explores with a decaying epsilon and AWAC by sampling from its actor, so neither curve is a greedy
    score; they show how good the runs of A were while each agent was learning on the same inner seeds."""
    logs = {name: RESULTS / "outer" / name / "train_log.csv"
            for name in ("awac_lronly_s0", "awac_lronly_s1", "e3_lronly_s0", "e4_lronly_s1")}
    missing = [str(path.relative_to(RESULTS.parent)) for path in logs.values() if not path.exists()]
    if missing:
        print(f"skipped awac_training: missing {', '.join(missing)}")
        return
    runs = {name: _training_log(name) for name in logs}
    rounds = np.array(sorted(runs["awac_lronly_s0"][0]))
    x = rounds + 1

    fig, (ax_auc, ax_entropy) = plt.subplots(2, 1, figsize=(WIDTH, 3.6), sharex=True,
                                             gridspec_kw={"height_ratios": [2, 1]})
    for label, seed_names, colour in [("B, mean of 2 seeds", ("e3_lronly_s0", "e4_lronly_s1"), ORANGE),
                                      ("AWAC, mean of 2 seeds", ("awac_lronly_s0", "awac_lronly_s1"), PURPLE)]:
        pooled = [np.array(runs[seed_names[0]][0][r] + runs[seed_names[1]][0][r]) for r in rounds]
        band = np.array([bootstrap_ci(p) for p in pooled])
        ax_auc.fill_between(x, band[:, 0], band[:, 1], color=colour, alpha=0.18, linewidth=0)
        ax_auc.plot(x, [p.mean() for p in pooled], color=colour, label=label)
    for ref, name, colour in [("Fixed settings", "trainseeds_noop", GREY),
                              ("Score-gated lr", "trainseeds_lr_gate", BLUE)]:
        if not _missing(name):
            value = np.mean(list(auc(name).values()))
            ax_auc.axhline(value, color=colour, linewidth=1.0, linestyle="--")
            ax_auc.text(36.6, value, f"{ref} {value:.3f}", fontsize=7, color=GREY, va="center")
    ax_auc.set_ylim(0, 0.75)
    ax_auc.set_ylabel("AUC of A's runs")
    ax_auc.legend(loc="lower right", frameon=False)
    ax_auc.set_title("Training rounds (11 runs of A each, same inner seeds for B and AWAC); bands = 95% CIs",
                     loc="left")

    for name, style in [("awac_lronly_s0", "-"), ("awac_lronly_s1", "--")]:
        entropy = [np.mean(runs[name][1][r]) for r in rounds]
        ax_entropy.plot(x, entropy, color=PURPLE, linestyle=style, linewidth=1.2,
                        label=f"AWAC seed {name[-1]}")
    ax_entropy.axhline(np.log(3), color=GREY, linewidth=0.8, linestyle=":")
    ax_entropy.text(36.6, np.log(3), "uniform\n(log 3)", fontsize=7, color=GREY, va="center")
    ax_entropy.set_ylim(0, 1.2)
    ax_entropy.set_ylabel("Actor entropy")
    ax_entropy.set_xlabel("Training round")
    ax_entropy.set_xlim(0.5, 36.5)
    ax_entropy.legend(loc="lower left", frameon=False, ncol=2)
    save(fig, "awac_training")


if __name__ == "__main__":
    fig_forest_awac()
    fig_curves_awac()
    fig_lr_schedule_awac()
    fig_awac_training()
