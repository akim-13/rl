"""Data for the presentation web page (presentation/data.json).

Run from the repository root:  .venv/bin/python scripts/presentation/build_data.py
Curves, AUCs and CIs come from results/ through the evidence brief's helpers, so the
numbers match report/brief.tex. The CartPole demo weights come from re-running one
training run of A (score-gated lr, TEST seed 0) and saving the network after chosen blocks.
"""
import base64
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "brief"))
import brief_figures as bf  # noqa: E402
from dac.controllers import make_controller  # noqa: E402
from dac.inner import InnerConfig, InnerRun  # noqa: E402
from dac.metrics import bootstrap_ci  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "presentation" / "data.json"
FINAL_B = "p2_e3_lronly_s0+p2_e4_lronly_s1"
DEMO_SEED = 0
DEMO_BLOCKS = [0, 1, 3, 6, 10, 15, 20, 30]


def r(x, n=4):
    return float(round(float(x), n))


def curve(name: str) -> dict:
    m = np.stack(list(bf.scores(name).values()))
    band = np.array([bootstrap_ci(m[:, k]) for k in range(m.shape[1])])
    return {"mean": [r(v, 1) for v in m.mean(axis=0)], "lo": [r(v, 1) for v in band[:, 0]],
            "hi": [r(v, 1) for v in band[:, 1]]}


def auc_summary(name: str, base_names: dict) -> dict:
    a = np.array(list(bf.auc(name).values()))
    lo, hi = bootstrap_ci(a)
    out = {"auc": r(a.mean(), 3), "lo": r(lo, 3), "hi": r(hi, 3)}
    for key, base in base_names.items():
        if base == name:
            continue
        d, dlo, dhi = bf.paired_diff(base, name)
        ab, ao = bf.auc(base), bf.auc(name)
        better = sum(ao[s] > ab[s] for s in ab)
        out[key] = [r(d, 3), r(dlo, 3), r(dhi, 3), int(better)]
    return out


def test_set() -> dict:
    controllers = [
        ("noop", "Fixed settings", "p2_noop"),
        ("random", "Random adjustments", "p2_random"),
        ("linear_eps", "Linear ε decay", "p2_linear_eps"),
        ("lr_gate", "Score-gated lr (hand rule)", "p2_lr_gate"),
        ("hp400", "Score-gated lr + period 400", "p2_lr_gate_hp400"),
        ("random_lr", "Random on B’s 3 lr levels", "p2_random_lronly"),
        ("first_b", "First B (multipliers, 1-step)", "p2_ddqn_s0"),
        ("eps_b", "B, ε levels, 10-step", "p2_ddqn_n10_lv_s0+p2_ddqn_n10_lv_s1"),
        ("final_b", "Final B (lr levels, 2 seeds)", FINAL_B),
        ("final_b0", "Final B, seed 0", "p2_e3_lronly_s0"),
        ("final_b1", "Final B, seed 1", "p2_e4_lronly_s1"),
        ("tab30", "Tabular Q, 30 states", "p2_tab_lronly_s0"),
        ("tab8", "Tabular Q, 8 signals", "p2_tab8_lronly_s0"),
    ]
    bases = {"vs_gate": "p2_lr_gate", "vs_fixed": "p2_noop", "vs_b": FINAL_B}
    return {key: {"label": label, "curve": curve(name), **auc_summary(name, bases)}
            for key, label, name in controllers}


def noop_runs() -> list:
    return [[r(v, 1) for v in s] for _, s in sorted(bf.scores("p2_noop").items())]


def period_sweep() -> list:
    seeds = set(range(10))
    runs = {10: "diag_tgt10", 25: "diag_tgt25", 50: "diag_tgt50", 100: "diag_tgt100",
            200: "diag_tgt200", 500: "pilot_noop", 2000: "diag_tgt2000"}
    out = []
    for period, name in runs.items():
        v = np.array(list(bf.auc(name, seeds).values()))
        lo, hi = bootstrap_ci(v)
        m = np.stack([s for k, s in bf.scores(name).items() if k in seeds])
        out.append({"period": period, "auc": r(v.mean(), 3), "lo": r(lo, 3), "hi": r(hi, 3),
                    "curve": [r(x, 1) for x in m.mean(axis=0)]})
    return out


def lr_schedule() -> dict:
    out = {}
    for key, name in [("lr_gate", "p2_lr_gate"), ("final_b0", "p2_e3_lronly_s0"), ("final_b1", "p2_e4_lronly_s1"),
                      ("first_b", "p2_ddqn_s0")]:
        lr = np.stack(list(bf.column(name, "lr").values()))[:, 1:31]
        if key == "first_b":
            out[key] = {"median": [float(f"{v:.3g}") for v in np.median(lr, axis=0)]}
            continue
        out[key] = {f"{lvl:g}": [r(v, 3) for v in np.isclose(lr, lvl, rtol=1e-6).mean(axis=0)]
                    for lvl in (1e-3, 1e-4, 3e-5)}
    return out


def b_training() -> dict:
    out = {}
    for key, name in [("s0", "e3_lronly_s0"), ("s1", "e4_lronly_s1")]:
        by_round, eps = defaultdict(list), {}
        with open(RESULTS / "outer" / name / "train_log.csv") as f:
            for row in csv.DictReader(f):
                by_round[int(row["round"])].append(float(row["auc"]))
                eps[int(row["round"])] = float(row["epsilon_start"])
        out[key] = [r(np.mean(by_round[k]), 3) for k in sorted(by_round)]
        out["eps"] = [r(eps[k], 3) for k in sorted(eps)]
    out["ref_fixed"] = r(np.mean(list(bf.auc("trainseeds_noop").values())), 3)
    out["ref_gate"] = r(np.mean(list(bf.auc("trainseeds_lr_gate").values())), 3)
    return out


def diagnosis() -> dict:
    pat = re.compile(r"round (\d+)/\d+: .*?loss ([\d.]+)")

    def losses(stem):
        vals = {}
        for line in (RESULTS / f"{stem}.stdout.txt").read_text().splitlines():
            m = pat.search(line)
            if m:
                vals[int(m.group(1))] = float(m.group(2))
        return [r(vals[k], 3) for k in sorted(vals)]

    refits = defaultdict(list)
    text = (ROOT / "scripts/brief/offline_refit_rerun_2026-11-23.out.txt").read_text()
    for m in re.finditer(r"^(.+?)\s+s\d: .*?qmax@0/10/20/29\s+([\d.]+)/", text, re.M):
        refits[m.group(1).strip()].append(float(m.group(2)))
    names = {"1-step (B as is)": "1-step (first B)", "3-step": "3-step", "5-step": "5-step",
             "10-step": "10-step", "30-step (= MC return)": "Full return"}
    return {"loss_1step": losses("outer_ddqn_s0"), "loss_10step": losses("outer_ddqn_n10_lv_s0"),
            "refits": [{"label": lab, "mean": r(np.mean(refits[k]), 1), "seeds": [r(v, 1) for v in refits[k]]}
                       for k, lab in names.items()],
            "bound": 26.03, "actual": 13.4}


def forest() -> list:
    rows = [
        ("B", "Final B: lr levels only (2 seeds)", "val_e3_lronly_s0+val_e4_lronly_s1"),
        ("B", "B (lr × ε levels), 72 training rounds", "val_e2_lrlv_r72_s0"),
        ("B", "Final B with dueling heads", "val_e4_lronly_duel_s0"),
        ("B", "Final B, ensemble of 10 checkpoints", "val_snap10_lronly"),
        ("B", "B with the period lever (2 seeds)", "val_e6_period_s0+val_e6_period_s1"),
        ("rule", "Fixed settings", "confirm_noop"),
        ("rule", "Threshold 300 instead of 400", "val_lr_gate_t300"),
        ("rule", "Period 400 while score ≥ 400", "val_lr_gate_hp400"),
    ]
    out = []
    for kind, label, name in rows:
        d, lo, hi = bf.paired_diff("val_lr_gate", name)
        out.append({"kind": kind, "label": label, "d": r(d, 3), "lo": r(lo, 3), "hi": r(hi, 3)})
    return out


def demo_weights() -> dict:
    """Re-run score-gated lr on TEST seed 0 and keep A's online network after DEMO_BLOCKS."""
    config = InnerConfig()
    controller = make_controller("lr_gate", config, DEMO_SEED)
    run = InnerRun(DEMO_SEED, config)
    snaps = []

    def snapshot():
        params = [p.detach().cpu().numpy().astype(np.float32).ravel()
                  for p in run.agent.online_net.parameters()]
        blob = np.concatenate(params).astype("<f4").tobytes()
        snaps.append({"block": run.block, "score": r(run.history[-1].eval_score, 1),
                      "w": base64.b64encode(blob).decode()})

    try:
        snapshot()
        while not run.done:
            run.run_block(*controller(run))
            if run.block in DEMO_BLOCKS:
                snapshot()
                print("demo block", run.block, "score", run.history[-1].eval_score, flush=True)
    finally:
        run.close()
    saved = bf.scores("p2_lr_gate")[DEMO_SEED]
    for s in snaps:
        assert abs(s["score"] - saved[s["block"]]) < 0.05, ("demo run does not reproduce p2_lr_gate", s["block"])
    shapes = [list(p.shape) for p in run.agent.online_net.parameters()]
    return {"seed": DEMO_SEED, "controller": "lr_gate", "shapes": shapes, "snapshots": snaps}


def one_run(seed: int = 7) -> dict:
    """One real TEST run, block by block: final B seed 1 against random choices from the same three
    rates. lr[k] is the rate used during block k, chosen after the score of block k-1."""
    def cols(name):
        rows = [row for row in csv.DictReader(open(RESULTS / f"{name}.csv")) if int(row["seed"]) == seed]
        rows.sort(key=lambda r: int(r["block"]))
        return [r(float(x["eval_score"]), 1) for x in rows], [float(x["lr"]) for x in rows]
    b_score, b_lr = cols("p2_e4_lronly_s1")
    rnd_score, rnd_lr = cols("p2_random_lronly")
    restored = 0
    for lrs in bf.column("p2_e4_lronly_s1", "lr").values():
        cut = False
        for lr in lrs[1:31]:
            if lr < 9e-4:
                cut = True
            elif cut:
                restored += 1
                break
    return {"seed": seed, "b_score": b_score, "b_lr": b_lr, "rnd_score": rnd_score, "rnd_lr": rnd_lr,
            "b_auc": r(bf.auc("p2_e4_lronly_s1")[seed], 3), "rnd_auc": r(bf.auc("p2_random_lronly")[seed], 3),
            "restored": restored, "runs": len(bf.column("p2_e4_lronly_s1", "lr"))}


def noise() -> dict:
    """Spread of fixed-settings AUC across the 30 TEST seeds, against B's gain over fixed settings."""
    a = np.array(list(bf.auc("p2_noop").values()))
    return {"sd": r(a.std(ddof=1), 3), "min": r(a.min(), 2), "max": r(a.max(), 2),
            "b_gain": r(bf.paired_diff("p2_noop", FINAL_B)[0], 3)}


def awac_val() -> dict:
    """AWAC against score-gated lr and final B on VAL seeds 30-59: AUC with paired diffs, and curves.
    All AWAC runs use B's actions (three lr levels, ε 0.1) and act greedily at evaluation."""
    gate, final_b = "val_lr_gate", "val_e3_lronly_s0+val_e4_lronly_s1"
    rows = [
        ("lr_gate", "Score-gated lr (rule)", gate, None),
        ("final_b", "Final B (Double DQN, 2 seeds)", final_b, "396"),
        ("online", "AWAC online (2 seeds)", "val_awac_lronly_s0+val_awac_lronly_s1", "396"),
        ("offline", "AWAC offline, from B’s logged data", "val_awac_off_e3", "0 + B’s data"),
        ("off_on", "AWAC offline, then online", "val_awac_off_on_e3", "396 + B’s data"),
    ]
    bases = {"vs_gate": gate, "vs_b": final_b, "vs_b0": "val_e3_lronly_s0"}
    out = {key: {"label": label, "runs_of_a": runs, "curve": curve(name), **auc_summary(name, bases)}
           for key, label, name, runs in rows}
    out["offline_temperature"] = [{"t": t, **auc_summary(name, bases)} for t, name in
                                  [(0.03, "val_awac_off_e3_t0.03"), (0.1, "val_awac_off_e3"), (0.3, "val_awac_off_e3_t0.3")]]
    return out


def main() -> None:
    data = {"test": test_set(), "noop_runs": noop_runs(), "period_sweep": period_sweep(),
            "lr_schedule": lr_schedule(), "b_training": b_training(), "diagnosis": diagnosis(),
            "forest_val": forest(), "awac_val": awac_val(), "one_run": one_run(), "noise": noise(),
            "demo": demo_weights()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print("wrote", OUT, f"{OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
