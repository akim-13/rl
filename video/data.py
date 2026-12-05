"""Everything the video shows, gathered from the repository's own code and result files.

Runs of A are retrained here, with the same seed and the same controller as a recorded result
file, so the games and curves on screen are real runs. Results bars use the report's own
helpers (scripts/brief/brief_figures.py), so every number matches the report.
"""

import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np

from dac.controllers import make_controller
from dac.inner import InnerRun
from dac.outer_awac import AWACController
from dac.outer_dqn import inner_config_from_saved

REPOSITORY = Path(__file__).resolve().parents[1]
RESULTS = REPOSITORY / "results"
sys.path.insert(0, str(REPOSITORY / "scripts" / "brief"))
from brief_figures import auc  # noqa: E402  (the report's AUC, so the numbers match)
from dac.metrics import bootstrap_ci  # noqa: E402

LAST_BLOCK = 30
TIME_LIMIT_STEPS = 500
CARTPOLE_STEPS_PER_SECOND = 50  # CartPole's own clock: tau = 0.02 s


@dataclass
class Game:
    """One greedy game of A: the cart state after reset, then after every step."""

    states: list[np.ndarray]

    @property
    def steps(self) -> int:
        return len(self.states) - 1

    @property
    def balanced(self) -> bool:
        return self.steps >= TIME_LIMIT_STEPS


@dataclass
class Run:
    """One training run of A under one controller."""

    result_name: str
    seed: int
    scores: list[float] = field(default_factory=list)  # greedy evaluation score after blocks 0..30
    lrs: list[float] = field(default_factory=list)     # learning rate used in blocks 0..30
    games: dict[int, Game] = field(default_factory=dict)

    @property
    def auc(self) -> float:
        return float(np.mean(self.scores[1:LAST_BLOCK + 1]) / TIME_LIMIT_STEPS)


@dataclass(frozen=True)
class RunTask:
    result_name: str          # results/<name>.json says which controller (and model) made it
    seed: int
    game_blocks: tuple[int, ...]


def collect_run(task: RunTask) -> Run:
    """Retrain A on `task.seed` under the result file's controller, playing a greedy game after each game block.

    Top-level so a process pool can run several at once.
    """
    metadata = json.loads((RESULTS / f"{task.result_name}.json").read_text())
    config = inner_config_from_saved({"inner_config": metadata["config"]})
    controller = _make_controller(metadata, config, task.seed)
    inner_run = InnerRun(task.seed, config)
    environment = gym.make(config.env_id)
    run = Run(task.result_name, task.seed)
    try:
        for block in range(LAST_BLOCK + 1):
            result = inner_run.history[0] if block == 0 else inner_run.run_block(*controller(inner_run))
            run.scores.append(float(result.eval_score))
            run.lrs.append(float(result.lr))
            if block in task.game_blocks:
                run.games[block] = Game(_play_greedy_game(inner_run, environment, config.eval_seed))
    finally:
        inner_run.close()
        environment.close()
    return run


def _make_controller(metadata: dict, config, seed: int):
    arguments = dict(metadata["controller_args"])
    if "model" in arguments:
        arguments["model"] = _from_repository(arguments["model"])
    if metadata["controller"] == "awac":
        return AWACController(arguments["model"], config)
    return make_controller(metadata["controller"], config, seed, **arguments)


def _from_repository(model):
    """Model paths in result files are relative to the repository root."""
    paths = model if isinstance(model, list) else model.split(",")
    absolute = [str(REPOSITORY / path) if not Path(path).is_absolute() else path for path in paths]
    return absolute if isinstance(model, list) else ",".join(absolute)


def _play_greedy_game(inner_run: InnerRun, environment: gym.Env, start_seed: int) -> list[np.ndarray]:
    """A's greedy policy from the first evaluation start state, as in A's own evaluation."""
    observation, _ = environment.reset(seed=start_seed)
    states = [observation]
    game_ended = False
    while not game_ended:
        action = int(inner_run.agent.greedy_actions(observation[None])[0])
        observation, _, terminated, truncated, _ = environment.step(action)
        states.append(observation)
        game_ended = terminated or truncated
    return states


@dataclass
class ResultRow:
    label: str
    mean: float
    low: float
    high: float
    colour: tuple
    note: str = ""


def result_row(label: str, name: str, colour: tuple, note: str = "") -> ResultRow | None:
    """Mean AUC over seeds with its 95% bootstrap CI, as in the report; None if a file is missing."""
    missing = [part for part in name.split("+") if not (RESULTS / f"{part}.csv").exists()]
    if missing:
        print(f"  results: skipping '{label}' (missing {', '.join(f'results/{m}.csv' for m in missing)})")
        return None
    values = np.array(list(auc(name).values()))
    low, high = bootstrap_ci(values)
    return ResultRow(label, float(values.mean()), float(low), float(high), colour, note)


@dataclass
class TrainingCurve:
    rounds: np.ndarray        # 1..36
    mean: np.ndarray          # mean AUC of the round's runs of A, both seeds pooled
    low: np.ndarray
    high: np.ndarray
    epsilon: np.ndarray       # B's exploration rate at the start of each round
    references: dict[str, float]  # label -> mean AUC on the training-only seeds


def training_curve(run_names: tuple[str, ...]) -> TrainingCurve | None:
    """B's per-round AUC from train_log.csv, both seeds pooled, with fixed settings and the rule for reference."""
    aucs, epsilons = defaultdict(list), {}
    for name in run_names:
        log_path = RESULTS / "outer" / name / "train_log.csv"
        if not log_path.exists():
            print(f"  training curve: skipped (missing {log_path.relative_to(REPOSITORY)})")
            return None
        with log_path.open() as file:
            for row in csv.DictReader(file):
                aucs[int(row["round"])].append(float(row["auc"]))
                epsilons.setdefault(int(row["round"]), float(row.get("epsilon_start", "nan")))
    rounds = np.array(sorted(aucs))
    pooled = [np.array(aucs[r]) for r in rounds]
    bands = np.array([bootstrap_ci(values) for values in pooled])
    references = {}
    for label, name in (("Fixed settings", "trainseeds_noop"), ("Score-gated rule", "trainseeds_lr_gate")):
        if (RESULTS / f"{name}.csv").exists():
            references[label] = float(np.mean(list(auc(name).values())))
    return TrainingCurve(rounds + 1, np.array([p.mean() for p in pooled]), bands[:, 0], bands[:, 1],
                         np.array([epsilons[r] for r in rounds]), references)
