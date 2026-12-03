import csv
import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from dac.controllers import run_episode
from dac.inner import InnerConfig
from dac.outer_awac import (
    AWACAgent,
    AWACConfig,
    AWACController,
    advantage_weights,
    critic_targets,
    policy_entropy,
    sample_actions,
    train,
)
from dac.outer_dqn import OuterConfig
from dac.outer_dqn import train as train_b
from dac.outer_env import N_FEATURES, OuterEnv
from dac.report import load_results
from dac.run import CSV_COLUMNS

from golden_cases import GOLDEN_DIR, SMALL_CONFIG_FLAGS, run_module

# The same small inner config as golden_cases.SMALL_CONFIG_FLAGS, so the command-line test can reuse the flags
SMALL_CONFIG = InnerConfig(block_steps=200, n_blocks=5, eval_episodes=2, learning_starts=50)
LR_LEVELS = (3e-5, 1e-4, 1e-3)
# B and the AWAC agent below share these environment settings: 2 envs x 2 rounds, 3-step targets,
# lr levels only (3 actions), learning after the first round, 2 updates per lockstep step
SHARED_SETTINGS = dict(n_envs=2, rounds=2, learning_starts=2 * SMALL_CONFIG.n_blocks, updates_per_step=2,
                       n_step=3, lr_levels=LR_LEVELS, epsilon_levels=(0.1,))
AWAC_CONFIG = AWACConfig(**SHARED_SETTINGS)


def test_critic_target_averages_the_next_q_values_over_the_policy():
    targets = critic_targets(
        rewards=torch.tensor([1.0, 1.0, 1.0]),
        terminated=torch.tensor([0.0, 0.0, 1.0]),
        next_q_target=torch.tensor([[1.0, 3.0], [1.0, 3.0], [2.0, 4.0]]),
        next_probabilities=torch.tensor([[0.5, 0.5], [1.0, 0.0], [0.25, 0.75]]),
        bootstrap_discount=0.5,
    )
    # 1 + 0.5 * (0.5 * 1 + 0.5 * 3); 1 + 0.5 * 1, where a max would give 2.5; a terminal keeps only the reward
    assert torch.allclose(targets, torch.tensor([2.0, 1.5, 1.0]))


def test_advantage_weights_are_exp_of_advantage_over_temperature_capped():
    q_values = torch.tensor([[1.0, 3.0], [1.0, 3.0], [0.0, 20.0]])
    probabilities = torch.full((3, 2), 0.5)  # V = 2, 2, 10
    weights, advantages = advantage_weights(
        q_values, torch.tensor([1, 0, 1]), probabilities, temperature=2.0, max_weight=20.0
    )
    assert torch.allclose(advantages, torch.tensor([1.0, -1.0, 10.0]))
    assert torch.allclose(weights[:2], torch.exp(torch.tensor([0.5, -0.5])))
    assert float(weights[2]) == pytest.approx(20.0)  # exp(5) = 148 is capped


def test_a_huge_advantage_gives_the_cap_not_infinity():
    weights, _ = advantage_weights(
        torch.tensor([[0.0, 1e6]]), torch.tensor([1]), torch.tensor([[1.0, 0.0]]), temperature=1.0, max_weight=20.0
    )
    assert torch.isfinite(weights).all()
    assert float(weights[0]) == pytest.approx(20.0)


def test_sample_actions_inverts_the_cdf_at_each_uniform():
    probabilities = np.tile([0.2, 0.5, 0.3], (5, 1))
    uniforms = np.array([0.0, 0.1999, 0.2, 0.6999, 0.7])
    assert sample_actions(probabilities, uniforms).tolist() == [0, 0, 1, 1, 2]


def test_sample_actions_never_returns_an_action_past_the_last():
    probabilities = np.array([[0.5, 0.49999997]], dtype=np.float32)  # rounding: sums to just under 1
    assert sample_actions(probabilities, np.array([0.99999999])).tolist() == [1]


def test_sample_actions_follows_the_probabilities_on_average():
    draws = 100_000
    probabilities = np.tile([0.1, 0.6, 0.3], (draws, 1))
    actions = sample_actions(probabilities, np.random.default_rng(0).random(draws))
    assert np.bincount(actions, minlength=3) / draws == pytest.approx([0.1, 0.6, 0.3], abs=0.01)


def test_policy_entropy():
    assert policy_entropy(np.array([[0.5, 0.5], [1.0, 0.0]])) == pytest.approx([math.log(2), 0.0])


def test_actor_learns_to_prefer_the_action_that_pays_more():
    """One state, two actions: action 1 always earns 1, action 0 earns 0, and every episode ends at once."""
    config = AWACConfig(batch_size=32, critic_lr=1e-2, actor_lr=1e-2, target_update_every=10)
    agent = AWACAgent(observation_size=2, n_actions=2, config=config, init_seed=0)
    observation = np.array([0.5, -0.5], dtype=np.float32)
    for _ in range(50):
        for action in (0, 1):
            agent.store(observation, action, float(action), observation, terminated=True)
    probability_before = agent.probabilities(observation[np.newaxis])[0, 1]

    rng = np.random.default_rng(0)
    for _ in range(300):
        agent.update(rng)

    assert agent.probabilities(observation[np.newaxis])[0, 1] > 0.95 > probability_before
    with torch.no_grad():
        q_values = agent.critic(torch.as_tensor(observation).unsqueeze(0))[0]
    assert q_values.tolist() == pytest.approx([0.0, 1.0], abs=0.05)  # no bootstrap at a terminal: Q = reward


def test_building_the_agent_leaves_torch_random_numbers_alone():
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    AWACAgent(N_FEATURES, 3, AWACConfig(), init_seed=0)
    assert torch.equal(torch.rand(3), expected)


@pytest.fixture(scope="module")
def b_run(tmp_path_factory):
    """B (Double DQN) with the shared settings: its inner seeds are compared, and its buffer is logged data."""
    out_dir = tmp_path_factory.mktemp("b")
    train_b(dataclasses.replace(OuterConfig(), **SHARED_SETTINGS), SMALL_CONFIG, seed=0, out_dir=out_dir)
    return out_dir


@pytest.fixture(scope="module")
def awac_run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("awac")
    train(AWAC_CONFIG, SMALL_CONFIG, seed=0, out_dir=out_dir)
    return out_dir


def read_log(out_dir) -> list[dict[str, str]]:
    with open(out_dir / "train_log.csv", newline="") as file:
        return list(csv.DictReader(file))


def test_training_writes_model_checkpoints_log_buffer_and_metadata(awac_run):
    rows = read_log(awac_run)
    assert len(rows) == 2 * 2  # rounds * envs
    for row in rows:
        assert int(row["inner_seed"]) >= 1_000  # never a test seed
        assert sum(int(row[f"a{action}"]) for action in range(3)) == SMALL_CONFIG.n_blocks
        assert 0.0 <= float(row["entropy"]) <= math.log(3) + 1e-6
        assert 0.0 <= float(row["auc"]) <= 1.0

    model = torch.load(awac_run / "model.pt", weights_only=True)
    assert model["algorithm"] == "awac"
    assert tuple(model["outer_config"]["lr_levels"]) == LR_LEVELS
    checkpoints = sorted(path.name for path in (awac_run / "checkpoints").iterdir())
    assert checkpoints == ["round_00.pt", "round_01.pt"]

    buffer = np.load(awac_run / "replay_buffer.npz")
    episodes = 2 * 2
    assert len(buffer["actions"]) == episodes * SMALL_CONFIG.n_blocks  # one transition per step taken
    meta = json.loads((awac_run / "train_meta.json").read_text())
    assert meta["algorithm"] == "awac" and meta["inner_runs"] == episodes and meta["offline_transitions"] == 0
    # Learning starts once 10 transitions are in: n-step 3 delays the first ones, so that's at round 0's
    # last step (2 updates), then 2 updates at each of round 1's 5 steps
    assert meta["gradient_steps"] == 2 + 2 * SMALL_CONFIG.n_blocks


def test_same_seed_trains_on_the_same_inner_seeds_as_b(awac_run, b_run):
    assert [row["inner_seed"] for row in read_log(awac_run)] == [row["inner_seed"] for row in read_log(b_run)]


def test_training_is_reproducible(awac_run, tmp_path):
    train(AWAC_CONFIG, SMALL_CONFIG, seed=0, out_dir=tmp_path)
    first = torch.load(awac_run / "model.pt", weights_only=True)
    second = torch.load(tmp_path / "model.pt", weights_only=True)
    for networks in ("actor_state_dict", "critic_state_dict"):
        for parameter_name, tensor in first[networks].items():
            assert torch.equal(second[networks][parameter_name], tensor), parameter_name
    assert read_log(tmp_path) == read_log(awac_run)


def test_controller_drives_a_run_as_its_actor_drives_outer_env(awac_run):
    """Driving OuterEnv with the actor's most probable actions gives the same run as the controller."""
    controller = AWACController(str(awac_run / "model.pt"), SMALL_CONFIG)
    assert controller.action_set.lr_is_level and len(controller.actions) == 3
    history = run_episode(3, controller, SMALL_CONFIG)

    outer_env = OuterEnv(SMALL_CONFIG, epsilon_levels=(0.1,), lr_levels=LR_LEVELS)
    observation, _ = outer_env.reset(options={"inner_seed": 3})
    results = []
    terminated = False
    while not terminated:
        action = int(controller.probabilities(observation).argmax())
        observation, _, terminated, _, info = outer_env.step(action)
        results.append(info["result"])
    outer_env.close()
    assert [(result.eval_score, result.lr) for result in results] == [
        (result.eval_score, result.lr) for result in history[1:]
    ]
    for result in history[1:]:
        assert any(result.lr == pytest.approx(level, rel=1e-12) for level in LR_LEVELS)


def test_ensemble_of_one_model_twice_acts_like_the_model(awac_run):
    model = str(awac_run / "model.pt")
    single = run_episode(3, AWACController(model, SMALL_CONFIG), SMALL_CONFIG)
    doubled = run_episode(3, AWACController((model, model), SMALL_CONFIG), SMALL_CONFIG)
    assert [result.eval_score for result in single] == [result.eval_score for result in doubled]


def test_controller_refuses_a_b_model_and_another_inner_config(awac_run):
    with pytest.raises(ValueError, match="not an AWAC model"):
        AWACController(str(GOLDEN_DIR / "outer_model.pt"), SMALL_CONFIG)
    with pytest.raises(ValueError, match="different InnerConfig"):
        AWACController(str(awac_run / "model.pt"), dataclasses.replace(SMALL_CONFIG, n_blocks=4))


OFFLINE_UPDATES = 40


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory, b_run):
    out_dir = tmp_path_factory.mktemp("awac_offline")
    config = dataclasses.replace(AWAC_CONFIG, rounds=0, offline_updates=OFFLINE_UPDATES)
    train(config, SMALL_CONFIG, seed=0, out_dir=out_dir, offline_data=b_run / "replay_buffer.npz")
    return out_dir


def test_offline_only_training_learns_from_logged_data_without_running_a(offline_run, b_run):
    meta = json.loads((offline_run / "train_meta.json").read_text())
    logged = np.load(b_run / "replay_buffer.npz")
    assert meta["offline_transitions"] == len(logged["actions"]) == 2 * 2 * SMALL_CONFIG.n_blocks
    assert (meta["inner_runs"], meta["transitions"], meta["gradient_steps"]) == (0, 0, OFFLINE_UPDATES)
    assert read_log(offline_run) == []  # header only

    final = torch.load(offline_run / "model.pt", weights_only=True)
    pretrained = torch.load(offline_run / "checkpoints" / "pretrained.pt", weights_only=True)
    for parameter_name, tensor in final["actor_state_dict"].items():
        assert torch.equal(pretrained["actor_state_dict"][parameter_name], tensor)

    kept = np.load(offline_run / "replay_buffer.npz")
    for name in ("observations", "actions", "rewards", "next_observations", "terminated"):
        assert np.array_equal(kept[name], logged[name]), name


def test_offline_data_then_rounds_keeps_learning_from_the_first_step(b_run, tmp_path):
    offline_updates = 20
    config = dataclasses.replace(AWAC_CONFIG, rounds=1, offline_updates=offline_updates)
    train(config, SMALL_CONFIG, seed=0, out_dir=tmp_path, offline_data=b_run / "replay_buffer.npz")
    meta = json.loads((tmp_path / "train_meta.json").read_text())
    # The 20 logged transitions already pass learning_starts (10), so all 5 steps of the round learn
    assert meta["gradient_steps"] == offline_updates + 2 * SMALL_CONFIG.n_blocks
    assert len(np.load(tmp_path / "replay_buffer.npz")["actions"]) == 20 + 2 * SMALL_CONFIG.n_blocks
    assert (tmp_path / "checkpoints" / "pretrained.pt").exists()
    assert (tmp_path / "checkpoints" / "round_00.pt").exists()


@pytest.mark.parametrize("change, message", [
    (dict(n_step=1), "n-step"),
    (dict(lr_levels=None), "action list"),
    (dict(gamma=0.9), "gamma"),
])
def test_offline_data_must_match_how_this_run_learns(b_run, tmp_path, change, message):
    config = dataclasses.replace(AWAC_CONFIG, rounds=0, offline_updates=1, **change)
    with pytest.raises(ValueError, match=message):
        train(config, SMALL_CONFIG, seed=0, out_dir=tmp_path, offline_data=b_run / "replay_buffer.npz")
    assert not (tmp_path / "model.pt").exists()  # refused before writing anything


def test_offline_data_from_another_inner_config_is_refused(b_run, tmp_path):
    config = dataclasses.replace(AWAC_CONFIG, rounds=0, offline_updates=1)
    with pytest.raises(ValueError, match="InnerConfig"):
        train(config, dataclasses.replace(SMALL_CONFIG, n_blocks=4), seed=0, out_dir=tmp_path,
              offline_data=b_run / "replay_buffer.npz")


def test_nothing_to_learn_from_is_refused(tmp_path):
    with pytest.raises(ValueError, match="offline data"):
        train(dataclasses.replace(AWAC_CONFIG, rounds=0), SMALL_CONFIG, seed=0, out_dir=tmp_path)


def test_command_line_trains_then_evaluates_into_dac_run_format(tmp_path):
    run_module("dac.outer_awac", ["train", "--name", "cli", "--envs", "2", "--rounds", "1", *SMALL_CONFIG_FLAGS],
               tmp_path)
    run_module(
        "dac.outer_awac",
        ["evaluate", "--model", "results/outer/cli/model.pt", "--seeds", "0:2", "--workers", "2",
         "--name", "cli_eval", *SMALL_CONFIG_FLAGS],
        tmp_path,
    )
    csv_path = tmp_path / "results" / "cli_eval.csv"
    with open(csv_path, newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == CSV_COLUMNS
    assert {row["controller"] for row in rows} == {"awac"}
    assert len(rows) == 2 * (SMALL_CONFIG.n_blocks + 1)  # seeds x blocks 0..n_blocks

    results = load_results(csv_path)  # dac.report reads it as it reads dac.run's files
    assert sorted(results.scores) == [0, 1]
    meta = json.loads(csv_path.with_suffix(".json").read_text())
    dac_run_keys = {"name", "config", "controller", "controller_args", "seeds", "run_wall_seconds",
                    "batch_wall_seconds", "workers", "timestamp_utc", "versions", "arguments"}
    assert set(meta) == dac_run_keys
    assert meta["controller_args"] == {"model": "results/outer/cli/model.pt"}
