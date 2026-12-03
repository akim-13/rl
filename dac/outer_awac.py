"""Outer agent B trained with AWAC (advantage-weighted actor-critic) instead of Double DQN.

AWAC (Nair et al., 2020) learns two networks. The critic Q(s, a) is fitted much as B's
Q-network is (replay buffer, n-step targets, Huber loss, a target copy refreshed every
target_update_every updates) except for what it bootstraps from. Double DQN values the
next state by the action the online network rates best; AWAC values it by averaging the
target network's Q-values over the actor's own policy, sum_a' pi(a' | s') Q_target(s', a').
So the critic estimates how good the current policy is rather than how good the best
action might be, and an average can never exceed the max that makes 1-step DQN targets
overestimate.

The actor pi(a | s) is a softmax over B's actions, trained by weighted maximum likelihood
on the actions stored in the replay buffer. Each stored action is weighted by
exp(A(s, a) / temperature), capped at max_weight, where A(s, a) = Q(s, a) - V(s) and
V(s) = sum_a' pi(a' | s) Q(s, a'): actions that did better than the policy's average are
imitated more, worse ones less. A small temperature makes the actor nearly greedy on the
critic; a large one makes it copy whatever actions the buffer holds. Since the actor only
ever raises the probability of actions that are in the buffer, it stays close to the data,
which is what lets AWAC start from logged transitions without trusting the critic on
actions the data never tried.

Everything except the learning rule is the same as for B (dac.outer_dqn): OuterEnv, the
action sets (--lr-levels, --epsilon-levels, --period-levels), the training budget (--envs
x --rounds runs of A), the inner training seeds (a given --seed draws the same inner seeds
in the same order as B with that seed), n-step transitions (--n-step) and the replay
buffer. B explores with a decaying epsilon; the AWAC agent samples its actions from pi, so
it explores as much as the actor is unsure.

Logged data (--offline-data) is the replay_buffer.npz of an earlier dac.outer_dqn or
dac.outer_awac run, with that run's train_meta.json next to it; its InnerConfig, gamma,
n-step and actions must match this run's. The agent first takes --offline-updates gradient
steps on the logged data alone and saves checkpoints/pretrained.pt, then the online rounds
add their transitions to the same buffer. With --rounds 0 it stops after the offline
phase, so no run of A is spent on training.

Examples:
    python -m dac.outer_awac train --name awac_lronly_s0 --seed 0 --envs 11 --rounds 36 \\
        --n-step 10 --lr-levels 3e-5,1e-4,1e-3 --epsilon-levels 0.1
    python -m dac.outer_awac train --name awac_offline_e3 --rounds 0 --n-step 10 \\
        --lr-levels 3e-5,1e-4,1e-3 --epsilon-levels 0.1 \\
        --offline-data results/outer/e3_lronly_s0/replay_buffer.npz
then run the actor greedily on the validation seeds. This writes results/<name>.csv and
.json in dac.run's format, so dac.report and scripts/compare.py read them as they are:
    python -m dac.outer_awac evaluate --model results/outer/awac_lronly_s0/model.pt \\
        --seeds 30:60 --workers 12 --name val_awac_lronly_s0
"""

import argparse
import copy
import csv
import dataclasses
import json
import math
import multiprocessing
import platform
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from dac.controllers import DEFAULT_EPS_MULTS, DEFAULT_LR_MULTS, ActionSet, Choice, run_episode
from dac.dqn import QNetwork, ReplayBuffer, make_q_network
from dac.inner import BlockResult, InnerConfig, InnerRun
from dac.outer_dqn import (
    CHECKPOINT_DIR,
    FIRST_RESET_SEED_PER_B_SEED,
    METADATA_FILE,
    OUTER_DIR,
    REPLAY_BUFFER_ARRAYS,
    TRAIN_LOG_FILE,
    OuterConfig,
    Progress,
    RandomStreams,
    Transition,
    actions_for_meta,
    check_every_env_finished,
    config_metadata,
    current_observation,
    inner_config_from_saved,
    make_parallel_envs,
    n_step_transitions_ready,
    outer_action_set,
    parse_levels,
    parse_periods,
    saved_action_set,
    transition_of_env,
)
from dac.outer_env import N_FEATURES
from dac.run import CSV_COLUMNS, RESULTS_DIR, config_with_overrides, parse_seed_range

ALGORITHM = "awac"  # saved in model.pt and written as the controller name in evaluation results
MODEL_FILE = "model.pt"
REPLAY_BUFFER_FILE = "replay_buffer.npz"
PRETRAINED_CHECKPOINT = "pretrained.pt"
# Close to the 11,561 gradient steps B takes in a whole default training run
DEFAULT_OFFLINE_UPDATES = 10_000
LOSS_WINDOW = 500  # updates averaged for the first and last loss printed after the offline phase


@dataclass(frozen=True)
class AWACConfig:
    n_envs: int = 11              # OuterEnvs (inner training runs) stepped in parallel, as for B
    rounds: int = 36              # one episode per env per round; 0 learns from logged data only
    hidden: tuple[int, ...] = (64, 64)  # for both networks
    gamma: float = 0.99
    critic_lr: float = 5e-4       # B's learning rate, so the critic is trained like B's Q-network
    actor_lr: float = 5e-4
    buffer_size: int = 50_000     # a default run's transitions plus up to 38,120 logged ones; nothing is dropped
    batch_size: int = 64
    learning_starts: int = 330    # transitions in the buffer before the first gradient step
    updates_per_step: int = 11    # each update is one critic step and one actor step
    target_update_every: int = 250
    grad_clip: float = 10.0
    n_step: int = 1               # rewards summed before bootstrapping; 1 is plain one-step targets
    epsilon_levels: tuple[float, ...] | None = None  # as in OuterConfig
    lr_levels: tuple[float, ...] | None = None
    period_levels: tuple[int, ...] | None = None
    dueling: bool = False         # dueling heads for the critic
    # lambda in Nair et al. (2020): the weights are exp(A / temperature). B's rewards are a fraction
    # of 500 per block, so the critic's advantages are small: after offline training on
    # e3_lronly_s0's buffer, mean |A| was 0.29. At 1.0 a typical weight is then exp(0.29) or
    # exp(-0.29), close to 1, and the actor mostly copies the buffer's actions, exploration included;
    # at 0.1 it is about 18 or 0.05, and 0.2% of weights hit the cap. Tune on the validation seeds.
    temperature: float = 0.1
    max_weight: float = 20.0      # cap on one action's weight in the actor's loss
    offline_updates: int = 0      # gradient steps on logged data before the first round

    def __post_init__(self) -> None:
        if self.n_step < 1:
            raise ValueError("n_step must be at least 1")
        if self.rounds < 0 or self.offline_updates < 0:
            raise ValueError("rounds and offline_updates can't be negative")
        if self.temperature <= 0 or self.max_weight <= 0:
            raise ValueError("temperature and max_weight must be positive")


def environment_config(config: AWACConfig) -> OuterConfig:
    """B's OuterConfig with this run's environment settings.

    The dac.outer_dqn helpers that build the parallel OuterEnvs and the action set read
    only these fields, so the AWAC agent's environment is built by exactly B's code.
    """
    return dataclasses.replace(
        OuterConfig(),
        n_envs=config.n_envs,
        rounds=config.rounds,
        gamma=config.gamma,
        n_step=config.n_step,
        epsilon_levels=config.epsilon_levels,
        lr_levels=config.lr_levels,
        period_levels=config.period_levels,
    )


def policy_values(q_values: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
    """V(s) = sum_a pi(a | s) Q(s, a) for each row of two (batch, n_actions) tensors."""
    return (probabilities * q_values).sum(dim=1)


def critic_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q_target: torch.Tensor,
    next_probabilities: torch.Tensor,
    bootstrap_discount: float,
) -> torch.Tensor:
    """The critic's targets: reward + bootstrap_discount * V(s'), valuing s' under the actor's policy.

    next_q_target (target critic) and next_probabilities (actor) are (batch, n_actions) at
    the next state. With n-step transitions the reward is already the discounted n-step
    sum and bootstrap_discount is gamma^n. As in dac.dqn.td_targets, only a real terminal
    drops the bootstrap term.
    """
    next_values = policy_values(next_q_target, next_probabilities)
    return rewards + bootstrap_discount * (1.0 - terminated) * next_values


def advantage_weights(
    q_values: torch.Tensor,
    actions: torch.Tensor,
    probabilities: torch.Tensor,
    temperature: float,
    max_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each taken action's weight in the actor's loss, min(exp(A / temperature), max_weight), and A.

    A(s, a) = Q(s, a) - V(s) is how much better the taken action looks to the critic than
    the policy's average. Capping the exponent before exp gives the same weights as
    capping afterwards, without overflowing for a huge advantage.
    """
    q_values_of_taken_actions = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
    advantages = q_values_of_taken_actions - policy_values(q_values, probabilities)
    weights = torch.exp(torch.clamp(advantages / temperature, max=math.log(max_weight)))
    return weights, advantages


def sample_actions(probabilities: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """One action per row of (rows, n_actions) probabilities, inverting the row's CDF at its uniform draw.

    The caller draws one uniform per row whatever the probabilities are, so the random
    stream advances the same way however sure the actor is (as epsilon_greedy_actions
    draws its coins for B).
    """
    cumulative = np.cumsum(probabilities, axis=1, dtype=np.float64)
    actions = (cumulative <= uniforms[:, np.newaxis]).sum(axis=1)
    # Rounding can leave the last cumulative value just below 1; a draw above it belongs to the last action
    return np.minimum(actions, probabilities.shape[1] - 1)


def policy_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Entropy in nats of each row's distribution: log(n_actions) if uniform, 0 if one action is certain."""
    logs = np.log(np.where(probabilities > 0, probabilities, 1.0))  # so that 0 * log 0 counts as 0
    return -(probabilities * logs).sum(axis=1)


class PolicyNetwork(QNetwork):
    """The same MLP as B's Q-network, but its outputs are logits: pi(a | s) = softmax(logits)[a]."""


def _gradient_step(
    optimizer: torch.optim.Optimizer, network: torch.nn.Module, loss: torch.Tensor, grad_clip: float
) -> None:
    """Backprop, clip the gradient norm and step, as DQNAgent does."""
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
    optimizer.step()


class AWACAgent:
    """Actor, critic, the critic's target copy, an Adam optimiser for each network, and the replay buffer."""

    def __init__(self, observation_size: int, n_actions: int, config: AWACConfig, init_seed: int) -> None:
        self.n_actions = n_actions
        self.config = config
        # n-step targets bootstrap n steps later, hence gamma^n (as in dac.outer_dqn.make_agent)
        self.bootstrap_discount = config.gamma**config.n_step

        # The initial weights depend only on init_seed, and fork_rng leaves torch's global RNG
        # as it was, as in DQNAgent. Nothing else here draws from torch's RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            self.critic = make_q_network(observation_size, n_actions, config.hidden, config.dueling)
            self.actor = PolicyNetwork(observation_size, n_actions, config.hidden)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_target.requires_grad_(False)  # only updated by copying

        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr, fused=True)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr, fused=True)
        self.buffer = ReplayBuffer(config.buffer_size, observation_size)
        self.n_updates = 0

    def probabilities(self, observations: np.ndarray) -> np.ndarray:
        """pi(. | s) for each row of a (rows, observation_size) array."""
        with torch.no_grad():
            logits = self.actor(torch.as_tensor(observations, dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()

    def policy_value_at(self, observation: np.ndarray) -> float:
        """V(s) for one observation: the return the critic expects the current policy to collect from s."""
        batch = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            probabilities = torch.softmax(self.actor(batch), dim=1)
            return float(policy_values(self.critic(batch), probabilities)[0])

    def store(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        self.buffer.add(observation, action, reward, next_observation, terminated)

    def update(self, rng: np.random.Generator) -> dict[str, float]:
        """One critic step, then one actor step, on the same minibatch sampled with rng; returns diagnostics."""
        batch = self.buffer.sample(self.config.batch_size, rng)
        observations = torch.from_numpy(batch.observations)
        actions = torch.from_numpy(batch.actions)
        critic_statistics = self._critic_step(
            observations,
            actions,
            torch.from_numpy(batch.rewards),
            torch.from_numpy(batch.next_observations),
            torch.from_numpy(batch.terminated),
        )
        # The actor is weighted by the critic it was just given, so both see the same evidence
        actor_statistics = self._actor_step(observations, actions)
        self._count_update_and_refresh_target()
        return {**critic_statistics, **actor_statistics}

    def _critic_step(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_observations: torch.Tensor,
        terminated: torch.Tensor,
    ) -> dict[str, float]:
        # Targets are constants: no gradient flows into the actor or the target critic
        with torch.no_grad():
            next_probabilities = torch.softmax(self.actor(next_observations), dim=1)
            targets = critic_targets(
                rewards, terminated, self.critic_target(next_observations), next_probabilities, self.bootstrap_discount
            )
        q_values_of_taken_actions = self.critic(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_values_of_taken_actions, targets)  # Huber loss, as for B
        _gradient_step(self.critic_optimizer, self.critic, loss, self.config.grad_clip)
        return {"critic_loss": float(loss.detach())}

    def _actor_step(self, observations: torch.Tensor, actions: torch.Tensor) -> dict[str, float]:
        config = self.config
        log_probabilities = torch.log_softmax(self.actor(observations), dim=1)
        # The weights are constants too: the actor imitates the stored actions, it doesn't move the critic
        with torch.no_grad():
            weights, advantages = advantage_weights(
                self.critic(observations), actions, log_probabilities.exp(), config.temperature, config.max_weight
            )
        log_probabilities_of_taken_actions = log_probabilities.gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = -(weights * log_probabilities_of_taken_actions).mean()
        _gradient_step(self.actor_optimizer, self.actor, loss, config.grad_clip)

        weight_was_capped = advantages / config.temperature >= math.log(config.max_weight)
        return {
            "actor_loss": float(loss.detach()),
            "weight_mean": float(weights.mean()),
            "capped_share": float(weight_was_capped.float().mean()),
            "advantage_abs": float(advantages.abs().mean()),
        }

    def _count_update_and_refresh_target(self) -> None:
        self.n_updates += 1
        target_copy_is_due = self.n_updates % self.config.target_update_every == 0
        if target_copy_is_due:
            self.critic_target.load_state_dict(self.critic.state_dict())


def check_offline_data(
    npz_path: Path, config: AWACConfig, inner_config: InnerConfig, action_set: ActionSet
) -> None:
    """ValueError unless the logged data was collected the way this run will learn from it.

    A different InnerConfig, gamma, n-step or action list would give the stored rewards,
    bootstrap discount or action numbers a different meaning.
    """
    metadata_path = Path(npz_path).with_name(METADATA_FILE)
    if not metadata_path.exists():
        raise ValueError(f"{metadata_path} is missing; it records how the logged data was collected")
    metadata = json.loads(metadata_path.read_text())
    saved_outer_config = metadata["outer_config"]
    saved_n_step = saved_outer_config.get("n_step", 1)  # a missing key means the option was off
    this_runs_actions = json.loads(json.dumps(actions_for_meta(action_set)))  # tuples become lists, as in the file

    mismatches = []
    if inner_config_from_saved(metadata) != inner_config:
        mismatches.append("InnerConfig")
    if saved_outer_config["gamma"] != config.gamma:
        mismatches.append(f"gamma ({saved_outer_config['gamma']}, not {config.gamma})")
    if saved_n_step != config.n_step:
        mismatches.append(f"n-step ({saved_n_step}, not {config.n_step})")
    if metadata.get("actions") != this_runs_actions:
        mismatches.append(f"action list ({metadata.get('actions')}, not {this_runs_actions})")
    if mismatches:
        raise ValueError(f"{npz_path} was collected with a different {'; '.join(mismatches)}")


def load_offline_data(agent: AWACAgent, npz_path: Path, config: AWACConfig, inner_config: InnerConfig) -> int:
    """Copy the transitions in a replay_buffer.npz into the agent's buffer, in storage order; returns how many.

    Call check_offline_data first. ValueError if the logged and the new transitions
    together wouldn't fit in the buffer, since the oldest would then be overwritten.
    """
    with np.load(npz_path) as saved:
        arrays = {name: saved[name] for name in REPLAY_BUFFER_ARRAYS}  # an .npz rereads an array on every lookup
    n_logged = len(arrays["actions"])
    if arrays["observations"].shape[1] != N_FEATURES:
        raise ValueError(f"{npz_path} has {arrays['observations'].shape[1]} observation features, not {N_FEATURES}")
    n_new = config.rounds * config.n_envs * inner_config.n_blocks
    if n_logged + n_new > config.buffer_size:
        raise ValueError(f"{n_logged} logged + {n_new} new transitions don't fit in a buffer of {config.buffer_size}")
    for position in range(n_logged):
        agent.store(
            arrays["observations"][position],
            int(arrays["actions"][position]),
            float(arrays["rewards"][position]),
            arrays["next_observations"][position],
            bool(arrays["terminated"][position]),
        )
    return n_logged


def save_model(path: Path, agent: AWACAgent, config: AWACConfig, inner_config: InnerConfig, seed: int) -> None:
    """Save both networks plus what AWACController needs to rebuild the actions and check InnerConfig."""
    torch.save(
        {
            "algorithm": ALGORITHM,  # dac.outer_dqn's models have no such key, so the two can't be mixed up
            "actor_state_dict": agent.actor.state_dict(),
            "critic_state_dict": agent.critic.state_dict(),
            "outer_config": dataclasses.asdict(config),
            "inner_config": dataclasses.asdict(inner_config),
            "lr_mults": list(DEFAULT_LR_MULTS),    # unused when outer_config has lr_levels
            "eps_mults": list(DEFAULT_EPS_MULTS),  # unused when outer_config has epsilon_levels
            "seed": seed,
        },
        path,
    )


@dataclass
class AWACRoundRecord:
    """One round, i.e. one episode in every env."""

    inner_seeds: list[int]
    first_observations: np.ndarray  # (n_envs, N_FEATURES), block-0 observations
    episode_returns: np.ndarray     # (n_envs,), undiscounted return per env
    action_counts: np.ndarray       # (n_envs, n_actions)
    entropy_sums: np.ndarray        # (n_envs,), entropy of pi summed over the env's decisions
    updates: list[dict[str, float]] = field(default_factory=list)


@dataclass
class _AWACTraining:
    """State shared by one training run of the AWAC agent."""

    config: AWACConfig
    inner_config: InnerConfig
    seed: int
    action_set: ActionSet
    agent: AWACAgent
    random_streams: RandomStreams
    progress: Progress
    offline_data: Path | None = None
    offline_transitions: int = 0
    envs: gym.vector.VectorEnv | None = None  # made after the offline phase, and only if there are rounds

    @property
    def n_actions(self) -> int:
        return len(self.action_set.pairs)


def train(
    config: AWACConfig, inner_config: InnerConfig, seed: int, out_dir: Path, offline_data: Path | None = None
) -> None:
    """Train the AWAC agent. Writes model.pt (final networks), checkpoints/, train_log.csv,
    replay_buffer.npz and train_meta.json to out_dir.

    checkpoints/ holds pretrained.pt (after the offline phase, if it had updates) and
    round_<NN>.pt (after each round, numbered as train_log.csv's round column).
    """
    if offline_data is None and (config.rounds == 0 or config.offline_updates > 0):
        raise ValueError("rounds 0 or offline_updates > 0 need offline data")
    action_set = outer_action_set(environment_config(config), inner_config)
    if offline_data is not None:
        check_offline_data(offline_data, config, inner_config, action_set)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CHECKPOINT_DIR).mkdir(exist_ok=True)
    training = _AWACTraining(
        config=config,
        inner_config=inner_config,
        seed=seed,
        action_set=action_set,
        agent=AWACAgent(N_FEATURES, len(action_set.pairs), config, init_seed=seed),
        random_streams=RandomStreams.from_seed(seed),
        progress=Progress(total_steps=config.rounds * inner_config.n_blocks),
        offline_data=offline_data,
    )
    started = time.perf_counter()
    if offline_data is not None:
        training.offline_transitions = load_offline_data(training.agent, offline_data, config, inner_config)
        if config.offline_updates > 0:
            _pretrain_offline(training, out_dir)
    _run_online_phase(training, out_dir, started)
    if config.rounds == 0:
        # Otherwise model.pt was written after the last round
        save_model(out_dir / MODEL_FILE, training.agent, config, inner_config, seed)
    _save_replay_buffer(out_dir / REPLAY_BUFFER_FILE, training.agent.buffer)
    _write_metadata(out_dir / METADATA_FILE, training, wall_seconds=time.perf_counter() - started)


def _pretrain_offline(training: _AWACTraining, out_dir: Path) -> None:
    """offline_updates gradient steps on the logged data alone, then checkpoints/pretrained.pt."""
    config = training.config
    started = time.perf_counter()
    updates = _gradient_steps(training, config.offline_updates)
    save_model(out_dir / CHECKPOINT_DIR / PRETRAINED_CHECKPOINT, training.agent, config, training.inner_config,
               training.seed)
    first, last = updates[:LOSS_WINDOW], updates[-LOSS_WINDOW:]
    print(
        f"offline: {config.offline_updates} updates on {training.offline_transitions} logged transitions: "
        f"critic loss {_mean_of(first, 'critic_loss'):.4f}->{_mean_of(last, 'critic_loss'):.4f} "
        f"actor loss {_mean_of(first, 'actor_loss'):.4f}->{_mean_of(last, 'actor_loss'):.4f} "
        f"mean |A| {_mean_of(last, 'advantage_abs'):.3f} weight mean {_mean_of(last, 'weight_mean'):.2f} "
        f"(capped {_mean_of(last, 'capped_share'):.1%}) | {time.perf_counter() - started:.0f} s",
        flush=True,
    )


def _run_online_phase(training: _AWACTraining, out_dir: Path, started: float) -> None:
    """All the rounds, learning as they go. Writes train_log.csv even when there are no rounds."""
    with open(out_dir / TRAIN_LOG_FILE, "w", newline="") as log_file:
        write_log_header(log_file, training.n_actions)
        if training.config.rounds == 0:
            return
        training.envs = make_parallel_envs(environment_config(training.config), training.inner_config)
        try:
            _run_all_rounds(training, log_file, out_dir, started)
        finally:
            training.envs.close()


def _run_all_rounds(training: _AWACTraining, log_file: TextIO, out_dir: Path, started: float) -> None:
    reference_observation = None
    for round_index in range(training.config.rounds):
        record = _run_round(training, round_index)
        if reference_observation is None:
            # Sanity check always uses the same point: round 0's first block-0 observation (as for B)
            reference_observation = record.first_observations[0]
        write_log_rows(log_file, round_index, record, training.inner_config)
        log_file.flush()
        _save_round_models(out_dir, round_index, training)
        _print_round_summary(round_index, record, training, reference_observation, started)


def _run_round(training: _AWACTraining, round_index: int) -> AWACRoundRecord:
    """One lockstep episode in every env; stores the transitions and trains the agent as it goes."""
    config, agent, progress = training.config, training.agent, training.progress
    observations, record = _start_round(training, round_index)
    episode_steps: list[list[Transition]] = [[] for _ in range(config.n_envs)]

    for _ in range(training.inner_config.n_blocks):
        probabilities = agent.probabilities(observations)
        actions = sample_actions(probabilities, training.random_streams.explore.random(config.n_envs))
        next_observations, rewards, terminated, _, _ = training.envs.step(actions)
        for env in range(config.n_envs):
            step = transition_of_env(env, observations, actions, rewards, next_observations, terminated)
            episode_steps[env].append(step)
            progress.transitions += _store_ready_transitions(agent, episode_steps[env], config)
            record.action_counts[env, actions[env]] += 1
        record.entropy_sums += policy_entropy(probabilities)
        # Counts logged transitions too, so after an offline phase learning goes on from the first step
        if len(agent.buffer) >= config.learning_starts:
            record.updates.extend(_gradient_steps(training, config.updates_per_step))
        record.episode_returns += rewards
        observations = next_observations
        progress.step += 1

    check_every_env_finished(terminated)
    return record


def _start_round(training: _AWACTraining, round_index: int) -> tuple[np.ndarray, AWACRoundRecord]:
    """Reset every env for a new round; returns the block-0 observations and an empty record.

    Only the first round's reset is seeded, as in dac.outer_dqn.start_round, which is
    why a given --seed trains on the same inner seeds as B with that seed.
    """
    n_envs = training.config.n_envs
    reset_seed = training.seed * FIRST_RESET_SEED_PER_B_SEED if round_index == 0 else None
    observations, info = training.envs.reset(seed=reset_seed)
    record = AWACRoundRecord(
        inner_seeds=np.asarray(info["inner_seed"]).tolist(),
        first_observations=observations,
        episode_returns=np.zeros(n_envs),
        action_counts=np.zeros((n_envs, training.n_actions), dtype=int),
        entropy_sums=np.zeros(n_envs),
    )
    return observations, record


def _store_ready_transitions(agent: AWACAgent, episode_steps: list[Transition], config: AWACConfig) -> int:
    """Store the n-step transitions the latest step completed; returns the count."""
    ready = n_step_transitions_ready(episode_steps, config.n_step, config.gamma)
    for transition in ready:
        agent.store(transition.observation, transition.action, transition.reward,
                    transition.next_observation, transition.terminated)
    return len(ready)


def _gradient_steps(training: _AWACTraining, count: int) -> list[dict[str, float]]:
    replay_rng = training.random_streams.replay
    return [training.agent.update(replay_rng) for _ in range(count)]


def _mean_of(updates: list[dict[str, float]], key: str) -> float:
    return float(np.mean([update[key] for update in updates]))


def write_log_header(log_file: TextIO, n_actions: int) -> None:
    """B's train_log.csv columns, with the actor's mean entropy where B has its epsilon."""
    columns = ["round", "env", "inner_seed", "entropy", "auc"] + [f"a{action}" for action in range(n_actions)]
    csv.writer(log_file).writerow(columns)


def write_log_rows(log_file: TextIO, round_index: int, record: AWACRoundRecord, inner_config: InnerConfig) -> None:
    """One row per env: its inner seed, the mean entropy of pi over its decisions, AUC and action counts."""
    log = csv.writer(log_file)
    aucs = record.episode_returns / inner_config.n_blocks
    mean_entropies = record.entropy_sums / inner_config.n_blocks
    for env, inner_seed in enumerate(record.inner_seeds):
        log.writerow([round_index, env, inner_seed, f"{mean_entropies[env]:.4f}", f"{aucs[env]:.6f}",
                      *record.action_counts[env].tolist()])


def _save_round_models(out_dir: Path, round_index: int, training: _AWACTraining) -> None:
    """model.pt is always the latest networks; checkpoints/ keeps one per round."""
    model_path = out_dir / MODEL_FILE
    save_model(model_path, training.agent, training.config, training.inner_config, training.seed)
    shutil.copyfile(model_path, out_dir / CHECKPOINT_DIR / f"round_{round_index:02d}.pt")


def _print_round_summary(
    round_index: int,
    record: AWACRoundRecord,
    training: _AWACTraining,
    reference_observation: np.ndarray,
    started: float,
) -> None:
    config, n_blocks = training.config, training.inner_config.n_blocks
    aucs = record.episode_returns / n_blocks
    mean_entropy = record.entropy_sums.mean() / n_blocks
    if record.updates:
        update_text = (
            f"critic loss {_mean_of(record.updates, 'critic_loss'):.4f} "
            f"weight mean {_mean_of(record.updates, 'weight_mean'):.2f} "
            f"(capped {_mean_of(record.updates, 'capped_share'):.1%}) "
        )
    else:
        update_text = "no updates yet "
    # Rewards are in [0, 1], so no discounted return can exceed this; a bigger V is an overestimate
    highest_possible_return = sum(config.gamma**block for block in range(n_blocks))
    value_at_block_0 = training.agent.policy_value_at(reference_observation)
    print(
        f"round {round_index + 1}/{config.rounds}: entropy {mean_entropy:.2f} of {math.log(training.n_actions):.2f} "
        f"AUC mean {aucs.mean():.3f} (min {aucs.min():.3f}, max {aucs.max():.3f}) {update_text}"
        f"V at block 0 {value_at_block_0:.2f} (true value at most {highest_possible_return:.2f}) "
        f"| {time.perf_counter() - started:.0f} s",
        flush=True,
    )


def _save_replay_buffer(path: Path, buffer: ReplayBuffer) -> None:
    """Only the filled part of each array, in storage order: B's format, so either can be --offline-data."""
    filled = len(buffer)
    np.savez(path, **{name: getattr(buffer, name)[:filled] for name in REPLAY_BUFFER_ARRAYS})


def _write_metadata(path: Path, training: _AWACTraining, wall_seconds: float) -> None:
    config = training.config
    metadata = {
        **config_metadata(training.seed, config, training.inner_config),
        "algorithm": ALGORITHM,
        "actions": actions_for_meta(training.action_set),
        "offline_data": None if training.offline_data is None else str(training.offline_data),
        "offline_transitions": training.offline_transitions,
        "inner_runs": config.rounds * config.n_envs,
        "transitions": training.progress.transitions,  # new ones, collected in the rounds
        "gradient_steps": training.agent.n_updates,
        "wall_seconds": wall_seconds,
        "versions": {"torch": torch.__version__, "gymnasium": gym.__version__, "numpy": np.__version__},
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def load_actor(model: str, config: InnerConfig) -> tuple[PolicyNetwork, ActionSet]:
    """The actor and action set saved in an AWAC model.pt; ValueError for another kind of model or InnerConfig."""
    checkpoint = torch.load(model, weights_only=True)
    if checkpoint.get("algorithm") != ALGORITHM:
        raise ValueError(f"{model} is not an AWAC model (dac.outer_dqn models are evaluated with dac.run)")
    if inner_config_from_saved(checkpoint) != config:
        raise ValueError(f"{model} was trained with a different InnerConfig than the one given")
    outer_config = checkpoint["outer_config"]
    action_set = saved_action_set(outer_config, checkpoint["lr_mults"], checkpoint["eps_mults"])
    actor = PolicyNetwork(N_FEATURES, len(action_set.pairs), tuple(outer_config["hidden"]))
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    return actor, action_set


class AWACController:
    """The trained actor acting greedily (its most probable action), with the same interface as the other controllers.

    `model` can also be several model files (different seeds, or the last few round
    checkpoints). Then the action with the highest mean probability over the actors is
    taken, as LearnedController averages Q-values over B networks.
    """

    def __init__(self, model: str | Sequence[str], config: InnerConfig) -> None:
        model_paths = [model] if isinstance(model, str) else list(model)
        self.actors = []
        self.action_set = None
        for model_path in model_paths:
            actor, action_set = load_actor(model_path, config)
            if self.action_set is not None and action_set != self.action_set:
                raise ValueError(f"{model_path} has different actions than {model_paths[0]}")
            self.actors.append(actor)
            self.action_set = action_set
        self.actions = self.action_set.pairs

    def probabilities(self, observation: np.ndarray) -> torch.Tensor:
        """pi(. | s) for one observation, averaged over the actors; shape (1, n_actions)."""
        batch = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return torch.stack([torch.softmax(actor(batch), dim=1) for actor in self.actors]).mean(dim=0)

    def __call__(self, run: InnerRun) -> Choice:
        most_probable_action = int(self.probabilities(current_observation(run)).argmax(dim=1)[0])
        return self.action_set.choice(most_probable_action, run)


@dataclass(frozen=True)
class _EvaluationTask:
    seed: int
    models: tuple[str, ...]
    config: InnerConfig


@dataclass(frozen=True)
class _EvaluationOutcome:
    seed: int
    history: list[BlockResult]
    seconds: float


@dataclass
class _EvaluationBatch:
    histories: dict[int, list[BlockResult]] = field(default_factory=dict)
    run_seconds: dict[int, float] = field(default_factory=dict)
    seconds: float = 0.0
    workers: int = 1


def _evaluate_one_seed(task: _EvaluationTask) -> _EvaluationOutcome:
    """One full training run of A with the actor choosing. Top-level so the spawn pool can find it."""
    controller = AWACController(task.models, task.config)
    started = time.perf_counter()
    history = run_episode(task.seed, controller, task.config)
    return _EvaluationOutcome(task.seed, history, time.perf_counter() - started)


def evaluate(
    models: Sequence[str], seeds: list[int], workers: int, config: InnerConfig, name: str, argv: list[str]
) -> None:
    """Run the actor greedily as A's controller on each seed; writes results/<name>.csv and .json like dac.run."""
    tasks = [_EvaluationTask(seed, tuple(models), config) for seed in seeds]
    batch = _EvaluationBatch(workers=max(1, min(workers, len(seeds))))
    print(f"{name}: controller={ALGORITHM} seeds={seeds[0]}..{seeds[-1]} workers={batch.workers}")
    started = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(batch.workers) as pool:
        for outcome in pool.imap_unordered(_evaluate_one_seed, tasks):
            batch.histories[outcome.seed] = outcome.history
            batch.run_seconds[outcome.seed] = outcome.seconds
            learning_scores = [result.eval_score for result in outcome.history[1:]]
            print(
                f"[{len(batch.histories)}/{len(tasks)}] seed {outcome.seed}: final {learning_scores[-1]:.1f}, "
                f"best {max(learning_scores):.1f}, {outcome.seconds:.1f} s",
                flush=True,
            )
    batch.seconds = time.perf_counter() - started

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = RESULTS_DIR / f"{name}.csv", RESULTS_DIR / f"{name}.json"
    _write_results_csv(csv_path, seeds, batch)
    _write_results_metadata(json_path, name, config, models, seeds, batch, argv)
    print(f"wrote {csv_path} and {json_path} ({batch.seconds:.1f} s)")


def _write_results_csv(csv_path: Path, seeds: list[int], batch: _EvaluationBatch) -> None:
    """dac.run's columns and rows, with "awac" as the controller."""
    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for seed in seeds:
            for result in batch.histories[seed]:
                writer.writerow({"controller": ALGORITHM, "seed": seed, **dataclasses.asdict(result)})


def _write_results_metadata(
    json_path: Path,
    name: str,
    config: InnerConfig,
    models: Sequence[str],
    seeds: list[int],
    batch: _EvaluationBatch,
    argv: list[str],
) -> None:
    """dac.run's metadata keys (dac.report reads "config")."""
    metadata = {
        "name": name,
        "config": dataclasses.asdict(config),
        "controller": ALGORITHM,
        "controller_args": {"model": models[0] if len(models) == 1 else list(models)},
        "seeds": seeds,
        "run_wall_seconds": {str(seed): batch.run_seconds[seed] for seed in seeds},
        "batch_wall_seconds": batch.seconds,
        "workers": batch.workers,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
        "arguments": argv,
    }
    with open(json_path, "w") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dac.outer_awac", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="{train,evaluate}")
    _add_train_arguments(commands.add_parser("train", help="train the AWAC agent online, from logged data, or both"))
    _add_evaluate_arguments(commands.add_parser(
        "evaluate", help="run trained actors greedily over seeds; writes results/<name>.csv and .json like dac.run"
    ))
    return parser


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    # The same options as dac.outer_dqn, so that a B run and an AWAC run can differ only in the learning rule
    parser.add_argument("--name", required=True, help="output folder under results/outer/")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the agent (networks, action sampling, replay, inner-seed draws)")
    parser.add_argument("--envs", type=int, default=AWACConfig.n_envs)
    parser.add_argument("--rounds", type=int, default=AWACConfig.rounds,
                        help="0: learn from --offline-data only, without training any run of A")
    parser.add_argument("--n-step", type=int, default=AWACConfig.n_step,
                        help="rewards summed in the critic's targets before bootstrapping (default 1)")
    parser.add_argument("--epsilon-levels", type=parse_levels, default=None, metavar="E1,E2,...",
                        help="absolute epsilon levels instead of multipliers, as in dac.outer_dqn")
    parser.add_argument("--lr-levels", type=parse_levels, default=None, metavar="L1,L2,...",
                        help="absolute learning-rate levels instead of multipliers, as in dac.outer_dqn")
    parser.add_argument("--period-levels", type=parse_periods, default=None, metavar="P1,P2,...",
                        help="each action also sets A's target-copy period, as in dac.outer_dqn")
    parser.add_argument("--dueling", action="store_true", help="dueling heads for the critic")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override an InnerConfig field (repeatable), as in dac.run")
    parser.add_argument("--overwrite", action="store_true")
    # AWAC's own options
    parser.add_argument("--temperature", type=float, default=AWACConfig.temperature,
                        help="lambda in the weights exp(A / lambda): smaller follows the critic more greedily, "
                             "larger copies the buffer's actions more (default %(default)s)")
    parser.add_argument("--max-weight", type=float, default=AWACConfig.max_weight,
                        help="cap on one action's weight in the actor's loss (default %(default)s)")
    parser.add_argument("--actor-lr", type=float, default=AWACConfig.actor_lr, help="(default %(default)s)")
    parser.add_argument("--offline-data", type=Path, default=None, metavar="REPLAY_BUFFER_NPZ",
                        help="logged transitions to start from: an earlier run's replay_buffer.npz, "
                             "with its train_meta.json next to it")
    parser.add_argument("--offline-updates", type=int, default=None,
                        help=f"gradient steps on the logged data before the first round "
                             f"(default {DEFAULT_OFFLINE_UPDATES} with --offline-data)")


def _add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, metavar="MODEL_PT[,MODEL_PT...]",
                        help="an AWAC model.pt or checkpoint; several, comma-separated, average their policies")
    parser.add_argument("--seeds", required=True, type=parse_seed_range, help="A:B means seeds A..B-1")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--name", required=True, help="output file stem under results/")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override an InnerConfig field (repeatable); must match the model's")
    parser.add_argument("--overwrite", action="store_true", help="replace existing result files")


def _awac_config_from_arguments(
    args: argparse.Namespace, parser: argparse.ArgumentParser, inner_config: InnerConfig
) -> AWACConfig:
    """Defaults, but learning starts after one round and takes one update per transition, as for B."""
    if args.offline_updates is not None and args.offline_data is None:
        parser.error("--offline-updates needs --offline-data")
    offline_updates = 0
    if args.offline_data is not None:
        offline_updates = DEFAULT_OFFLINE_UPDATES if args.offline_updates is None else args.offline_updates
    n_envs = args.envs
    return dataclasses.replace(
        AWACConfig(),
        n_envs=n_envs,
        rounds=args.rounds,
        learning_starts=n_envs * inner_config.n_blocks,
        updates_per_step=n_envs,
        n_step=args.n_step,
        epsilon_levels=args.epsilon_levels,
        lr_levels=args.lr_levels,
        period_levels=args.period_levels,
        dueling=args.dueling,
        temperature=args.temperature,
        max_weight=args.max_weight,
        actor_lr=args.actor_lr,
        offline_updates=offline_updates,
    )


def _train_command(args: argparse.Namespace, parser: argparse.ArgumentParser, inner_config: InnerConfig) -> None:
    config = _awac_config_from_arguments(args, parser, inner_config)
    out_dir = OUTER_DIR / args.name
    if (out_dir / MODEL_FILE).exists() and not args.overwrite:
        parser.error(f"{out_dir} already holds a model; pass --overwrite to replace")
    train(config, inner_config, args.seed, out_dir, args.offline_data)
    print(f"wrote {out_dir}/{MODEL_FILE}, {CHECKPOINT_DIR}/, {TRAIN_LOG_FILE}, {REPLAY_BUFFER_FILE}, {METADATA_FILE}")


def _evaluate_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser, inner_config: InnerConfig, argv: list[str]
) -> None:
    models = [path for path in args.model.split(",") if path]
    try:
        AWACController(models, inner_config)  # a wrong model fails here, before any training
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    csv_path, json_path = RESULTS_DIR / f"{args.name}.csv", RESULTS_DIR / f"{args.name}.json"
    existing_files = [str(path) for path in (csv_path, json_path) if path.exists()]
    if existing_files and not args.overwrite:
        parser.error(f"{', '.join(existing_files)} already exist(s); pass --overwrite to replace")
    evaluate(models, args.seeds, args.workers, inner_config, args.name, argv)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        inner_config = config_with_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))
    if args.command == "train":
        _train_command(args, parser, inner_config)
    else:
        _evaluate_command(args, parser, inner_config, argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    main()
