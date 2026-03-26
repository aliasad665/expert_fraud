#!/usr/bin/env python3
"""
Expertise-fraud detection proof of concept.

This script provides:
1) A simplified sequential environment for candidate evaluation.
2) A Q-learning agent that chooses to probe, pass, flag, or escalate.
3) Synthetic data generation and basic evaluation metrics.

Run:
    python3 expert_fraud_poc.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


FEATURE_WEIGHTS: Dict[str, float] = {
    "temporal_compression": 0.17,
    "backfill_burst": 0.14,
    "skill_velocity_mismatch": 0.12,
    "responsibility_inflation": 0.10,
    "cross_field_inconsistency": 0.12,
    "web_trace_asymmetry": 0.10,
    "screening_depth_collapse": 0.14,
    "narrative_instability": 0.11,
}

ACTION_PROBE = 0
ACTION_PASS = 1
ACTION_FLAG = 2
ACTION_ESCALATE = 3

ACTION_NAMES = {
    ACTION_PROBE: "probe",
    ACTION_PASS: "pass",
    ACTION_FLAG: "flag",
    ACTION_ESCALATE: "escalate",
}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass
class Candidate:
    is_fraud: bool
    features: Dict[str, float]


@dataclass
class ExpertFraudEnv:
    """Sequential environment where the agent gathers evidence before deciding."""

    max_probes: int = 3
    initial_visible: int = 3
    rng_seed: int = 42
    rng: random.Random = field(init=False)
    candidate: Candidate | None = field(default=None, init=False)
    observed: Dict[str, float] = field(default_factory=dict, init=False)
    hidden: List[str] = field(default_factory=list, init=False)
    probes_used: int = field(default=0, init=False)
    done: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.rng_seed)

    def _make_candidate(self) -> Candidate:
        is_fraud = self.rng.random() < 0.35
        features: Dict[str, float] = {}

        for name in FEATURE_WEIGHTS:
            if is_fraud:
                base = self.rng.betavariate(4.0, 1.9)
            else:
                base = self.rng.betavariate(1.9, 4.2)
            features[name] = base

        if not is_fraud:
            # Real growth can still create a couple of sharp-looking signals.
            noisy_spikes = self.rng.sample(list(FEATURE_WEIGHTS.keys()), k=2)
            for key in noisy_spikes:
                features[key] = clamp(features[key] + self.rng.uniform(0.12, 0.28))
        else:
            # Fraud cases often show stronger inconsistency between web and screening depth.
            features["web_trace_asymmetry"] = clamp(features["web_trace_asymmetry"] + self.rng.uniform(0.10, 0.22))
            features["screening_depth_collapse"] = clamp(
                features["screening_depth_collapse"] + self.rng.uniform(0.08, 0.22)
            )

        return Candidate(is_fraud=is_fraud, features=features)

    def _risk_score(self) -> float:
        if not self.observed:
            return 0.5
        weighted_sum = 0.0
        total_weight = 0.0
        for name, value in self.observed.items():
            weight = FEATURE_WEIGHTS[name]
            weighted_sum += weight * value
            total_weight += weight
        return weighted_sum / max(total_weight, 1e-9)

    def _state(self) -> Tuple[int, int, int]:
        risk = self._risk_score()
        uncertainty = len(self.hidden) / len(FEATURE_WEIGHTS)
        risk_bin = min(int(risk * 5), 4)
        uncertainty_bin = min(int(uncertainty * 3), 2)
        probe_bin = min(self.probes_used, self.max_probes)
        return risk_bin, uncertainty_bin, probe_bin

    def reset(self) -> Tuple[int, int, int]:
        self.done = False
        self.probes_used = 0
        self.candidate = self._make_candidate()

        all_features = list(FEATURE_WEIGHTS.keys())
        self.rng.shuffle(all_features)
        visible = set(all_features[: self.initial_visible])
        self.observed = {}
        self.hidden = []
        for name in all_features:
            noisy = clamp(self.candidate.features[name] + self.rng.uniform(-0.06, 0.06))
            if name in visible:
                self.observed[name] = noisy
            else:
                self.hidden.append(name)
        return self._state()

    def step(self, action: int) -> Tuple[Tuple[int, int, int], float, bool, Dict[str, float]]:
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")
        if self.candidate is None:
            raise RuntimeError("Environment is not initialized.")

        reward = 0.0
        info: Dict[str, float] = {}
        fraud = self.candidate.is_fraud

        if action == ACTION_PROBE:
            if self.probes_used >= self.max_probes or not self.hidden:
                reward = -0.2
            else:
                key = self.hidden.pop(0)
                revealed = clamp(self.candidate.features[key] + self.rng.uniform(-0.03, 0.03))
                self.observed[key] = revealed
                self.probes_used += 1
                reward = -0.04

        elif action == ACTION_PASS:
            self.done = True
            reward = 0.6 if not fraud else -1.0
        elif action == ACTION_FLAG:
            self.done = True
            reward = 1.0 if fraud else -1.2
        elif action == ACTION_ESCALATE:
            self.done = True
            reward = 0.7 if fraud else -0.4
        else:
            reward = -0.3

        info["risk"] = self._risk_score()
        info["is_fraud"] = float(fraud)
        info["probes_used"] = float(self.probes_used)
        return self._state(), reward, self.done, info


class QLearningAgent:
    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.92,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        rng_seed: int = 123,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(rng_seed)
        self.q: Dict[Tuple[int, int, int], List[float]] = {}
        self.actions = [ACTION_PROBE, ACTION_PASS, ACTION_FLAG, ACTION_ESCALATE]

    def _ensure(self, state: Tuple[int, int, int]) -> None:
        if state not in self.q:
            self.q[state] = [0.0 for _ in self.actions]

    def select_action(self, state: Tuple[int, int, int], training: bool = True) -> int:
        self._ensure(state)
        if training and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        values = self.q[state]
        max_value = max(values)
        best_actions = [idx for idx, value in enumerate(values) if value == max_value]
        return self.actions[self.rng.choice(best_actions)]

    def update(
        self,
        state: Tuple[int, int, int],
        action: int,
        reward: float,
        next_state: Tuple[int, int, int],
        done: bool,
    ) -> None:
        self._ensure(state)
        self._ensure(next_state)
        action_idx = self.actions.index(action)
        current_q = self.q[state][action_idx]
        target = reward if done else reward + self.gamma * max(self.q[next_state])
        self.q[state][action_idx] = current_q + self.alpha * (target - current_q)

    def decay_exploration(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_agent(env: ExpertFraudEnv, agent: QLearningAgent, episodes: int = 10_000) -> None:
    for _ in range(episodes):
        state = env.reset()
        done = False
        safety_steps = 0
        while not done and safety_steps < 12:
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            safety_steps += 1
        agent.decay_exploration()


def evaluate_agent(env: ExpertFraudEnv, agent: QLearningAgent, episodes: int = 2_000) -> Dict[str, float]:
    tp = tn = fp = fn = escalations = 0
    reward_total = 0.0
    probes_total = 0.0

    for _ in range(episodes):
        state = env.reset()
        done = False
        last_action = None
        info = {"is_fraud": 0.0, "probes_used": 0.0}
        safety_steps = 0

        while not done and safety_steps < 12:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            reward_total += reward
            last_action = action
            safety_steps += 1

        is_fraud = bool(info["is_fraud"])
        probes_total += info["probes_used"]

        if last_action == ACTION_ESCALATE:
            escalations += 1
            if is_fraud:
                tp += 1
            else:
                fp += 1
        elif last_action == ACTION_FLAG:
            if is_fraud:
                tp += 1
            else:
                fp += 1
        elif last_action == ACTION_PASS:
            if is_fraud:
                fn += 1
            else:
                tn += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return {
        "episodes": float(episodes),
        "avg_reward": reward_total / episodes,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "escalation_rate": escalations / episodes,
        "avg_probes": probes_total / episodes,
    }


def print_report(metrics: Dict[str, float]) -> None:
    print("=== Expertise Fraud RL PoC ===")
    print(f"Episodes:            {int(metrics['episodes'])}")
    print(f"Average reward:      {metrics['avg_reward']:.3f}")
    print(f"Precision:           {metrics['precision']:.3f}")
    print(f"Recall:              {metrics['recall']:.3f}")
    print(f"False positive rate: {metrics['false_positive_rate']:.3f}")
    print(f"Escalation rate:     {metrics['escalation_rate']:.3f}")
    print(f"Avg probes/episode:  {metrics['avg_probes']:.3f}")


def main() -> None:
    env = ExpertFraudEnv(max_probes=3, initial_visible=3, rng_seed=42)
    agent = QLearningAgent(
        alpha=0.15,
        gamma=0.92,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        rng_seed=123,
    )
    train_agent(env, agent, episodes=12_000)
    metrics = evaluate_agent(env, agent, episodes=2_500)
    print_report(metrics)


if __name__ == "__main__":
    main()
