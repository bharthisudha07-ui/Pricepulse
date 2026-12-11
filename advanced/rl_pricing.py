"""Reinforcement-learning dynamic pricing (tabular Q-learning).

A lightweight, dependency-free stand-in for DQN/PPO: same idea (learn a pricing
policy by trial and error), small enough to train in seconds. For Deep Q-Learning
or PPO swap the Q-table for a neural net (e.g. stable-baselines3).

State : (demand bucket, inventory bucket)   Action: price multiplier
Reward: revenue from the step (units sold limited by stock)
"""
import numpy as np

ACTIONS = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
N_BUCKETS = 5
ELASTICITY = 1.2


class PricingEnv:
    def __init__(self, base_price=100.0, horizon=20, seed=0):
        self.rng = np.random.default_rng(seed)
        self.base_price, self.horizon = base_price, horizon

    def reset(self):
        self.t = 0
        self.inventory = self.rng.integers(30, 300)
        self.base_demand = self.rng.integers(10, 60)
        return self._state()

    def _bucket(self, v, hi):
        return int(min(N_BUCKETS - 1, v / hi * N_BUCKETS))

    def _state(self):
        return (self._bucket(self.base_demand, 60), self._bucket(self.inventory, 300))

    def step(self, a):
        mult = ACTIONS[a]
        demand = self.rng.poisson(self.base_demand * mult ** (-ELASTICITY))
        sold = min(demand, self.inventory)
        self.inventory -= sold
        reward = self.base_price * mult * sold
        # holding cost nudges the agent to clear excess stock
        reward -= 0.05 * self.base_price * self.inventory / 10
        self.t += 1
        self.base_demand = int(np.clip(self.base_demand + self.rng.integers(-5, 6), 5, 60))
        return self._state(), reward, self.t >= self.horizon


def train(episodes=4000, alpha=0.1, gamma=0.9, eps_start=1.0, eps_end=0.05, seed=0):
    env = PricingEnv(seed=seed)
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_BUCKETS, N_BUCKETS, len(ACTIONS)))
    for ep in range(episodes):
        eps = max(eps_end, eps_start * (1 - ep / (episodes * 0.8)))
        s, done = env.reset(), False
        while not done:
            a = rng.integers(len(ACTIONS)) if rng.random() < eps else int(Q[s].argmax())
            s2, r, done = env.step(a)
            Q[s][a] += alpha * (r + gamma * Q[s2].max() * (not done) - Q[s][a])
            s = s2
    return Q


def evaluate(policy, episodes=300, seed=123):
    env = PricingEnv(seed=seed)
    total = 0.0
    for _ in range(episodes):
        s, done = env.reset(), False
        while not done:
            s, r, done = env.step(policy(s))
            total += r
    return total / episodes


if __name__ == "__main__":
    Q = train()
    print("RL policy avg reward :", round(evaluate(lambda s: int(Q[s].argmax())), 1))
    print("Fixed 1.0x avg reward:", round(evaluate(lambda s: 2), 1))
