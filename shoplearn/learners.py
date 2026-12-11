import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(q, state, epsilon, mask, rng):
    valid_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(valid_actions))
    best_idx = int(np.argmax(q[state, valid_actions]))
    return int(valid_actions[best_idx])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    next_best = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * next_best
    q[state, action] += alpha * (target - q[state, action])
