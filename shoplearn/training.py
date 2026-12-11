"""Train the inventory learner and resume it without replaying earlier days."""

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update


def save(path, meta, q, visits):
    # Replace the destination only after the complete archive has been written.
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez(stream, meta=json.dumps(meta, allow_nan=False), q=q, visits=visits)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(archive["meta"].item())
            q, visits = archive["q"], archive["visits"]
        if meta["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        params = ShopParams(order_fixed_cost=meta["fee"])
        mask = legal_mask(params)
        days = meta["days_trained"]
        if (type(days) is not int or days < 1 or
                q.shape != mask.shape or q.dtype != np.float64 or
                not np.isfinite(q[mask]).all() or not np.isneginf(q[~mask]).all() or
                visits.shape != mask.shape or visits.dtype != np.int64 or
                (visits < 0).any() or visits[~mask].any() or int(visits.sum()) != days):
            raise ValueError("invalid tables or day count")
        if (type(meta["fee"]) is not int or meta["fee"] < 0 or
                type(meta["seed"]) is not int or meta["seed"] < 0):
            raise ValueError("invalid fee or seed")
        validate(meta["alpha"], float(meta["half_life"]), meta["epsilon"])
        env = InventoryEnv(params)
        env.set_state(meta["shop"])
        if (meta["shop"]["stock"] is None or meta["shop"]["rng"] is None or
                meta["shop"]["day"] != days % params.horizon):
            raise ValueError("invalid shop state")
        rng = np.random.default_rng(0)
        rng.bit_generator.state = meta["agent_rng"]
    except FileNotFoundError as exc:
        raise ValueError("checkpoint file not found") from exc
    except Exception as exc:
        raise ValueError(f"invalid checkpoint: {exc}") from exc
    return meta, q, visits, env, rng


def validate(alpha, half_life, epsilon):
    if not 0 < alpha <= 1:
        raise ValueError("--alpha must be in (0, 1]")
    if not half_life > 0:
        raise ValueError("--half-life must be positive")
    if not 0 <= epsilon <= 1:
        raise ValueError("--epsilon must be in [0, 1]")


def train(args):
    if args.fee < 0 or args.seed < 0 or args.days < 1:
        raise ValueError("fee and seed must be nonnegative and days must be positive")
    params = ShopParams(order_fixed_cost=args.fee)
    mask = legal_mask(params)
    if args.resume is None:
        meta = {"version": 1, "fee": args.fee, "seed": args.seed, "days_trained": 0}
        defaults = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}
        for key, default in defaults.items():
            value = getattr(args, key)
            meta[key] = default if value is None else value
        shop_seed, agent_seed = np.random.SeedSequence(args.seed).spawn(2)
        env = InventoryEnv(params)
        state, _ = env.reset(seed=shop_seed)
        rng = np.random.default_rng(agent_seed)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.int64)
    else:
        meta, q, visits, env, rng = load(args.resume)
        for key in ("fee", "seed", "alpha", "half_life", "epsilon"):
            value = getattr(args, key)
            saved = float(meta[key]) if key == "half_life" else meta[key]
            if value is not None and value != saved:
                raise ValueError(f"--{key.replace('_', '-')} differs from checkpoint")
        state = meta["shop"]["stock"]

    alpha, half_life, epsilon = meta["alpha"], float(meta["half_life"]), meta["epsilon"]
    validate(alpha, half_life, epsilon)
    for _ in range(args.days):
        action = epsilon_greedy(q, state, epsilon, mask, rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, 0.95, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    meta["days_trained"] += args.days
    meta["half_life"] = "inf" if math.isinf(half_life) else half_life
    meta["shop"] = env.get_state()
    meta["agent_rng"] = rng.bit_generator.state
    save(args.out, meta, q, visits)
