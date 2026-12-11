"""JSON reports for a trained table and the three Lab 07 strategies."""
import hashlib
import json

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import load


def evaluate(args):
    meta, q, _, env, _ = load(args.file)
    params = env.params
    policy = greedy_policy(q, legal_mask(params))
    score = score_policy(params, policy, 0.95)
    optimum = run_value_iteration(params, 0.95, bellman_backup).score
    raw = np.ascontiguousarray(q, dtype="<f8").tobytes()
    report = {
        "days_trained": meta["days_trained"], "fee": meta["fee"], "seed": meta["seed"],
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(raw).hexdigest(),
    }
    print(json.dumps(report, allow_nan=False))


def compare(args):
    if args.fee < 0 or args.days < 1 or args.n_seeds < 2:
        raise ValueError("--fee must be >= 0, --days >= 1 and --n-seeds >= 2")
    result = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), 0.95, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )
    fields = ("route", "runs", "regret_mean", "score_sd")
    routes = [{key: row[key] for key in fields} for row in result.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": routes}, allow_nan=False))
