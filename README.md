# Lab 08: The learner that remembers

The shop chooses how many units to order each morning. The learner keeps a Q-table indexed by stock on hand and order size. You can stop training, close Python, and continue from the saved day.

## Setup

Use Python 3.12. From PowerShell on Windows, run:

```powershell
git clone https://github.com/MagistrBumaga/AIlab8.git
cd AIlab8
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe` for installation and the commands below. Run all commands from the repository root.

## Train, resume and evaluate

```powershell
.\.venv\Scripts\python.exe -m shoplearn train --fee 200 --days 100 --seed 7 --out day100.npz
.\.venv\Scripts\python.exe -m shoplearn train --fee 200 --days 20 --seed 7 --resume day100.npz --out day120.npz
.\.venv\Scripts\python.exe -m shoplearn evaluate day120.npz
```

The second command adds 20 days. It can run in a new terminal. Keep the same fee and seed when resuming. The checkpoint also supplies `--alpha`, `--half-life` and `--epsilon`. If you give any of those again, the value must match the saved setting. To keep a single checkpoint, use the same path for `--resume` and `--out`.

Training writes the file silently. Evaluation prints one JSON object. In this example, `days_trained` is `120` and `policy` is `[3, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0]`. The first entry means the shop orders three units when the shelf is empty. The policy scored 3968.0446085762433 tenge from the starting stock. Value iteration scored 6065.478214693594. The difference appears as `regret`.

## Compare the three strategies

```powershell
.\.venv\Scripts\python.exe -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

This prints a JSON summary for the order-up-to sweep, value iteration and Q-learning. The sweep and Q-learning run once per seed. Value iteration uses the shop model and runs once. Each route reports its mean regret and the standard deviation of its scores.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests compare a resumed Q-table byte for byte with an uninterrupted run. A separate test counts shop steps during resume to catch implementations that replay old days. GitHub Actions runs the suite on every push.
