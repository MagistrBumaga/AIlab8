# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
|---|---|---|
| Q-table | Saved | Each entry holds the current estimate for one stock level and order size. |
| Visit counts | Saved | The next learning rate depends on how often that particular order was tried at that stock level. |
| Stock and day within the episode | Saved by the shop | The learner needs the current stock to place an order. The day determines when the shop resets. |
| Demand generator state | Saved by the shop | It determines the next demand draw. |
| Agent generator state | Saved separately | The agent draws random numbers when choosing orders, independently of demand. |
| Total days trained | Saved | This count continues across episodes and across sessions. Evaluation reports it. |
| Fee, seed and training settings | Saved | The fee defines the shop. The loader checks the original seed and restores the learning rate, half-life and exploration probability. |
| Checkpoint format version | Saved | The loader checks it before reading the tables. |
| Shop model and legal orders | Recomputed | The supplied shop code builds them from its defaults and the saved fee. The discount factor is fixed in the program. |
| Greedy policy and score | Recomputed | Evaluation takes the best legal order in each row of Q, choosing the smaller order on a tie, then scores that policy. |
| Optimum and regret | Recomputed | Value iteration supplies the optimum. Subtracting the learned policy's score gives regret. |
| Q-table hash | Recomputed | Evaluation hashes the saved table as contiguous little-endian float64 bytes. |

Replaying the first session would repeat every order, demand draw and Q-update just to reach the point where training stopped. The cost would grow with the whole training history. Replay would also need the original training settings. Even with the same seed, adding a random draw to the action-selection code could change every order that follows it. Restoring both generators and the two tables lets the next session start with the next order.

## 2. Tools and storage

| Choice | Alternative considered | Reason |
|---|---|---|
| NumPy NPZ archive with JSON metadata | A single JSON file | NPZ keeps the table dtypes and the negative infinities used for illegal orders. A JSON-only file would need a convention for those entries. |
| argparse | Click | The interface needs three subcommands and typed flags. The standard library already supplies both. |
| unittest | pytest | The tests need temporary directories, subprocesses and a mock that counts shop steps. All are available with Python. |
| An exact NumPy version in requirements.txt | A uv lockfile | NumPy is the only external dependency. A fresh virtual environment and one pip command are enough for this project. |
| GitHub Actions | Running tests by hand before a push | The workflow checks the pushed commit in a fresh checkout, including when someone forgets to test locally. |

## 3. Failure behaviour

The CLI sends errors to standard error and returns a nonzero exit code. Training writes a temporary archive in the output directory and replaces the destination after the archive has been written.

| Failure | What happens | Test |
|---|---|---|
| Missing checkpoint, truncated archive or unknown format version | Loading stops with an error. A resume from the truncated file creates no output. | `test_bad_checkpoint` |
| Missing argument, zero training days or too few comparison seeds | The CLI rejects the command. | `test_invalid_arguments` |
| Resume with a different fee, seed or exploration probability | Training stops before the first step. Even with the same input and output path, the checkpoint keeps its original bytes. | `test_mismatch_preserves_checkpoint` |

Two processes can still resume from the same file at the same time. Each can finish a valid archive, and the last writer wins. Handling this would require a lock held from the initial read through the final file replacement.

## 4. AI-use declaration

I used ChatGPT (Codex) to transfer the three learner functions from my Lab 07 notebook into `shoplearn/learners.py`. It wrote the Lab 08 training and checkpoint code in `training.py`, the command-line entry point in `__main__.py`, and the evaluation and comparison commands in `reporting.py`. It also prepared the dependency pin, the tests and the GitHub Actions workflow. It drafted this file and the README, and ran the program to check the example output. The course template supplied `lab08_core.py`.
