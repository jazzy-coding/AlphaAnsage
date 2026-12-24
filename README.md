# AlphaAnsage
Reinforcement Learning Bot for the Wizard Card Game - inspired by AlphaGo &amp; AlphaZero.

## Play in the terminal

Play a full game against random opponents (the trained agents come in Phase 2):

```sh
uv run alphaansage                              # 4 players, you in seat 0, random seed
uv run alphaansage --players 3 --seat 1 --seed 7
```

| Option | Meaning | Default |
| --- | --- | --- |
| `-p`, `--players` | Number of players, 3 to 6 | 4 |
| `-s`, `--seat` | Your seat, counted from 0 | 0 |
| `--seed` | Game seed; the same seed and the same moves replay the same game | random, printed at the start |

When it is your turn the table shows the round, the dealer, trump, every seat's bid, tricks won and score, the current trick and your hand.
Type a suit (`red` or `r`) to choose trump, a number to bid, and a card as it is shown (`R7`, `W2`, `J4`, in either case) to play it.
Invalid or illegal input is explained and asked for again. Press Ctrl+C to quit.

## Development

This project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management.

```sh
uv sync                    # create .venv and install the package + dev tools
uv run pytest              # run tests
uv run pytest --cov        # run tests with coverage
uv run ruff check .        # lint  (add --fix to auto-fix)
uv run ruff format .       # format
uv run mypy                # type check
uv run python -m alphaansage.benchmark  # games per second (about a minute; --engine fast for the fast engine)
```

Coverage cannot see inside the compiled fast engine. To measure it, run its tests uncompiled by setting the environment variable `NUMBA_DISABLE_JIT=1`, as CI does.

Recorded benchmark results are in [docs/benchmarks.md](docs/benchmarks.md).
Add dependencies with `uv add <pkg>` (or `uv add --dev <pkg>` for dev-only tools).
CI (GitHub Actions) runs lint, format check, type check and tests on every push to `main` and on pull requests.
