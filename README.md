# AlphaAnsage
Reinforcement Learning Bot for the Wizard Card Game - inspired by AlphaGo &amp; AlphaZero.

## Development

This project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management.

```sh
uv sync                    # create .venv and install the package + dev tools
uv run pytest              # run tests
uv run pytest --cov        # run tests with coverage
uv run ruff check .        # lint  (add --fix to auto-fix)
uv run ruff format .       # format
uv run mypy                # type check
```

Add dependencies with `uv add <pkg>` (or `uv add --dev <pkg>` for dev-only tools).
CI (GitHub Actions) runs lint, format check, type check and tests on every push to `main` and on pull requests.
