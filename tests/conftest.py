"""Shared pytest configuration.

Hypothesis profiles:

- ``dev`` (default): Hypothesis defaults, for fast local feedback.
- ``ci``: no deadline (shared runners have noisy timings), a fixed example count,
  and ``derandomize`` so a CI failure reproduces exactly on rerun.

Select a profile with the ``HYPOTHESIS_PROFILE`` environment variable,
e.g. ``HYPOTHESIS_PROFILE=ci uv run pytest``.
"""

import os

from hypothesis import settings

settings.register_profile("dev")
settings.register_profile(
    "ci",
    deadline=None,
    max_examples=200,
    derandomize=True,
    print_blob=True,
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
