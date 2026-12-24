"""Module for measuring how many random full games the engine plays per second.

Run it as a script, on an otherwise idle machine:

    uv run python -m alphaansage.benchmark                  # reference engine
    uv run python -m alphaansage.benchmark --engine fast --games 5000

For every player count it times random games on one core, then on all
cores at once. The work is fixed, not the time: a batch is always the games
with seeds 0 to games - 1, so two runs, or two versions of the engine, play
exactly the same games. (The two engines deal the same cards for a seed, but
choose different random moves.) On several cores every worker process plays that
same batch, so perfect scaling would give workers times the one-core speed.

Each batch is timed several times. The median is the headline figure, and
the slowest and fastest repeats show how noisy the machine was.
"""

import argparse
import multiprocessing
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from multiprocessing.synchronize import Barrier
from pathlib import Path
from statistics import median
from time import perf_counter

from alphaansage.game.fast import new_games, random_playouts
from alphaansage.game.playout import random_playout
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS

DEFAULT_GAMES: int = 40
"""Games per batch when --games is not given."""

DEFAULT_REPEATS: int = 5
"""Timed repeats of each batch when --repeats is not given."""

type Batch = Callable[[int, int], None]
"""Play a batch, given the player count and the number of games, like play_batch."""


@dataclass(frozen=True)
class Measurement:
    """The timings of one benchmark configuration.

    Attributes:
        num_players: The number of players in each game.
        workers: How many processes played the batch at the same time.
        games: The games each worker played per repeat.
        seconds: The wall-clock time of each repeat, in order.
    """

    num_players: int
    workers: int
    games: int
    seconds: tuple[float, ...]

    @property
    def rates(self) -> tuple[float, ...]:
        """Games per second in each repeat, over all workers together."""
        total = self.games * self.workers
        return tuple(total / seconds for seconds in self.seconds)

    @property
    def median_rate(self) -> float:
        """The median of rates."""
        return median(self.rates)


def play_batch(num_players: int, games: int) -> None:
    """Play the random games with seeds 0 to games - 1 in this process."""
    for seed in range(games):
        random_playout(num_players, seed)


def play_fast_batch(num_players: int, games: int) -> None:
    """Play random games with seeds 0 to games - 1 on the fast engine.

    The first call in a process also compiles the engine, which takes seconds.
    """
    random_playouts(new_games(num_players, range(games)), 0)


@contextmanager
def worker_pool(workers: int, play: Batch = play_batch) -> Iterator[Batch]:
    """Start worker processes, and give a function that runs a batch on all of them.

    The function makes every worker play the whole batch, all at the same
    time, and returns when the last one is done. The workers are started and
    have imported the engine before the context is entered, so that is not
    part of any timing.

    Args:
        workers: The number of processes, at least 1.
        play: Plays the batch. It must be a module-level function, so that it
            can be sent to the workers.
    """
    # Spawned workers behave the same on every platform.
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(workers)
    with ProcessPoolExecutor(
        workers, mp_context=context, initializer=_init_worker, initargs=(barrier,)
    ) as pool:

        def run_on_all(function: Batch, num_players: int, games: int) -> None:
            # No task gets past the barrier until every worker holds one, so
            # each worker runs exactly one, and they all start together.
            futures = [
                pool.submit(_run_together, function, num_players, games) for _ in range(workers)
            ]
            for future in futures:
                future.result()

        run_on_all(_do_nothing, 0, 0)  # Starts every worker.
        yield partial(run_on_all, play)


def measure(
    num_players: int,
    games: int,
    repeats: int,
    *,
    workers: int = 1,
    run: Batch = play_batch,
    clock: Callable[[], float] = perf_counter,
) -> Measurement:
    """Time a batch several times, after one untimed run to warm up.

    Args:
        num_players: The number of players in each game.
        games: The games each worker plays per repeat.
        repeats: The number of timed runs.
        workers: How many processes run uses. It is only recorded.
        run: Plays the batch: play_batch, play_fast_batch, or what
            worker_pool gives.
        clock: Returns the current time in seconds.

    Returns:
        The timings.
    """
    run(num_players, games)
    seconds = []
    for _ in range(repeats):
        start = clock()
        run(num_players, games)
        seconds.append(clock() - start)
    return Measurement(num_players, workers, games, tuple(seconds))


def cpu_model() -> str:
    """Return the CPU's model name, or "unknown" if the system does not tell."""
    model = ""
    # platform.processor() gives only a family number, or nothing, on most
    # systems, so ask each one where it keeps the marketing name.
    with suppress(OSError, subprocess.SubprocessError):
        if sys.platform == "win32":
            import winreg

            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                model = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        elif sys.platform == "darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            model = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        else:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                name, _, value = line.partition(":")
                if name.strip() == "model name":
                    model = value
                    break
    return model.strip() or platform.processor() or "unknown"


def render_measurements(measurements: Sequence[Measurement]) -> str:
    """Return the results as a Markdown table, one row per measurement.

    The columns are the player count, the number of processes, then the
    median, slowest and fastest games per second, to one decimal place.
    """
    out = [
        "| Players | Processes | Games/s (median) | Slowest | Fastest |",
        "| ------: | --------: | ---------------: | ------: | ------: |",
    ]
    for m in measurements:
        out.append(
            f"| {m.num_players:>7} | {m.workers:>9} | {m.median_rate:>16,.1f}"
            f" | {min(m.rates):>7,.1f} | {max(m.rates):>7,.1f} |"
        )
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark script and print its results.

    Options:

    - --engine: the engine to measure, reference (the default) or fast.
    - --games: games per batch (default DEFAULT_GAMES).
    - --repeats: timed repeats of each batch (default DEFAULT_REPEATS).
    - --workers: processes in the all-core runs (default: one per logical
      CPU).

    The CPU model, the logical CPU count, the Python version and the
    settings are printed first, then the table of render_measurements, with
    a one-core and an all-core row for each player count.

    Args:
        argv: The arguments, without the program name. None means
            sys.argv[1:].

    Returns:
        The exit code, 0.

    Raises:
        SystemExit: With code 2, from argparse, for invalid options.
    """
    cpus = os.cpu_count() or 1
    # ProcessPoolExecutor allows no more than 61 processes on Windows.
    default_workers = min(cpus, 61) if sys.platform == "win32" else cpus

    parser = argparse.ArgumentParser(
        prog="python -m alphaansage.benchmark",
        description="Measure how many random full games the engine plays per second.",
    )
    engines: dict[str, Batch] = {"reference": play_batch, "fast": play_fast_batch}
    parser.add_argument(
        "--engine",
        choices=engines,
        default="reference",
        help="the engine to measure (default reference)",
    )
    parser.add_argument(
        "--games",
        type=_positive_int,
        default=DEFAULT_GAMES,
        help=f"games per batch (default {DEFAULT_GAMES})",
    )
    parser.add_argument(
        "--repeats",
        type=_positive_int,
        default=DEFAULT_REPEATS,
        help=f"timed repeats of each batch (default {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=default_workers,
        help=f"processes in the all-core runs (default {default_workers}, one per logical CPU)",
    )
    args = parser.parse_args(argv)
    play = engines[args.engine]
    games, repeats, workers = args.games, args.repeats, args.workers

    print(f"CPU: {cpu_model()} ({cpus} logical CPUs)")
    print(f"Python: {platform.python_implementation()} {platform.python_version()}")
    print(f"Engine: {args.engine}")
    print(f"Batch: {games} games per process, {repeats} repeats")
    print(flush=True)

    # All one-core runs come first, while no worker processes exist.
    player_counts = range(MIN_PLAYERS, MAX_PLAYERS + 1)
    one_core = [measure(players, games, repeats, run=play) for players in player_counts]
    with worker_pool(workers, play) as run:
        all_cores = [
            measure(players, games, repeats, workers=workers, run=run) for players in player_counts
        ]
    print(render_measurements([m for pair in zip(one_core, all_cores, strict=True) for m in pair]))
    return 0


def _positive_int(text: str) -> int:
    """Parse a command-line count, which must be at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


_barrier: Barrier | None = None
"""In a worker process, the barrier shared by the whole pool."""


def _init_worker(barrier: Barrier) -> None:
    """Keep the pool's barrier, which can only be passed as a process starts."""
    global _barrier
    _barrier = barrier


def _run_together(function: Batch, num_players: int, games: int) -> None:
    """Wait until every worker is here, then call the function."""
    assert _barrier is not None  # _init_worker has run in every worker.
    _barrier.wait()
    function(num_players, games)


def _do_nothing(num_players: int, games: int) -> None:
    """Stand in for a batch, to start the workers."""


if __name__ == "__main__":
    sys.exit(main())
