"""Unit tests for alphaansage.benchmark.

Nothing here checks how fast the engine is, which would fail at random on a
busy machine. The timing logic is tested with a fake clock, and the real
worker processes only play a few games.
"""

import platform
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

from alphaansage import benchmark
from alphaansage.benchmark import (
    Batch,
    Measurement,
    cpu_model,
    main,
    measure,
    play_batch,
    play_fast_batch,
    render_measurements,
    worker_pool,
)
from alphaansage.game.arrays import StateArrays
from alphaansage.game.fast import random_playouts
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS
from alphaansage.game.state import Phase


def recorder(calls: list[tuple[int, int]]) -> Callable[[int, int], None]:
    """Return a stand-in for a two-int function that records its calls."""

    def record(first: int, second: int) -> None:
        calls.append((first, second))

    return record


def divide(num_players: int, games: int) -> None:
    """Stand in for a batch, failing in a way no engine does when games is 0."""
    _ = num_players // games


class TestMeasurement:
    def test_rates_count_the_games_of_every_worker(self) -> None:
        m = Measurement(num_players=3, workers=4, games=10, seconds=(2.0, 4.0))
        assert m.rates == (20.0, 10.0)

    def test_median_rate_ignores_an_outlier(self) -> None:
        m = Measurement(num_players=3, workers=1, games=10, seconds=(1.0, 100.0, 2.0))
        assert m.median_rate == 5.0


class TestPlayBatch:
    def test_plays_the_seeds_from_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[int, int]] = []
        monkeypatch.setattr(benchmark, "random_playout", recorder(calls))
        play_batch(5, 3)
        assert calls == [(5, 0), (5, 1), (5, 2)]

    def test_plays_real_games(self) -> None:
        play_batch(MIN_PLAYERS, 1)


class TestPlayFastBatch:
    def test_plays_every_seed_to_the_end(self, monkeypatch: pytest.MonkeyPatch) -> None:
        batches: list[StateArrays] = []

        def record(arrays: StateArrays, seed: int) -> None:
            random_playouts(arrays, seed)
            batches.append(arrays)

        monkeypatch.setattr(benchmark, "random_playouts", record)
        play_fast_batch(5, 3)
        assert [arrays.seed.tolist() for arrays in batches] == [[0, 1, 2]]
        assert batches[0].num_players.tolist() == [5, 5, 5]
        assert batches[0].phase.tolist() == [Phase.FINISHED.value] * 3


class TestMeasure:
    def test_times_each_repeat_after_an_untimed_warm_up(self) -> None:
        now = 0.0
        durations = iter([50.0, 1.0, 2.0, 3.0])  # The warm-up is the slow first run.
        calls: list[tuple[int, int]] = []

        def run(num_players: int, games: int) -> None:
            nonlocal now
            calls.append((num_players, games))
            now += next(durations)

        result = measure(4, 7, 3, workers=2, run=run, clock=lambda: now)

        assert result == Measurement(num_players=4, workers=2, games=7, seconds=(1.0, 2.0, 3.0))
        assert calls == [(4, 7)] * 4

    def test_plays_in_this_process_by_default(self) -> None:
        result = measure(3, 1, 2)
        assert result.workers == 1
        assert len(result.seconds) == 2
        assert all(seconds > 0 for seconds in result.seconds)


class TestWorkerPool:
    def test_runs_several_batches(self) -> None:
        with worker_pool(2) as run:
            result = measure(3, 1, 2, workers=2, run=run)
        assert len(result.seconds) == 2

    def test_runs_the_batch_it_is_given(self) -> None:
        # A patched function would not reach a new process, but an error comes back.
        with worker_pool(2, divide) as run, pytest.raises(ZeroDivisionError):
            run(3, 0)

    def test_an_error_in_a_worker_is_raised(self) -> None:
        with worker_pool(2) as run, pytest.raises(ValueError, match="player"):
            run(MAX_PLAYERS + 1, 1)


class TestCpuModel:
    def test_is_one_line_of_text(self) -> None:
        model = cpu_model()
        assert model
        assert model == model.strip()
        assert "\n" not in model


class TestRenderMeasurements:
    def test_table(self) -> None:
        text = render_measurements(
            [
                Measurement(num_players=3, workers=1, games=10, seconds=(1.0, 2.0, 4.0)),
                Measurement(num_players=6, workers=16, games=100, seconds=(1.0,)),
            ]
        )
        assert text.splitlines() == [
            "| Players | Processes | Games/s (median) | Slowest | Fastest |",
            "| ------: | --------: | ---------------: | ------: | ------: |",
            "|       3 |         1 |              5.0 |     2.5 |    10.0 |",
            "|       6 |        16 |          1,600.0 | 1,600.0 | 1,600.0 |",
        ]


class TestMain:
    def test_reports_the_machine_and_every_player_count(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["--games", "1", "--repeats", "1", "--workers", "2"]) == 0

        out = capsys.readouterr().out
        assert cpu_model() in out
        assert platform.python_version() in out
        rows = [line.split("|")[1:3] for line in out.splitlines() if line.startswith("|")][2:]
        assert [(int(players), int(processes)) for players, processes in rows] == [
            (players, workers)
            for players in range(MIN_PLAYERS, MAX_PLAYERS + 1)
            for workers in (1, 2)
        ]

    @pytest.mark.parametrize(
        ("options", "engine", "batch"),
        [
            ([], "reference", "play_batch"),
            (["--engine", "reference"], "reference", "play_batch"),
            (["--engine", "fast"], "fast", "play_fast_batch"),
        ],
    )
    def test_engine_option_picks_the_engine(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        options: list[str],
        engine: str,
        batch: str,
    ) -> None:
        pool_batches: list[Batch] = []
        calls: list[tuple[int, int]] = []

        @contextmanager
        def fake_pool(workers: int, play: Batch) -> Iterator[Batch]:
            pool_batches.append(play)
            yield recorder([])

        play = recorder(calls)
        monkeypatch.setattr(benchmark, batch, play)
        monkeypatch.setattr(benchmark, "worker_pool", fake_pool)
        assert main(["--games", "2", "--repeats", "1", *options]) == 0
        assert f"Engine: {engine}" in capsys.readouterr().out
        assert pool_batches == [play]
        # One untimed run and one repeat for each player count.
        assert calls == [(n, 2) for n in range(MIN_PLAYERS, MAX_PLAYERS + 1) for _ in range(2)]

    @pytest.mark.parametrize("option", ["--games", "--repeats", "--workers"])
    @pytest.mark.parametrize("value", ["0", "-1", "many"])
    def test_rejects_counts_below_one(self, option: str, value: str) -> None:
        with pytest.raises(SystemExit) as error:
            main([option, value])
        assert error.value.code == 2
