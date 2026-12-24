# Benchmarks

Random full games per second, measured with:

```sh
uv run python -m alphaansage.benchmark
```

Every batch is the same fixed set of seeded games, so results are comparable between engine versions on the same machine.
In the runs with several processes, each process plays the whole batch at the same time, and the figure is for all of them together.
Close other programs first, and compare several runs: the slowest and fastest columns only show the variation within one run.

## Reference engine baseline

Plain Python engine, 2026-12-24, at commit `4edfc26` (the benchmark itself came later and does not change the engine).

- CPU: Intel(R) Core(TM) i7-10610U CPU @ 1.80GHz (4 cores, 8 logical CPUs)
- Python: CPython 3.12.12 on Windows 11
- Batch: 40 games per process, 5 repeats

| Players | Processes | Games/s (median) | Slowest | Fastest |
| ------: | --------: | ---------------: | ------: | ------: |
|       3 |         1 |             45.1 |    43.2 |    45.3 |
|       3 |         8 |            128.8 |   121.3 |   139.6 |
|       4 |         1 |             60.4 |    59.4 |    61.4 |
|       4 |         8 |            163.5 |   160.9 |   169.1 |
|       5 |         1 |             75.6 |    73.3 |    79.2 |
|       5 |         8 |            198.1 |   194.4 |   201.5 |
|       6 |         1 |             92.5 |    91.2 |    93.2 |
|       6 |         8 |            227.7 |   207.3 |   230.9 |

This is a laptop with other programs open (15-22% CPU load before the run), so treat the figures as approximate.
In two earlier runs with 100 games per batch, the one-core medians ranged from 28 to 93 games/s and the all-core medians from 140 to 249.

The Phase 1 target is 5,000 games per second. Even on all cores the reference engine is more than 20 times too slow, so the fast engine is needed.
