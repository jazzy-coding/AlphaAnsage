# Benchmarks

Random full games per second, measured with:

```sh
uv run python -m alphaansage.benchmark                              # reference engine
uv run python -m alphaansage.benchmark --engine fast --games 5000   # fast engine
```

The fast engine needs a larger batch, as it plays the default one too quickly to time well.

Every batch is the same fixed set of seeded games, so results are comparable between engine versions on the same machine.
In the runs with several processes, each process plays the whole batch at the same time, and the figure is for all of them together.
Close other programs first, and compare several runs: the slowest and fastest columns only show the variation within one run.

## Reference engine baseline

Plain Python engine, 2026-12-24, with the shuffle that both engines share (#27).
That shuffle changed the deal for every seed, so these are not the same games as in earlier recordings.

- CPU: Intel(R) Core(TM) i7-10610U CPU @ 1.80GHz (4 cores, 8 logical CPUs)
- Python: CPython 3.12.12 on Windows 11
- Batch: 40 games per process, 5 repeats

| Players | Processes | Games/s (median) | Slowest | Fastest |
| ------: | --------: | ---------------: | ------: | ------: |
|       3 |         1 |             42.6 |    40.9 |    43.3 |
|       3 |         8 |            111.5 |   110.0 |   116.6 |
|       4 |         1 |             58.2 |    57.7 |    60.0 |
|       4 |         8 |            138.9 |   138.4 |   141.6 |
|       5 |         1 |             73.8 |    71.1 |    76.1 |
|       5 |         8 |            165.3 |   158.6 |   168.7 |
|       6 |         1 |             91.8 |    87.5 |    92.5 |
|       6 |         8 |            201.3 |   190.7 |   205.2 |

This is a laptop in normal use, so treat the figures as approximate.
Before the shuffle changed, the one-core medians were 45.1, 60.4, 75.6 and 92.5 games/s for 3 to 6 players, and the all-core medians 128.8, 163.5, 198.1 and 227.7.

The Phase 1 target is 5,000 games per second. Even on all cores the reference engine is more than 20 times too slow, so the fast engine is needed.
