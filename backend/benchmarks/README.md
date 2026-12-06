# VoxGuard Performance & Benchmarking Suite

Reproducible, isolated performance, stress, spike, and component benchmarking suite for VoxGuard.

## Isolation & Safety Guarantees
- Uses a fresh temporary SQLite database and temporary audio/log directories per run — never modifies `backend/data/voxguard.db` or `backend/data/audio/`.
- Uses synthetic conversations derived from `datasets/demo_conversations.json` and synthesized non-customer test speech WAVs.
- Keeps concurrency and audio background jobs bounded to single-machine capacity.
- Disables external LLM calls (`VOXGUARD_LLM_ENABLED=false`) so no external API keys or network calls are required.

## Usage
From `Voxguard/backend`:

```powershell
# Run full suite (components + load + stress + spike) and save timestamped results
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --suite all

# Run individual suites
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --suite components
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --suite load
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --suite stress
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --suite spike
```

## Outputs
Saved under `backend/benchmarks/results/`:
- `benchmark_<timestamp>.json` and `latest_results.json`: full structured metrics, percentiles, hardware/software specs, DB sizes, and resource samples.
- `benchmark_<timestamp>.md` and `latest_report.md`: readable report split into Load, Stress, Spike, Component Benchmarks, and Throughput & Latency sections.
- `load_summary_stats.csv` and `load_summary_resources.json`: summary artifacts compatible with VoxGuard's benchmark CSV importer schema.
