# VoxGuard Performance, Scalability & Benchmarking Report

- **Generated (UTC)**: `2026-12-06T06:27:03.697183+00:00`
- **Suite Version**: `1.1.0`
- **Platform**: `Windows-11-10.0.26320-SP0` | Python `3.13.14` | SQLite `3.50.4`
- **Hardware**: 4 physical / 8 logical CPUs, 7.75 GB RAM (0.75 GB available at start)
- **Scope Disclaimer**: Measured locally on a single machine with SQLite WAL and single uvicorn worker; results do not represent multi-node production capacity.

## A. Component Benchmark Table (CPU/DB Local, Isolated)

| Component | Category | Runs | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | Throughput (ops/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `deterministic_rules` | `cpu_local` | 200 | 1.029 | 0.772 | 2.33 | 4.399 | 0.404 | 6.493 | 968.28 |
| `ml_classification` | `cpu_local` | 200 | 8.201 | 8.236 | 10.679 | 11.786 | 4.505 | 12.386 | 121.81 |
| `risk_scoring` | `cpu_local` | 200 | 0.007 | 0.003 | 0.019 | 0.026 | 0.001 | 0.069 | 136100.71 |
| `invariant_verification` | `cpu_local` | 200 | 0.018 | 0.018 | 0.031 | 0.045 | 0.004 | 0.079 | 51877.98 |
| `hybrid_engine` | `cpu_local` | 200 | 8.963 | 8.767 | 12.631 | 14.339 | 4.942 | 14.93 | 111.52 |
| `db_read_write` | `db_local` | 100 | 20.499 | 19.172 | 33.969 | 37.186 | 11.907 | 48.884 | 48.62 |
| `complete_pipeline` | `cpu_db_local` | 50 | 72.484 | 67.96 | 121.554 | 148.56 | 40.345 | 149.907 | 13.78 |
| `audio_transcription` | `audio_cpu_local` | 3 | 589.151 | 586.213 | 635.896 | 640.312 | 539.825 | 641.416 | 1.7 |
| `speaker_diarization` | `audio_cpu_local` | 3 | 173.409 | 179.522 | 183.282 | 183.616 | 157.004 | 183.7 | 5.77 |

### Component Cold-Start & Preprocessing Notes
- `ml_classification`: model_load=8196.46 ms
- `db_read_write`: db_integrity=ok
- `audio_transcription`: cold_start=4070.38 ms, ffmpeg_preprocess=507.26 ms, clip=2.5 s
- `speaker_diarization`: cold_start=967.87 ms

## B. Load Testing Table

| Concurrent Users | Requests | OK | Failed | Success Rate | RPS | Mean Latency (ms) | P95 (ms) | P99 (ms) | Timeout % | Status Dist |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 193 | 193 | 0 | 100.0% | 38.55 | 22.166 | 31.669 | 50.585 | 0.0% | `{"200": 193}` |
| 5 | 212 | 212 | 0 | 100.0% | 42.03 | 103.881 | 207.203 | 305.54 | 0.0% | `{"200": 212}` |
| 10 | 154 | 154 | 0 | 100.0% | 29.69 | 297.583 | 1050.354 | 1345.509 | 0.0% | `{"200": 154}` |
| 25 | 136 | 136 | 0 | 100.0% | 23.46 | 898.306 | 2577.732 | 3702.622 | 0.0% | `{"200": 136}` |
| 50 | 158 | 158 | 0 | 100.0% | 22.09 | 1733.265 | 3764.083 | 4545.269 | 0.0% | `{"200": 158}` |

### Endpoint Breakdown (Concurrency = 50)

| Endpoint | Req | OK | Fail | RPS | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GET /api/v1/alerts` | 31 | 31 | 0 | 4.34 | 1659.629 | 1701.179 | 3228.03 | 4454.423 | 4975.609 |
| `GET /api/v1/conversations` | 32 | 32 | 0 | 4.47 | 1950.478 | 1898.586 | 3930.427 | 4191.029 | 4220.627 |
| `GET /api/v1/dashboard/overview` | 32 | 32 | 0 | 4.47 | 1828.191 | 1572.447 | 3791.628 | 4694.814 | 5055.351 |
| `GET /health` | 32 | 32 | 0 | 4.47 | 1526.695 | 1120.96 | 3400.223 | 3714.173 | 3762.843 |
| `POST /api/v1/analyze/preview` | 31 | 31 | 0 | 4.34 | 1697.927 | 1539.867 | 3912.354 | 4138.733 | 4158.949 |

## C. Stress Testing Results

- **Stop Condition**: stopped at concurrency=150: error_rate_pct=74.566 >= 10.0

| Phase / Concurrency | Requests | OK | Failed | Error % | Timeout % | RPS | Mean (ms) | P95 (ms) | P99 (ms) | Max (ms) | Peak RSS (MB) | Peak CPU % | Min Free RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stress c=10 | 60 | 60 | 0 | 0.0 | 0.0 | 14.25 | 560.289 | 1677.981 | 2448.688 | 2817.269 | 215.81 | 105.4 | 614.3 |
| Stress c=25 | 82 | 82 | 0 | 0.0 | 0.0 | 16.06 | 1076.782 | 2261.755 | 2806.222 | 3083.306 | 216.02 | 112.3 | 688.2 |
| Stress c=50 | 119 | 119 | 0 | 0.0 | 0.0 | 18.59 | 1787.921 | 3306.904 | 3795.27 | 3975.666 | 224.71 | 209.4 | 743.9 |
| Stress c=75 | 133 | 133 | 0 | 0.0 | 0.0 | 17.9 | 2600.328 | 4091.257 | 5209.638 | 5339.995 | 227.59 | 193.1 | 688.4 |
| Stress c=100 | 128 | 128 | 0 | 0.0 | 0.0 | 20.13 | 2764.607 | 4311.838 | 4687.432 | 4786.599 | 233.43 | 164.5 | 620.6 |
| Stress c=125 | 162 | 162 | 0 | 0.0 | 0.0 | 21.17 | 3424.333 | 4886.708 | 5460.087 | 5756.391 | 231.63 | 212.6 | 666.6 |
| Stress c=150 | 173 | 44 | 129 | 74.566 | 74.566 | 11.56 | 9483.121 | 12702.069 | 13037.493 | 13312.316 | 241.84 | 187.8 | 724.6 |
| Recovery c=2 | 3 | 1 | 2 | 66.667 | 66.667 | 0.29 | 6706.793 | 10048.439 | 10050.942 | 10051.568 | 241.36 | 5.8 | 465.2 |

## D. Spike Testing Results

| Phase | Concurrency | Requests | OK | Failed | Error % | RPS | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 99 | 99 | 0 | 0.0 | 24.6 | 60.954 | 45.505 | 136.329 | 147.647 | 149.677 |
| spike_25 | 25 | 82 | 82 | 0 | 0.0 | 15.61 | 1128.906 | 855.376 | 2880.032 | 3060.16 | 3520.809 |
| spike_50 | 50 | 111 | 111 | 0 | 0.0 | 17.63 | 1792.956 | 1626.033 | 3156.511 | 3710.029 | 3729.318 |
| recovery | 2 | 167 | 167 | 0 | 0.0 | 32.79 | 53.372 | 43.355 | 119.419 | 140.685 | 157.09 |

- **Recovery Time to Baseline P95**: `0.0 s`
- **Operational After Spike (`/health`)**: `True`

## E. Resource Utilization & Integrity

- **load_test**: DB integrity=`ok`, end DB size=`4.695 MB`, peak process CPU=`177.6%`, peak process RSS=`215.43 MB`, min available system RAM=`551.4 MB`
- **stress_test**: DB integrity=`ok`, end DB size=`6.451 MB`, peak process CPU=`212.6%`, peak process RSS=`241.84 MB`, min available system RAM=`614.3 MB`
- **spike_test**: DB integrity=`ok`, end DB size=`7.734 MB`, peak process CPU=`210.8%`, peak process RSS=`240.65 MB`, min available system RAM=`347.6 MB`

## Charts

- [Latency vs Concurrency](chart_latency_vs_concurrency.svg)
- [Throughput vs Concurrency](chart_throughput_vs_concurrency.svg)
- [Error Rate vs Concurrency](chart_error_rate_vs_concurrency.svg)
- [Resource Utilization](chart_resource_utilization.svg)
