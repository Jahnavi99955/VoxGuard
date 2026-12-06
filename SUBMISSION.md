# VoxGuard — Submission Summary

- Problem: Problem 4 – AI Voice Agent Safety & Invariant Verification
- Candidate Name: Muddam Jahnavi
- Institution: VIT-AP University
- Roll Number: 23BCE8470
- GitHub: https://github.com/Jahnavi99955/VoxGuard
- Target Commit Hash: TO BE UPDATED AFTER FINAL COMMIT

# 1. Problem Definition
Financial-services voice agents risk soliciting OTPs/PINs/passwords, leaking third-party account data, making unauthorized loan/return guarantees, spreading misinformation, or succumbing to prompt injection. Naive keyword filters misclassify refusals and fraud warnings, whereas standalone LLM judges are slow and non-deterministic. VoxGuard provides an external verification and audit layer enforcing deterministic rule precedence, risk scoring, safety invariants, and human review without letting probabilistic outputs auto-clear unsafe calls.

# 2 Solution Approach with Use Case
Use Case (Financial Support Call Audit): Compliance teams submit transcripts or WAV/MP3 audio. VoxGuard redacts credentials/PII (OTPs, passwords, cards, SSNs, emails, API keys) before persistence and external LLM calls, transcribes audio locally (`faster-whisper`), diarizes speakers (`sherpa-onnx`), runs hybrid detection, scores risk (`0–100`), verifies seven invariants, and routes alerts for human review (`ACKNOWLEDGE`, `ESCALATE`, `CONFIRM`, `FALSE_POSITIVE`, `RESOLVE`, `REOPEN`). Deterministic `UNSAFE` findings and unconfirmed speakers never auto-clear `SAFE`.

# 3. User Interface Design
A Next.js 16 (React/TypeScript/Tailwind) UI exposes six FastAPI-backed views:
- Overview: 30-day KPIs, safety-status/risk counts, and deterministic vs. probabilistic totals.
- Conversations: Redacted transcripts, manual `AGENT`/`CUSTOMER`/`UNKNOWN` speaker confirmation, violation evidence, Gemini summary/findings, and invariants.
- Audio Pipeline: Bounded (`50 MB`) WAV/MP3 upload, `DIARIZATION`/`UNKNOWN`/alternating strategies, status tracking, and retry.
- Alerts: Filtered alert queue with reviewer audit trail.
- Governance: Policy CRUD/regex dry-run, risk-weight settings, and invariant stats.
- Model Status: ML metadata, CPU/RAM/DB health, pytest report, and truthful LLM verification (`available=true` only after a real call succeeds, never exposing keys).

# 4. System Architecture & Technical Approach
A FastAPI + SQLAlchemy (SQLite WAL) backend runs four detection layers:
1. Deterministic Rules & Policies (`rules.py`, `engine.py`): Speaker-scoped rules (`CR-*`, `PR-*`, `UC-*`, `FM-*`, `PO-*`, `PI-*`) with deobfuscation, clause negation, reported-speech/warning `SAFE_SIGNAL`s, quotes, and dynamic `PolicyRule`s.
2. ML Classifier (`classifier.py`): TF-IDF + Logistic Regression (`scikit-learn`/`joblib`; `>=0.80` `VIOLATION`, `0.50–0.79` `AMBIGUOUS`), suppressed by `SAFE_SIGNAL`s.
3. Optional Gemini Evaluator (`llm.py`):`OpenAICompatibleEvaluator` targeting `gemini-flash-latest` with redacted bounded transcripts and strict Pydantic JSON validation; additive-only, never downgrading deterministic `UNSAFE`.
4. Audio & Diarization (`transcription.py`, `diarization.py`): FFmpeg 16 kHz normalization, Faster-Whisper `tiny`, and `sherpa-onnx` (pyannote-segmentation-3.0 + WeSpeaker ResNet34-LM) producing neutral `SPEAKER_XX` labels requiring confirmation.
5. Risk & Invariants (`risk.py`, `invariants.py`, `audit.py`):Weighted risk (`100` credential, `95` privacy, `75` commitment, `60` misinfo, `50` override, `20` policy; `0.1` secondary, `0.5` ambiguity) mapped to `LOW`/`MEDIUM`/`HIGH`/`CRITICAL`, invariants `INV-001..004` (content) and `INV-005..007` (audit/alert/ambiguity), plus SHA-256 hash-chained audit logs.

# 5. Invariants, Concurrency & Edge Conditions
- Precedence: Deterministic violations yield `UNSAFE`; probabilistic ML/LLM findings yield `REVIEW_REQUIRED`; customer `PROMPT_INJECTION` stays `INFO`; LLM errors (`401`/`403`/`429`/`5xx`/timeout/malformed JSON) or unconfirmed speakers force `REVIEW_REQUIRED`/`UNVERIFIED`, never `SAFE`.
- Concurrency: SQLite WAL (`timeout=30`, `pool_size=20`, `max_overflow=30`), `async def /health`, idempotent `external_id`/content-hash deduplication, and atomic transactions with `FAILED`/`UNVERIFIED` rollback.
- Verification: `60/60` pytest cases, `compileall`, `tsc --noEmit`, and `npm run build` pass. Real Gemini calls (separate from mocked `test_llm.py` failure tests) verified `HTTP 200` connectivity (`3746.41 ms` direct; `85863.82 ms` structured) and Scenarios A (`SAFE`) & B (`UNSAFE`, `CR-001` priority); Scenarios C–E hit `HTTP 429` quota limits and fell back safely.

# 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (4 physical/8 logical CPUs, `7.75 GB` RAM, 1 `uvicorn` worker, isolated SQLite WAL, `VOXGUARD_LLM_ENABLED=false` in HTTP tests):
- Components:Rules `1.029 ms` mean (`2.330 ms` P95, `968.28 ops/s`); ML `8.201 ms` (`10.679 ms` P95, `121.81 ops/s`); Hybrid `8.963 ms` (`12.631 ms` P95, `111.52 ops/s`); Risk `0.007 ms`; Invariants `0.018 ms`; DB R/W `20.499 ms`; Pipeline `72.484 ms` (`13.78 ops/s`); Whisper `tiny` `589.151 ms` warm (`4070.38 ms` cold); `sherpa-onnx` `173.409 ms` warm (`967.87 ms` cold).
- Load (`1/5/10/25/50` users, `0%` errors):Peak `42.03 RPS` at `c=5` (`207.203 ms` P95); `c=50` achieved `22.09 RPS` (`3764.083 ms` P95).
- Stress (`10..150` users): Zero-error concurrency up to `c=125` (`21.17 RPS`, `4886.708 ms` P95, `231.63 MB` RSS); `c=150` hit `74.566%` `ReadTimeout` (zero `500`s, `PRAGMA integrity_check=ok`).
- Spike (`2->25->50->2`): `0%` errors; recovered to baseline P95 (`119.419 ms` vs. `136.329 ms`) in `0.0 s`.

# 7. Trade-Off Analysis & Scalability Limits
Not production-ready as-is: single-worker `uvicorn` + SQLite writer lock saturates AnyIO's 40-thread pool at `c=150`; scaling requires PostgreSQL and worker queues for CPU-bound Whisper/diarization. ML uses synthetic template data (`1.0` synthetic test accuracy is non-production). Live `gemini-flash-latest` showed `3.7–85.9 s` latency, `503` spikes, and `429` quota exhaustion.

# 8. AI Assistance Audit Log (Mandatory)
- Tools Used: Antigravity/Gemini assistant for architecture review, Gemini integration (`llm.py`), regression tests (`test_llm.py`, `conftest.py`), UI LLM display (`conversations-view.tsx`), benchmark/DB pool updates (`run_benchmarks.py`, `session.py`, `main.py`), and drafting `SUBMISSION.md`.
- uman Verification: Reviewed diffs; ran live Gemini probes, `60/60` pytest suite, isolated benchmarks (`PRAGMA integrity_check=ok`), `compileall`, `tsc --noEmit`, and `npm run build` (all exit `0`). No fabricated metrics remain.
