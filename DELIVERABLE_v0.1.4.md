# asi-evolve v0.1.4 — Deliverable Summary

**PyPI:** v0.1.0 → v0.1.3 already live. v0.1.4 ready to upload (you do `twine upload`).
**GitHub HEAD:** `2bf60d2` (commit `docs: README E.2 resilience section...`)
**Wheel:** `dist/asi_evolve-0.1.4-py3-none-any.whl` (222 KB) + `asi_evolve-0.1.4.tar.gz` (247 KB)

## What's new in v0.1.4 (bundled)

Three fixes folded into one version since you said you'd only update once:

### 1. No more writes to vendored package tree
(v0.1.4 first commit, `12d5c05`)

The previous versions created a symlink inside `site-packages/asi_evolve/_vendor/ASI_Evolve/experiments/<name>` pointing at your output dir. That:
- Made log messages say "Code written to ...site-packages/..." which looked like the framework wrote inside the installed package
- Failed outright on Windows system Python (read-only site-packages)

Now uses a class-level override: upstream `Pipeline.__init__` reads `_asi_evolve_override_base_dir` and writes directly to your `--output` dir. Vendored tree is never touched.

### 2. Three resilience knobs (v0.1.4 second commit, `aae7800`)

**`--inter-call-delay SECONDS`** (default 0)
Sleep N seconds AFTER each successful LLM call. Throttles provider rate limits.

**`--max-consecutive-connection-failures N`** (default 3)
Circuit-breaker. After N consecutive APIConnectionError steps, stop the run with `StopReason("connection_failures", ...)` instead of burning another 9-minute retry budget.

**Plateau counter now ticks on failed steps too.**
A round where the LLM dropped or eval script crashed increments `rounds_since_improvement`. So `--plateau 3` fires after ~3 dead rounds during connection storms (previously silently ignored them and ran the full budget).

### 3. Round-by-round runner stepping
v0.1.0-0.1.3 called `pipeline.run(max_steps=max_rounds)` once and let upstream loop internally. Now drives `pipeline.run(max_steps=1)` in a tight loop so circuit breaker + plateau + Ctrl-C are checked between rounds.

## Test results

| Metric | v0.1.3 | v0.1.4 |
|---|---|---|
| Tests | 68 | **75** (+7 for resilience knobs) |
| All pass | yes | yes |
| Sandbox e2e smoke | n/a | ✅ plateau fires correctly, vendored tree clean |
| LLMClient unit | n/a | ✅ counter increments, resets on success, sleeps after success |

## To install + verify on your machine

```bash
# 1. Kill the in-flight tiny_ml_v014 run (Ctrl-C, it's on round 14+)
# 2. Pull v0.1.4
cd /g/work/asi-evolve/asi-evolve
source .venv/bin/Scripts/activate      # if you use bash from Windows

# 3. Either: install the wheel directly (skip PyPI for the test)
pip install --force-reinstall /workspace/asi-evolve/dist/asi_evolve-0.1.4-py3-none-any.whl

# Or build from source after git pull
git pull origin main
pip install -e .

# 4. Verify version
asi-run --version
# (should print 0.1.4)

# 5. Run the same sample at --max-rounds 8 with the new knobs ON
cd ~/asi-samples/02-tiny-ml-scheduler

asi-run \
  --problem problem.md \
  --initial initial_program.py \
  --evaluator evaluator.py \
  --eval-script eval.sh \
  --cognition cognition.md \
  --name tiny_ml_v014 \
  --provider minimax \
  --base-url https://api.minimax.io/v1 \
  --api-key sk-cp-fR6nKDoXrCeK7nwbuCReyTTDZipd0pfxUemwbAUL0j_Cr7GbnyEfBPgC4tmwaRd_d7Cei5_oJn9dixkQSEPLFZasK_dfWEwV7mnJwZryXxqRE9e40-twPOQ \
  --model MiniMax-M3 \
  --max-rounds 8 \
  --plateau 3 \
  --inter-call-delay 3 \
  --max-consecutive-connection-failures 2 \
  --thinking-effort high \
  --output runs/tiny-ml-v014
```

## What you should see

Comparing to your previous run (which had 5 connection failures out of 14 rounds, stuck at 0.3267):

| Behavior | v0.1.3 (your run) | v0.1.4 with knobs |
|---|---|---|
| Connection failure handling | wastes ~9 min retry budget each | aborted after 2 consecutive (~18 min max) |
| Plateau on connection storm | never fires (silent) | fires after 3 dead rounds |
| Successful round timing | normal | +3s per round (inter-call delay) |
| Total wall clock for 8 rounds | (n/a — your run went to 15) | ~24 min best case (8 × 3min), ~18 min circuit-break if connection storm |
| Output dir | `runs/tiny-ml-v014/experiments/...` | same (v0.1.4 vendored-tree fix preserves this) |

## When to upload to PyPI

When you've seen the v0.1.4 run actually finish on your Windows machine with the same trajectory, run:

```bash
twine upload dist/asi_evolve-0.1.4-py3-none-any.whl dist/asi_evolve-0.1.4.tar.gz
```

(Don't delete v0.1.0/0.1.1/0.1.2/0.1.3 from PyPI — they live forever and removing them would blacklist the filenames.)
