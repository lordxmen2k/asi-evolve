## [0.1.4] — 2026-09-25

### Fixed

- **No more writes to the vendored package tree.** v0.1.0-0.1.3 created a
  symlink inside `asi_evolve/_vendor/ASI_Evolve/experiments/<name>` pointing
  at the user's output dir. This made the log messages say "Code written to
  ...site-packages/asi_evolve/_vendor/..." which looked like the framework
  was writing inside the installed package. It also failed on system
  site-packages (read-only) on Windows. v0.1.4 replaces the symlink hack with
  a class-level attribute override: the upstream `Pipeline.__init__` reads
  `_asi_evolve_override_base_dir` and writes directly to the user's
  `--output` dir. The vendored tree is never touched at runtime.

### Added

- **`--inter-call-delay SECONDS`** (CLI / `inter_call_delay_seconds` on
  `RunOptions`). Sleep N seconds AFTER each successful LLM call. Helps users
  on providers with strict per-minute quotas (e.g. MiniMax-M3 during peak
  hours) throttle themselves out of 429s. Default 0 (no delay).

- **`--max-consecutive-connection-failures N`** (CLI /
  `max_consecutive_connection_failures` on `RunOptions`). Circuit-breaker:
  after N consecutive `APIConnectionError` failures (TCP reset, server
  disconnect, etc.) the runner stops with `StopReason("connection_failures",
  ...)` instead of burning through another 9-minute retry budget per step.
  Default 3.

- **6 new local-model provider families**: `ollama` (port 11434), `lmstudio`
  (port 1234), `llamacpp` (port 8080), `vllm` (port 8000), `koboldcpp`
  (port 5001), `textgen` (port 7860). Auto-detected from `--base-url` —
  just point at the running local server. No API key needed (falls back to
  `"EMPTY"`). Each family gets a sensible default model + max_tokens.

- **`--version` / `-V` CLI flag.** Previously `asi-run --version` dumped
  full help + an "arguments required" error. Now exits 0 with the
  formatted version string and short-circuits before required-arg
  validation. Implemented via argparse's native `version` action.

- **`logger.error_trace(label, exc)` helper.** Replaces the upstream
  framework's `self.logger.error(traceback.format_exc())` calls (6 spots
  in `pipeline/main.py`) with a one-line summary to stdout and the full
  traceback to `experiment_dir/logs/errors.log`. Long Python stacks no
  longer pollute the run console.

- **Ctrl-C actually stops the run.** First Ctrl-C sets the soft-stop flag
  + prints "finishing current step". Second Ctrl-C restores the default
  SIGINT handler and re-raises `KeyboardInterrupt` — exits with code 130
  within a second, even mid-LLM-call. Verified end-to-end via subprocess.

- **Circuit breaker raises `CircuitBreakerTripped` mid-run.** When the
  `--max-consecutive-connection-failures` threshold is hit, the LLMClient
  sets `_circuit_breaker_tripped=True`. The very next `chat()` that fails
  re-raises `CircuitBreakerTripped` instead of going through the full
  9-minute retry budget, so `runner.run()` exits immediately.

- **`python -m asi_evolve` canonical entry point** (alongside `asi-run`).
  On Windows + Git Bash with multiple Python installs (system 3.14 +
  venv 3.11 + MSYS), the `asi-run.exe` console-script entry point lands
  in whichever Python `pip` resolves to, which is often the wrong one.
  `python -m asi_evolve` always uses whichever Python you actually
  invoke, so it's the foolproof way to run the CLI when PATH has shadow
  Pythons. Both invocations accept identical flags.

- **`install.sh` / `install.bat` helper scripts** that build the wheel
  and install it via `python -m pip` so it always lands in the active
  Python. No "which pip" / venv-activation dance required.

### Changed

- **Plateau counter now ticks on failed steps too.** A round where
  `pipeline.step` doesn't advance (LLM dropped the request, eval script
  crashed, etc.) increments `rounds_since_improvement` instead of being
  silently ignored. With `--plateau 3`, this means a connection-flooded
  run will stop in ~3 dead steps instead of running the full budget.

- **Runner drives `pipeline.run(max_steps=1)` in a tight loop.** v0.1.0-0.1.3
  called `pipeline.run(max_steps=max_rounds)` once and let upstream loop
  internally, which meant the runner couldn't react to soft-stops or
  circuit-breaker state between rounds. v0.1.4 round-steps so the
  circuit-breaker, plateau counter, and Ctrl-C handler are all checked
  between rounds.

# CHANGELOG

All notable changes to `asi-evolve` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] — 2026-09-25

### Fixed

- **Multi-strategy path resolution on Windows.** v0.1.1's cygpath fix
  converted the eval-script path to `/c/Users/...` form, but on some
  Windows setups (e.g., folders whose names contain non-ASCII characters
  or live in paths that Git Bash's `/c/` mount doesn't expose), the
  converted path resolved to a file Python couldn't see. Now we try three
  strategies in order: (1) `cygpath -u` if available AND the result
  resolves, (2) forward-slash Windows form (`C:/Users/foo/eval.sh`), (3)
  strip the `\\?\` extended-length prefix that `Path.resolve()` adds on
  Windows. The framework now finds the eval script in every common
  Windows layout.

## [0.1.1] — 2026-09-25

### Fixed

- **Windows + Git Bash path mangling.** When invoking `bash eval.sh` from a
  per-step cwd, MSYS would strip the drive-letter colon from Windows paths
  (`C:\Users\foo\eval.sh` → `CUsersfooeval.sh`), making the script
  unfindable. Now: on `os.name == "nt"`, run `cygpath -u` to convert the
  script path to a true POSIX form (`/c/Users/foo/eval.sh`) before passing
  to bash. Git Bash ships `cygpath` so this is portable. Adds 1 dep-free
  import and 9 lines to the vendored `engineer.py`.

## [0.1.0] — 2026-09-24

### Added

- First public release. Wrapper around the ASI-Evolve (arXiv:2603.29640) autonomous
  evolutionary-search framework.
- **CLI (`asi-run`)** with comprehensive argparse: problem / initial / evaluator /
  eval-script / cognition / provider / base-url / api-key / model / sampling /
  thinking-effort / max-rounds / max-hours / plateau / threshold / --serve / port / host.
- **Library import** — `from asi_evolve import Runner; Runner(RunOptions(...)).run()`.
- **Cross-provider support** for 12 providers: MiniMax (recommended default),
  OpenAI, Anthropic, Google Gemini, OpenRouter, xAI Grok, DeepSeek, Mistral,
  Together, Groq, Fireworks, plus any local OpenAI-compatible server (Ollama,
  LM Studio, vLLM, LocalAI).
- **`--serve` Flask dashboard** with 7 JSON endpoints and a single-page
  HTML+CSS+JS UI that polls every 2 seconds for live monitoring.
- **Stop conditions** (new code; upstream only has `--steps N`):
  plateau (`--plateau K`), wall-clock (`--max-hours H`), score-threshold
  (`--threshold T`), and composite first-of semantics.
- **Eval-signal check** — heuristic that warns when the evaluator returns
  constant output, tiny ranges, all NaN, or high-variance noise.
- **MiniMax-M3 thinking-effort dial** — per-agent config (researcher=high,
  manager=high, engineer=low, analyzer=low) saves tokens on cheap calls.
- **5 working examples** in `examples/`:
  - `01_quickstart.py` — library import, bundled `circle_packing_demo`
  - `02_inference_scheduler.py` — real LLM serving scheduler problem
  - `03_stop_conditions.py` — 7 stop-condition scenarios
  - `04_cross_provider.py` — 15 provider URL detection
  - `05_eval_signal_check.py` — 6 weak-evaluator scenarios
- **Comprehensive README** with full source of all 5 examples embedded inline
  for PyPI users (private-repo + cross-project rule compliance).
- **68 tests** covering providers, runner, dashboard, CLI smoke (`pytest`).
- **Lazy imports** of the vendored upstream so `asi-run --help` runs in 63ms.

### Vendored upstream

- ASI-Evolve at commit `fb8a67e552e25cf8b7144d4e7f1a17f665055130` (HEAD on `main`,
  2026-04-17, paper typo fix). Recorded at `src/asi_evolve/_vendor/ASI_Evolve/VENDORED_SHA`.

### License

- Wrapper code: **MIT** (`LICENSE`).
- Vendored upstream: **Apache License 2.0** (`LICENSE-VENDORED`).
- Citation requirements: `NOTICE`.

### Citation

If you publish results:

```
@misc{asi-evolve-paper,
  title   = {ASI-Evolve: An Agentic Framework for Autonomous Evolutionary Search},
  author  = {{GAIR-NLP}},
  year    = {2026},
  journal = {arXiv preprint arXiv:2603.29640}
}
```

[0.1.0]: https://github.com/lordxmen2k/asi-evolve/releases/tag/v0.1.0

## [0.1.3] — 2026-09-25

### Fixed

- **Bash resolution + diagnostic logging.** On Windows, `subprocess.Popen(["bash", ...])` may resolve to a bash that doesn't understand POSIX-style paths even after our cygpath conversion. v0.1.3 explicitly resolves bash.exe from `C:/Program Files/Git/bin/bash.exe` (the canonical Git Bash location) and adds stderr diagnostic logging so future failures show the exact path being passed.
