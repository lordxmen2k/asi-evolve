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

- **`--researcher-mode {diff,full}`** for small local models. The upstream
  Researcher defaults to diff mode (emit `<<<<<<< SEARCH` / `>>>>>>> REPLACE`
  blocks applied to the parent code). Small local models like
  `qwen2.5-coder:7b` and `llama-3.1-8b` produce diffs whose search-text
  rarely matches the source — every round logs a `Search text not found`
  warning and forces a wasteful full-rewrite retry. Set `--researcher-mode
  full` to skip diff entirely. Strong cloud models (MiniMax-M3) still
  default to `diff` (saves tokens on large files).

- **Auto-injected program-interface block in `input.md`.** The wrapper
  now extracts the function signature (e.g. `def schedule(queue,
  gpu_state)`) and every dict-key access (`gpu_state["memory_budget_gb"]`,
  `req["model_id"]`, etc.) from `initial_program.py` using `ast` and
  regex, and prepends a "## Program Interface" section to `input.md`.
  This tells the LLM exactly what fields are valid, so it stops
  inventing nonexistent ones like `gpu_state["latency_budget_ms"]`
  that crash at runtime with `KeyError`. Plus 4 unit tests.

- **Duplicate-candidate warning to console.** When the LLM emits the
  byte-identical code across consecutive rounds (small local models at
  temperature=0 get stuck in a local minimum and copy themselves), the
  wrapper prints `[asi-evolve] round N: LLM produced a byte-identical
  candidate (K prior copies in DB). Try --temperature=0.7 or a stronger
  model.` The user can tell from the score alone whether progress is
  happening — this surfaces the underlying stagnation. Plus 3 unit tests.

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

- **Default temperature 0.0 → 0.3; fixed seed removed.** Combined with
  `temperature=0`, the hard-coded `seed=42` in the config made small
  local models (qwen2.5-coder) produce byte-identical output round after
  round — they couldn't escape the local minimum without sampling
  variance. v0.1.4 raises the default to `0.3` (the LLM breaks out of
  the local min) and drops the fixed seed (lets the API use fresh
  per-call sampling). Strong cloud models can still get deterministic
  behavior with `--temperature=0.0`.

- **HTTP keepalive disabled on the OpenAI SDK client.** The default
  `httpx.Client` used by `openai.OpenAI` pools TCP connections and
  reuses them across calls. On Windows + long-running sessions a
  connection can go half-open (firewall idle timeout, VPN reconnect,
  sleep/wake) without the kernel noticing — the next read blocks
  forever. v0.1.4 passes a custom `httpx.Client` with
  `max_keepalive_connections=0, keepalive_expiry=0` so every chat
  completion opens a fresh TCP connection. ~30ms handshake per call,
  zero wedged-socket hangs. Falls back to OpenAI defaults if `httpx`
  isn't installed.

- **Console: zero eval-error noise.** Eval crashes (`KeyError`,
  `NameError`, `SyntaxError`, etc.) used to dump the full Python
  traceback to the user's console. v0.1.4 shortens them to a single
  `Eval failed: KeyError: 'foo'  →  step_1/code:17` line and writes the
  full traceback to `experiment_dir/logs/errors.log` for grep. The
  console progress stream now only shows score changes and round
  summaries.

- **Daemon-thread Ctrl-C handler.** v0.1.4's `runner.run_with_interrupt()`
  runs the entire runner loop in a daemon worker thread so the main
  thread stays free to receive SIGINT. On Windows + Git Bash, where
  CPython can't deliver SIGINT while the main thread is blocked in a
  C-level `httpx` socket read, this is the only reliable way to
  interrupt a hung run. Second Ctrl-C calls `os._exit(130)` so the
  interpreter exits immediately, killing the daemon worker with it.

### Fixed

- **Markdown code-fence stripping.** Some LLMs (qwen2.5-coder in
  full-rewrite mode, in particular) wrap their entire output in
  ````` ```python ... ````` fences. The Engineer wrote that verbatim
  to the candidate `code` file, and the eval script crashed on
  line 1 with `SyntaxError: invalid syntax`. v0.1.4 strips leading/
  trailing fences (with or without language tag) before writing.
  Plus 4 unit tests.

- **`get_sentence_embedding_dimension` FutureWarning.** Modern
  sentence-transformers renamed the method to
  `get_embedding_dimension`. v0.1.4 calls the new name first and
  falls back to the old one, so the deprecation warning no longer
  pollutes every run console.

- **Silent exit 2 on missing input files.** v0.1.4 raised a
  generic `FileNotFoundError` that Git Bash on Windows ate via
  stderr redirection. Now the wrapper prints
  `[asi-evolve] FATAL: input file not found: <path>` to BOTH
  stdout and stderr (with flush), plus argparse usage, so the
  error is impossible to miss.

- **Local-provider silent exit 2.** When `--provider ollama` (or
  any other local provider) was used without the matching env
  var, the CLI exited 2 silently. Root cause: a stray indent meant
  `return 2` was inside the outer `if not args.api_key:` block
  rather than the inner `else:` (cloud) branch. Fixed: `return 2`
  now only fires for cloud providers without a key. Local
  providers fall through to `args.api_key = "EMPTY"`.

- **Inner signal handler raised `signal only works in main thread`.**
  v0.1.4's `Runner.run()` installed `signal.signal()` from the
  daemon worker thread created by `run_with_interrupt()`. Python's
  signal module only permits handler installation from the main
  thread. Fixed: the inner handler was removed; `run_with_interrupt()`
  owns all signal handling, and `Runner.run()` is now safe to call
  from any thread.

- **Plateau tick on eval crashes.** When the LLM produced code that
  crashed at runtime (e.g. `KeyError`), the Engineer recorded
  `score=0.0` and the broken node was added to the DB. The wrapper
  then ticked the plateau counter because the score didn't
  improve — but the LLM didn't produce a worse solution, it
  produced broken code. v0.1.4 detects this case (`score=0.0 +
  results.temp.error` non-empty) and skips the plateau tick so
  the run budget isn't wasted on a single eval-script bug.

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

### Changed

- **Auto-generated `init_cognition.py` now chunks the user's
  `cognition.md` by markdown headings / paragraphs** instead of
  dumping the entire file as a single 8000-char `CognitionItem`.
  Per-round retrieval becomes fine-grained (1-3 chunk matches
  instead of either the whole doc or nothing). Plus 2 unit tests.


### Network probe — MiniMax-M3 endpoint characterization (2026-09-25)

Before debugging the user's connection errors, we probed `api.minimax.io`
directly with `curl` + Python `httpx` to characterize the endpoint
without an LLM making calls.

Findings (without auth, so we couldn't probe long-call paths, but we
mapped the failure surface):

* **Reverse proxy**: `server: istio-envoy`. The endpoint is fronted
  by an Istio/Envoy gateway (Alibaba Cloud). Confirms there is a
  reverse-proxy layer between the client and MiniMax.
* **TLS**: TLSv1.3 + HTTP/2. Cert valid 1 day. Issuer: ack-agent-identity-proxy.
* **Latency floor**: ~50-100ms for auth-fail round-trip.
* **No rate-limiting on auth-fail**: 5 consecutive failed-auth requests
  all completed in <100ms with 401 each (the user's wrapper retry
  loop would hammer it freely).
* **Health endpoints**: `/ping` returns 200 in 82ms; no `/v1/ping`,
  `/v1/health`, or `/v1/status`.
* **Param shapes for reasoning_effort**: server accepts
  `reasoning_effort`, `thinking_effort`, `reasoning`, and
  `enable_thinking` (all return 401, but auth-fail path is
  consistent — the body parsing reaches MiniMax in all shapes).
  `thinking={"type":"enabled","budget_tokens":N}` takes ~500ms
  (vs 80-90ms for the others), suggesting the gateway does
  budget-validation work on this shape.
* **No half-open sockets in idle state**: fresh connection per
  request; we never saw a 503 or timeout during the probe.

Next step (when user rotates their API key): run
`MINIMAX_API_KEY=sk-cp-... python tests/manual/probe_minimax.py`
to characterize the **long-thinking** path with real auth — that's
where the user's high-thinking 60-180s calls get hung.
