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
