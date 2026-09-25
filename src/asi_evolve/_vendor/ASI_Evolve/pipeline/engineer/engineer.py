"""Engineer agent implementation."""

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..base import BaseAgent


_FENCE_PATTERN = re.compile(
    r"^\s*```(?:python|py|Python|PY)?\s*\n"  # opening fence (optional language)
    r"(.*?)"                                   # code body (non-greedy)
    r"\n?\s*```\s*$",                          # closing fence
    re.DOTALL | re.MULTILINE,
)


def _strip_markdown_fences(code: str) -> str:
    """Remove markdown code fences that some LLMs (qwen2.5-coder in
    particular) wrap their full-file rewrites in. Returns the inner
    code as-is if no fence is present, or if multiple non-fenced
    blocks are present (returns the full input unchanged in that
    case to avoid false positives).
    """
    if "```" not in code:
        return code
    match = _FENCE_PATTERN.match(code)
    if match:
        return match.group(1)
    # No clean fence match — try a more forgiving pass: drop any
    # line that's purely a fence marker (```python, ```py, ```).
    lines = code.splitlines()
    cleaned = [
        line for line in lines
        if not re.match(r"^\s*```(?:python|py)?\s*$", line)
    ]
    return "\n".join(cleaned)


def _shorten_eval_error(stderr: str, max_chars: int = 400) -> str:
    """Condense an eval-script stderr down to its last useful line.

    A typical Python traceback in stderr looks like:
        Traceback (most recent call last):
          File "C:/.../evaluator.py", line 148, in <module>
            result = evaluate(sys.argv[1])
          File "C:/.../evaluator.py", line 121, in evaluate
            candidate = load_candidate(code_path)
          ...
          File "C:/.../step_1/code", line 17, in schedule
            if used_mem + cost <= budget and total_runtime + ... <= gpu_state["latency_budget_ms"]:
        KeyError: 'latency_budget_ms'

    The user only needs:
        KeyError: 'latency_budget_ms'  at  step_1/code:17

    Drop the traceback frames, keep the error type + location. The
    full stderr still goes into log_dir/errors.log via error_trace()
    so users who need the full stack can grep for it.
    """
    if not stderr:
        return ""
    stderr = stderr.strip()
    # Find the last non-indented line that looks like an exception
    # type. Format: "KeyError: 'foo'" / "NameError: name 'bar' not
    # defined" / "SyntaxError: invalid syntax"
    lines = stderr.splitlines()
    last_exc_line = None
    for line in lines:
        # Exception lines don't start with whitespace
        if line and not line[0].isspace() and ":" in line:
            # Heuristic: starts with capital letter or ends with "Error"
            first_token = line.split(":", 1)[0]
            if first_token.endswith("Error") or first_token.endswith("Exception"):
                last_exc_line = line
    # Also grab the last "File ..." frame to give the user a hint
    # about which line in their code is wrong
    last_file_line = None
    for line in lines:
        if 'File "' in line and 'line ' in line:
            last_file_line = line.strip()
    if last_exc_line:
        if last_file_line:
            return f"{last_exc_line}\n  → {last_file_line}"
        return last_exc_line
    # No exception line found — return the tail (capped)
    tail = "\n".join(lines[-5:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def _dump_full_eval_stderr(logger, label: str, stderr: str) -> None:
    """Write the full eval-script stderr (with the Python traceback) to
    log_dir/errors.log. The console only sees the shortened summary.
    No-op if no log_dir is set (e.g. dry-run / smoke test outside of
    an experiment folder).
    """
    if not stderr or logger.log_dir is None:
        return
    try:
        import datetime as _dt
        errors_log = logger.log_dir / "errors.log"
        logger.log_dir.mkdir(parents=True, exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(errors_log, "a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] [{label}]\n{stderr}\n")
    except Exception:
        pass


class Engineer(BaseAgent):
    """
    Execute experiment code, parse metrics, and optionally apply an LLM judge.
    """

    def __init__(self, llm, prompt_manager):
        super().__init__(llm, prompt_manager, name="engineer")

    def run(
        self,
        code: str,
        experiment_dir: Path,
        eval_script: Optional[str] = None,
        timeout: int = 3600,
        task_description: str = "",
        judge_enabled: bool = False,
        judge_ratio: float = 0.2,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run one experiment candidate and return structured results.
        """
        self.logger.info("[Engineer] Starting experiment")

        experiment_dir = Path(experiment_dir)
        experiment_dir.mkdir(parents=True, exist_ok=True)

        code_file = experiment_dir / "code"
        # v0.1.4 patch: strip markdown code fences that some models
        # (qwen2.5-coder:7b in particular) wrap their output in. Without
        # this the eval script fails with "SyntaxError: invalid syntax"
        # on the very first line (```python). Common fence forms:
        #   ```python\n...\n```
        #   ```\n...\n```
        #   ```Python\n...\n```
        code = _strip_markdown_fences(code)
        code_file.write_text(code, encoding="utf-8")
        self.logger.info(f"[Engineer] Code written to {code_file}")

        results = {}
        error = None
        success = True
        start_time = time.time()

        if eval_script:
            eval_result = self._run_script(eval_script, experiment_dir, timeout)

            if eval_result["success"]:
                results = self._parse_results(experiment_dir)

                if "temp" not in results:
                    results["temp"] = {}
                results["temp"]["stdout"] = eval_result.get("stdout", "")
                results["temp"]["stderr"] = eval_result.get("stderr", "")

                if not results.get("success", False):
                    success = False
                    raw_error = results.get("temp", {}).get("error") or results.get("error", "Eval returned success=False")
                    error = _shorten_eval_error(raw_error)
                    # v0.1.4: write the error detail to evolve.log + errors.log
                    # via logger.info() so it's NOT considered ERROR level
                    # by the console (which is set to INFO). The user only
                    # needs the shortened summary in evolve.log; the full
                    # stderr with traceback goes to errors.log for grep.
                    self.logger.info(f"[Engineer] Eval failed: {error}")
                    _dump_full_eval_stderr(
                        self.logger, "Eval stderr",
                        results.get("temp", {}).get("stderr", ""),
                    )

                assert "eval_score" in results, "eval results must contain 'eval_score' field"
            else:
                success = False
                raw_error = eval_result.get("error", "Eval script failed")
                error = _shorten_eval_error(raw_error)
                # Same — info-level (not error-level) so console stays quiet.
                self.logger.info(f"[Engineer] Eval failed: {error}")
                _dump_full_eval_stderr(
                    self.logger, "Eval stderr", eval_result.get("stderr", ""),
                )
                results = {
                    "temp": {
                        "stdout": eval_result.get("stdout", ""),
                        "stderr": eval_result.get("stderr", ""),
                        "error": error
                    }
                }

        runtime = time.time() - start_time

        eval_score = results.get("eval_score", 0.0)
        self.logger.info(f"[Engineer] Eval score: {eval_score:.4f}")

        judge_score = None
        if judge_enabled and success:
            judge_score = self._run_judge(
                code=code,
                results=results,
                task_description=task_description,
            )
            self.logger.info(f"[Engineer] Judge score: {judge_score:.4f}")

        if judge_enabled and judge_score is not None:
            final_score = (1 - judge_ratio) * eval_score + judge_ratio * judge_score
        else:
            final_score = eval_score

        self.logger.info(f"[Engineer] Completed in {runtime:.2f}s, success={success}, final_score={final_score:.4f}")

        result = {
            **results,
            "score": final_score,
            "runtime": runtime,
            "success": success,
        }

        if judge_enabled:
            result["judge_score"] = judge_score

        return result

    def _run_script(
        self,
        script_path: str,
        cwd: Path,
        timeout: int,
    ) -> Dict[str, Any]:
        """Run the benchmark evaluator with timeout handling."""
        process = None
        try:
            # On Windows, the path passed to bash needs to be in a form
            # bash can resolve. Three options to try, in order:
            # 1. cygpath -u -> POSIX form (/c/Users/foo/eval.sh) — works
            #    for Git Bash. But some Windows folders have non-ASCII
            #    chars in their names (e.g. "asi-samples" with a Unicode
            #    hyphen), and the POSIX mount may not see them.
            # 2. Forward-slash Windows form (C:/Users/foo/eval.sh) —
            #    Windows Python's os.path.isfile resolves this fine,
            #    and Git Bash also accepts it.
            # 3. Original backslash form (C:\Users\foo\eval.sh) —
            #    works only if bash happens to be Windows-native bash
            #    or if the framework's Popen inherits the Windows env.
            #
            # We try (1) if cygpath is available AND the converted
            # path resolves. Otherwise fall back to (2). The original
            # (3) is the last resort and almost never works.
            if os.name == "nt":
                import shutil
                # Try cygpath first
                if shutil.which("cygpath"):
                    try:
                        converted = subprocess.check_output(
                            ["cygpath", "-u", script_path], text=True
                        ).strip()
                        if os.path.isfile(converted):
                            script_path = converted
                    except Exception:
                        pass
                # If cygpath didn't yield a valid file, try forward slashes
                if not os.path.isfile(script_path):
                    alt = script_path.replace("\\", "/")
                    if os.path.isfile(alt):
                        script_path = alt
                # If still not, try without the leading \\?\ prefix that
                # Path.resolve() sometimes adds on Windows
                if not os.path.isfile(script_path) and script_path.startswith("\\\\?\\\\"):
                    alt = script_path[4:]
                    if os.path.isfile(alt):
                        script_path = alt

            # Resolve bash explicitly. On Windows + Git Bash, "bash" on PATH
            # may resolve to a wrapper that doesn't understand /c/ paths.
            # We try the canonical Git Bash install paths first.
            bash_exe = "bash"
            if os.name == "nt":
                import shutil as _shutil
                for candidate in (
                    "C:/Program Files/Git/bin/bash.exe",
                    "C:/Program Files/Git/usr/bin/bash.exe",
                    _shutil.which("bash") or "",
                ):
                    if candidate and os.path.isfile(candidate):
                        bash_exe = candidate
                        break
            process = subprocess.Popen(
                [bash_exe, script_path],
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )

            stdout, stderr = process.communicate(timeout=timeout)

            return {
                "success": process.returncode == 0,
                "stdout": stdout,
                "stderr": stderr,
                "error": stderr if process.returncode != 0 else None,
            }

        except subprocess.TimeoutExpired:
            self.logger.warning(f"[Engineer] Script timeout after {timeout}s, terminating process tree...")

            stdout = ""
            stderr = ""

            if process:
                try:
                    try:
                        import psutil
                        parent = psutil.Process(process.pid)
                        children = parent.children(recursive=True)
                    except ImportError:
                        children = []
                        self.logger.warning("[Engineer] psutil not available, may not kill all subprocesses")

                    process.terminate()
                    try:
                        stdout, stderr = process.communicate(timeout=5)
                        self.logger.info("[Engineer] Process terminated gracefully")
                    except subprocess.TimeoutExpired:
                        self.logger.warning("[Engineer] Process not responding, force killing...")
                        process.kill()

                        for child in children:
                            try:
                                child.kill()
                            except Exception:
                                pass

                        try:
                            stdout, stderr = process.communicate(timeout=2)
                        except Exception:
                            pass

                    for child in children:
                        try:
                            child.wait(timeout=1)
                        except Exception:
                            pass

                except Exception as e:
                    self.logger.error(f"[Engineer] Error during process cleanup: {e}")

            time.sleep(0.5)

            return {
                "success": False,
                "timeout": True,
                "stdout": stdout if isinstance(stdout, str) else (stdout.decode() if stdout else ""),
                "stderr": stderr if isinstance(stderr, str) else (stderr.decode() if stderr else ""),
                "error": f"Timeout after {timeout}s"
            }

        except Exception as e:
            self.logger.error(f"[Engineer] Script execution error: {e}")
            if process and process.poll() is None:
                try:
                    process.kill()
                    process.wait(timeout=2)
                except Exception:
                    pass
            return {"success": False, "error": str(e)}

    def _parse_results(self, experiment_dir: Path) -> Dict[str, Any]:
        """Parse benchmark output files produced by the evaluator."""
        results_file = experiment_dir / "results.json"
        if results_file.exists():
            try:
                with open(results_file, "r") as f:
                    results = json.load(f)
                if not isinstance(results, dict):
                    self.logger.warning("[Engineer] results.json is not a dict, ignoring")
                    return {}
                return results
            except json.JSONDecodeError as e:
                self.logger.warning(f"[Engineer] results.json is corrupted: {e}, ignoring")
                return {}
            except Exception as e:
                self.logger.error(f"[Engineer] Failed to read results.json: {e}")
                return {}

        results_txt = experiment_dir / "results.txt"
        if results_txt.exists():
            try:
                return {"raw": results_txt.read_text()}
            except Exception as e:
                self.logger.error(f"[Engineer] Failed to read results.txt: {e}")
                return {}

        return {}

    def _run_judge(
        self,
        code: str,
        results: Dict[str, Any],
        task_description: str,
    ) -> float:
        """
        Run an optional LLM judge over the code and results.
        """
        try:
            prompt = self.get_prompt(
                "judge",
                code=code,
                results=str(results),
                task_description=task_description,
            )

            result = self.llm.extract_tags(prompt, call_name="engineer_judge")

            judge_score = result.get("score", 0.0)
            try:
                judge_score = float(judge_score)
                judge_score = max(0.0, min(100.0, judge_score))
            except (ValueError, TypeError):
                self.logger.warning("[Engineer] Failed to parse judge score, using 0.0")
                judge_score = 0.0

            judge_reason = result.get("reason", result.get("reasoning", ""))
            if judge_reason:
                self.logger.info(f"[Engineer] Judge reasoning: {judge_reason[:200]}...")

            return judge_score

        except Exception as e:
            self.logger.warning(f"[Engineer] Judge failed: {e}, using eval_score only")
            return 0.0
