# Deploying asi-evolve to PyPI

Build, test, and ship the wrapper to PyPI. This follows the kronos-finance
pattern: the sandbox builds the artifacts; you (`twine upload`) ship them.

## Prerequisites

- A PyPI account with two-factor auth enabled.
- A PyPI **project-scoped token** (not account-wide). Pick "Entire account"
  scope unless you want per-project isolation.
- ~10 minutes.

## Step 1: Get a clean wheel + sdist

```bash
# From a fresh checkout of the repo
pip install build twine
python -m build            # builds dist/asi_evolve-X.Y.Z-py3-none-any.whl + sdist
```

This produces:
- `dist/asi_evolve-0.1.4-py3-none-any.whl` (~223 KB)
- `dist/asi_evolve-0.1.4.tar.gz` (~252 KB)

**For Windows developers with multiple Python installs**, use the helper
scripts in the repo root instead of raw `python -m build`:

```bash
./install.sh            # Git Bash / Linux / macOS
install.bat             # cmd.exe / Windows
```

The helper scripts:
1. Locate the active Python via `which python` (or `where python` on Windows)
2. Build the wheel via `python -m build --no-isolation`
3. Install via `python -m pip install --force-reinstall --no-user <wheel>`
4. Verify with `python -m asi_evolve --version`

The `--no-user` flag is critical on Windows when system site-packages is
read-only — pip silently falls back to the user-site
(`C:\Users\<you>\AppData\Roaming\Python\Python314\Scripts\`) without it,
which isn't on PATH. The script always passes `--no-user` so this never
happens.

Build will NOT print deprecation warnings on modern setuptools (>=77) if
you've removed the `License :: OSI Approved` classifier and use `license =
"MIT"` (SPDX string) in `pyproject.toml`. v0.1.4 is already configured this
way.

## Step 2: Verify the wheel locally

```bash
# Create a fresh venv to test the wheel without polluting your env
python -m venv /tmp/asi-eval-venv
/tmp/asi-eval-venv/bin/pip install --no-user dist/asi_evolve-0.1.4-py3-none-any.whl
/tmp/asi-eval-venv/bin/asi-run --version
/tmp/asi-eval-venv/bin/python -m asi_evolve --version
```

Both should print `asi-evolve 0.1.4`. If `asi-run` says "command not
found" but `python -m asi_evolve` works, your pip fell back to the user-site
— re-install with `--no-user`.

Verify `asi-run --help` mentions:
- `--problem`, `--initial`, `--evaluator`
- `--provider` including all 19 choices (12 cloud + 6 local + openai-compat)
- `--thinking-effort-high`, `--thinking-effort-low`
- `--inter-call-delay`, `--max-consecutive-connection-failures` (v0.1.4)
- `--serve`, `--plateau`, `--threshold`, `--max-hours`
- `--version` / `-V` (v0.1.4)

If any of these are missing, the package didn't include them — check
`pyproject.toml [project.scripts]` and re-build.

## Step 3: Run the test suite

```bash
pip install -e .[dev]
pytest tests/ -v
```

Expected: 89 passed (test count is bumped each time we add a new feature or
provider). v0.1.4 ships 89 tests across 4 files.

## Step 4: Authenticate with PyPI

```bash
# Use a project-scoped token, not account-wide
# The username is literally "__token__" with two underscores on each side
# The password is your PyPI token (looks like "pypi-..." or similar)

cat > ~/.pypirc <<EOF
[distutils]
index-servers =
    pypi

[pypi]
username = __token__
password = <PASTE_YOUR_TOKEN_HERE>
EOF

# Or use environment variables instead of a file:
#   export TWINE_USERNAME=__token__
#   export TWINE_PASSWORD=pypi-...
```

**Do not commit `.pypirc` or set TWINE_PASSWORD in any script that gets
logged.** Tokens are sensitive.

## Step 5: Upload to PyPI

```bash
# Always use --skip-existing on uploads after the first one; PyPI blacklists
# deleted filenames FOREVER, so never `twine upload --skip-existing=false`.
twine upload --skip-existing dist/*
```

For the **first** upload of a version:
```bash
twine upload dist/*
```

For subsequent uploads (new versions of the same project):
```bash
twine upload dist/asi_evolve-0.1.4*  # only this version
# or
twine upload dist/*                  # uploads everything in dist/
```

The `--skip-existing` flag prevents accidentally re-uploading a version that
already exists.

## Step 6: Verify on PyPI

1. Visit https://pypi.org/project/asi-evolve/
2. Confirm the version you uploaded is the latest.
3. Check the README renders correctly (PyPI uses the long_description from
   `pyproject.toml` or `README.md` — make sure both match what you expect).
4. Install from a fresh machine:
   ```bash
   pip install --no-user asi-evolve
   asi-run --version                       # should print "asi-evolve 0.1.4"
   python -m asi_evolve --version          # same
   asi-run --help                          # lists all 19 providers + flags
   ```

If `asi-run --version` returns "command not found" but
`python -m asi_evolve --version` works, the user installed without
`--no-user` and the entry point landed in the user-site. Re-install with
`pip install --no-user --force-reinstall asi-evolve`.

## Step 7: Tag the release on GitHub

```bash
git tag v0.1.4
git push origin v0.1.4
```

This pairs the PyPI artifact with a GitHub release so future-you can find
the exact commit that produced a given version.

## Yank (do NOT delete) a broken release

If you find a critical bug after publishing:
1. **Don't** `pip uninstall` and re-upload with the same version — the
   filename is blacklisted on PyPI forever.
2. Use the **Yank** button on the PyPI web UI (Project page → Versions → "Yank"):
   https://pypi.org/project/asi-evolve/#history
3. Yank marks the version as withdrawn but keeps the filename usable for
   future uploads of the *same* version (if you fix the bug).

The Yank workflow is the kronos-finance way (cross-project rule):
https://pypi.org/help/#yanked-releases

## Troubleshooting

### Twine asks for a username/password

Set them via env vars or `.pypirc` — see Step 4.

### "This filename was previously used by a file that has since been deleted."

**You already deleted a file from this name.** You cannot upload anything
using that filename again, ever. Bump the version (`0.1.0` → `0.1.1`) and
upload the new name.

### "The user 'X' isn't permitted to upload to project 'asi-evolve'."

Your token doesn't have permission for this project. Generate a new token
that explicitly grants access to `asi-evolve`.

### "File already exists"

PyPI won't let you re-upload an identical filename. Either:
- Bump the version.
- Use `--skip-existing` (safest).

### Long description (README) looks wrong

PyPI's renderer (readme_renderer) converts your README.md to PyPI-flavored
HTML. If something looks off (e.g., code blocks broken), fix the README and
re-build. Common issues:
- Inline HTML is stripped — use Markdown instead.
- Code blocks with triple backticks inside must be nested carefully.
- Relative links should be replaced with absolute URLs.

### PyPI shows the version but `pip install` can't find it

Mirror lag. PyPI's mirrors re-sync every 5-30 minutes. Wait, then retry.

## Reference

- https://pypi.org/help/ — PyPI help docs
- https://twine.readthedocs.io/ — twine reference
- https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/ — GitHub Actions autodeploy (advanced; not used here)
- https://github.com/lordxmen2k/asi-evolve — this repo
