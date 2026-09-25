@echo off
REM asi-evolve install helper for cmd.exe / Windows users
REM
REM Usage: install.bat
REM
REM What it does:
REM   1. Locates the active Python (whichever 'python' resolves to on PATH).
REM   2. Cleans the previous dist/build artifacts.
REM   3. Builds the wheel via 'python -m build --no-isolation'.
REM   4. Installs the wheel into the SAME Python that ran this script
REM      (via 'python -m pip install --force-reinstall').
REM   5. Verifies with 'python -m asi_evolve --version'.
REM
REM Why this exists: Windows users often have multiple Python installs
REM (system 3.14, venv 3.11, MSYS Python). When you type 'pip install'
REM from a normal cmd.exe, it lands in the FIRST Python on PATH, which
REM may not be the one you want. This script always uses 'python -m pip'
REM so the install lands in the same Python that 'python' resolves to.

REM Locate the repo root (where this script lives)
pushd "%~dp0"

REM Find the Python the user is invoking
where python >nul 2>&1
if errorlevel 1 (
    echo asi-evolve install: 'python' not found on PATH
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version 2^>^&1') do set PY_VERSION=%%i
echo asi-evolve install: using python (%PY_VERSION%)

REM Sanity-check build module
python -c "import build" 2>nul
if errorlevel 1 (
    echo asi-evolve install: 'build' not installed for this Python; installing...
    python -m pip install --quiet build
)

REM Clean and rebuild
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
if exist src\asi_evolve.egg-info rmdir /s /q src\asi_evolve.egg-info

python -m build --no-isolation
if errorlevel 1 exit /b 1

REM Install the freshly built wheel
REM --no-user is critical: without it, pip on a sandboxed Windows install
REM (e.g. when system site-packages is read-only) installs scripts into
REM the user site-packages (C:\Users\<you>\AppData\Roaming\Python\Python314\)
REM instead of the Python the user actually invoked. That script dir is
REM NOT on PATH, so the entry point appears "missing" — exactly the symptom
REM the user has been hitting.
for %%f in (dist\*.whl) do (
    echo asi-evolve install: installing %%f
    python -m pip install --force-reinstall --no-user "%%f" >nul 2>&1
    if errorlevel 1 (
        echo asi-evolve install: pip failed ^^(probably network^); retrying with --no-deps
        python -m pip install --force-reinstall --no-deps --no-user "%%f"
    )
    goto :verify
)

:verify
echo.
echo asi-evolve install: verification
python -m asi_evolve --version

popd
