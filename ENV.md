# Environment Inspection (`ENV.md`)

Inspected: 2026-12-09 16:52 IST (`d:\guardex-task1`)

## OS & Hardware
- **OS**: Windows 11 (`Windows-11-10.0.26200-SP0`, `AMD64`)
- **CPU**: `13th Gen Intel(R) Core(TM) i5-1335U` (~2496 MHz base, 12 logical processors via `os.cpu_count()`; 10 physical cores: 2P + 8E)
- **GPU assumption**: CPU-only execution per spec (`02`)

## Python & Tooling
- **System Python**: `3.12.1` (`C:\Program Files\Python312\python.exe`)
- **`uv`**: installed at `C:\Users\pritp\.local\bin\uv.exe` (`cpython-3.11.18` downloadable via `uv` for isolated `.venv`)
- **Pre-installed global Python 3.12 packages (relevant subset)**: `numpy 2.5.3`, `onnxruntime 1.30.0`, `pytest 9.1.1`, `PyYAML 6.0.3`, `tqdm 4.70.1`, `pillow 12.3.0`, `ruff 0.17.0`, `mypy 2.4.0`
- **Missing globally (to install in `.venv` in Phase 0/3)**: `opencv-python`, `scipy`, `matplotlib`, `ultralytics` (with CPU-only `torch` in Phase 3)

## Media & CLI Tools
- **`ffmpeg`**: installed at `C:\Users\pritp\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.1-essentials_build\bin\ffmpeg.exe`
  - Version: `9.0.1-essentials_build-www.gyan.dev` (includes `libx264`)
- **Shell**: Windows PowerShell 5.1 (`make` and POSIX shell utilities not assumed)

## Network & PyPI Access
- **Host network**: reachable (`https://pypi.org/simple/` returned HTTP `200`)
- **Agent terminal sandbox**: network disabled inside sandbox (`socket.gaierror`), so `pip`/`uv` installs, weight downloads, and `git push` require unsandboxed execution; local Python/pytest/sim runs work inside sandbox.

## Git & GitHub
- **Git**: `2.55.0.windows.4` (`C:\Program Files\Git\cmd\git.exe`)
- **Git config**: `user.name=Prit Patel`, `user.email=pritptl2412@gmail.com`, `init.defaultbranch=master` (must run `git init -b main`), `credential.helper=manager`
- **GitHub CLI (`gh`)**: installed (`C:\Program Files\GitHub CLI\gh.exe`), **not authenticated** (`gh auth status` reports not logged into any GitHub hosts)
- **Remote `origin`**: not yet configured (awaiting GitHub repo URL from human; commits stay local with `PUSH_BLOCKED` in `STATUS.md`)
