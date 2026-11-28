"""Build dist/LLM-Training-Studio.exe. It never makes a zip: the GitHub "Release" workflow zips the .exe with README.md and app_image.jpg.

  python build_standalone.py [version]        (or double-click build.bat)

The .exe is launcher.py packed with PyInstaller. Inside it: the app's own files (payload.zip: every file tracked by git, minus the
GitHub workflow folder) and the `uv` tool, which provides Python on first run. It holds no models, datasets or Python packages: those
are set up by the app's install.bat the first time it runs. Needs git and `uv` (https://docs.astral.sh/uv/) on the PATH.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"
NAME = "LLM-Training-Studio"
SKIP_PREFIXES = (".github/",)


def payload(version: str) -> Path:
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "payload.zip"
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    files = [f for f in files if f and not f.startswith(SKIP_PREFIXES) and (ROOT / f).is_file()]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f)
        z.writestr("release.json", json.dumps({"version": version, "built": int(time.time())}))
    print(f"payload: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
    return out


def main() -> int:
    version = sys.argv[1] if len(sys.argv) > 1 else "dev"
    uv = shutil.which("uv")
    if not uv:
        print("uv is needed to build (https://docs.astral.sh/uv/).")
        return 1
    pay = payload(version)
    DIST.mkdir(exist_ok=True)
    cmd = [
        uv, "tool", "run", "--python", "3.12", "pyinstaller", "--noconfirm", "--clean", "--onefile", "--console", "--name", NAME,
        "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller"), "--specpath", str(BUILD),
        "--icon", str(ROOT / "icon.ico"),
        "--add-data", f"{pay};.", "--add-binary", f"{uv};.", str(ROOT / "launcher.py"),
    ]
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        return 1
    exe = DIST / f"{NAME}.exe"
    print(f"\nBuilt {exe} ({exe.stat().st_size / 1e6:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
