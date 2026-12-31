"""Build dist/LLM-Training-Studio.exe. It never makes a zip: the GitHub "Release" workflow zips the .exe with README.md and app_image.jpg.

  python build_standalone.py [version]        (or double-click setup.bat)

The .exe is launcher.py packed with PyInstaller. Inside it: the app's own files (payload.zip: every file tracked by git, minus the
GitHub workflow folder) and the `uv` tool, which provides Python on first run. It holds no models, datasets or Python packages: those
are set up by the app's install.bat the first time it runs. Needs git and `uv` (https://docs.astral.sh/uv/) on the PATH.
"""
from __future__ import annotations

import json
import os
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


def vc_runtime_dlls() -> list[Path]:
    """Microsoft's redistributable Visual C++ runtime DLLs (app-local deployment), from the newest Visual Studio or Build Tools
    with the C++ workload (GitHub's Windows runners have it). llama.cpp's tools need them; the app copies them next to the tools."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return []
    vs = subprocess.run([str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                        capture_output=True, text=True).stdout.strip()
    ver_file = Path(vs) / "VC" / "Auxiliary" / "Build" / "Microsoft.VCRedistVersion.default.txt"
    if not vs or not ver_file.exists():
        return []
    redist = Path(vs) / "VC" / "Redist" / "MSVC" / ver_file.read_text().strip() / "x64"
    return sorted(redist.glob("Microsoft.VC*.CRT/*.dll")) + sorted(redist.glob("Microsoft.VC*.OpenMP/vcomp140.dll"))


def project_files() -> list[str]:
    """The files that make up the program: Git's list in a clone, the same folders in a downloaded ZIP."""
    try:
        git = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
        if git.returncode == 0 and (ROOT / ".git").exists():
            return git.stdout.split("\0")
    except FileNotFoundError:   # no Git installed
        pass
    found = []
    for pattern in ("*.md", "*.py", "*.bat", "*.sh", "*.txt", "*.json", "*.png", "*.jpg", "*.ico", "LICENSE",
                    "chat_test/*", "desktop-view/*", "docs/*", "tools/*", "train/*", "models/TestAI/config.json",
                    "models/TestAI/knowledge/**/*"):
        found += [p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file() and p.suffix != ".pyc"]
    return sorted(set(found))


def payload(version: str) -> Path:
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "payload.zip"
    files = project_files()
    files = [f for f in files if f and not f.startswith(SKIP_PREFIXES) and (ROOT / f).is_file()]
    vcrt = vc_runtime_dlls() if os.name == "nt" else []
    if os.name == "nt" and len(vcrt) < 5:
        raise SystemExit("The Visual C++ runtime DLLs were not found. Install Visual Studio 2022 or its Build Tools with the "
                         "\"Desktop development with C++\" workload, then build again.")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(ROOT / f, f)
        for dll in vcrt:
            z.write(dll, f"tools/vcrt/{dll.name}")
        z.writestr("release.json", json.dumps({"version": version, "built": int(time.time())}))
    print(f"payload: {len(files)} files + {len(vcrt)} Visual C++ runtime DLLs, {out.stat().st_size / 1e6:.1f} MB")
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
        "--add-data", f"{pay}{os.pathsep}.", "--add-binary", f"{uv}{os.pathsep}.", str(ROOT / "launcher.py"),
    ]
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        return 1
    exe = DIST / (f"{NAME}.exe" if os.name == "nt" else NAME)
    print(f"\nBuilt {exe} ({exe.stat().st_size / 1e6:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
