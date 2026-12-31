"""LLM-Training-Studio.exe: unpacks the app next to itself, sets it up the first time, then starts it.

The .exe carries the app's own files (payload.zip) and the `uv` tool (uv.exe), so nothing has to be installed first, not even Python:
uv provides Python and creates the app's .venv, then the app's own install.bat picks the right PyTorch build for your GPU and downloads
the llama.cpp tools. It is built by build_standalone.py (run build_windows.bat). Put the .exe in the folder (or on the drive) where you want the
app, its models and downloads to live: it creates an "LLM Training Studio" folder beside itself.

  "LLM-Training-Studio.exe"                set up whatever is missing, then start the app
  "LLM-Training-Studio.exe" --check        unpack and report what would be done; installs nothing, starts nothing
  "LLM-Training-Studio.exe" --install-only set everything up, but do not start the app
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
BUNDLE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
EXE_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
PYTHON_VERSION = "3.12"
MUST_IMPORT = ("flask", "torch", "transformers", "peft", "trl")


def say(msg: str = "") -> None:
    print(msg, flush=True)


def app_dir() -> Path:
    for d in (EXE_DIR, EXE_DIR.parent):  # the exe sits inside (or in dist\ of) an existing copy of the app: a development checkout
        if (d / "train" / "server.py").exists():
            return d
    return EXE_DIR / "LLM Training Studio"


def unpack(app: Path) -> str:
    """Write the app's files into `app` when they are not already this version. Models, data and .venv are never touched."""
    if (app / ".git").exists():  # a development checkout: run it as it is, never overwrite its files
        return "dev"
    z = BUNDLE / "payload.zip"
    if not z.exists():
        return "dev"
    with zipfile.ZipFile(z) as zf:
        version = json.loads(zf.read("release.json"))["version"]
        marker = app / ".release"
        if marker.exists() and marker.read_text(encoding="utf-8").strip() == version:
            say(f"  [OK] The app files are already version {version}.")
            return version
        say(f"  Unpacking the app (version {version}) into {app} ...")
        n = 0
        for info in zf.infolist():
            if info.is_dir() or info.filename == "release.json":
                continue
            dest = app / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))
            n += 1
        marker.write_text(version, encoding="utf-8")
        say(f"  [OK] {n} files unpacked.")
    return version


def uv_exe() -> str:
    bundled = BUNDLE / ("uv.exe" if os.name == "nt" else "uv")
    if bundled.exists():
        return str(bundled)
    found = shutil.which("uv")
    if not found:
        raise SystemExit("The uv tool is missing from this build.")
    return found


def venv_python(app: Path) -> Path:
    return app / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def env_ready(app: Path) -> bool:
    py = venv_python(app)
    if not py.exists():
        return False
    code = "import importlib.util as u,sys;sys.exit(0 if all(u.find_spec(m) for m in %r) else 1)" % (MUST_IMPORT,)
    return subprocess.run([str(py), "-c", code], capture_output=True).returncode == 0


def setup(app: Path) -> None:
    """Python + .venv from uv, then the app's own install.bat (PyTorch for this GPU, the packages, the llama.cpp tools)."""
    venv = app / ".venv"
    if not venv_python(app).exists():
        say(f"  [1/2] Python {PYTHON_VERSION} and the environment (.venv) ...")
        rc = subprocess.run([uv_exe(), "venv", "--python", PYTHON_VERSION, "--seed", str(venv)], cwd=app,
                            env=dict(os.environ, UV_LINK_MODE="copy")).returncode
        if rc != 0:
            raise SystemExit(f"\n[ERROR] Creating the Python environment failed (code {rc}). Check your internet connection and try again.")
    say("  [2/2] PyTorch, the Python packages and the llama.cpp tools (several GB, one time) ...")
    # install.bat looks for `python` on the PATH: put the new .venv first so it finds it even when Python is not installed.
    env = dict(os.environ, LLM_AUTO_INSTALL="1", PATH=str(venv / ("Scripts" if os.name == "nt" else "bin")) + os.pathsep + os.environ.get("PATH", ""))
    install = ["cmd", "/c", str(app / "install.bat")] if os.name == "nt" else ["bash", str(app / "install.sh")]
    rc = subprocess.run(install, cwd=app, env=env).returncode
    if rc != 0:
        raise SystemExit(f"\n[ERROR] The install step failed (code {rc}). See the messages above; running this program again picks up where it left off.")


def copy_vc_runtime(app: Path) -> None:
    """llama.cpp's tools need the Visual C++ runtime. The payload carries Microsoft's redistributable DLLs in tools\\vcrt:
    keep a copy next to the tools (they load DLLs from their own folder first), so nothing has to be installed. Covers tools
    installed by an older version too; only missing or different files are copied."""
    vcrt = app / "tools" / "vcrt"
    if not vcrt.is_dir():
        return
    for tools in (app / "tools" / "llama", app / "tools" / "llama-cuda"):
        if not tools.is_dir():
            continue
        for src in vcrt.glob("*.dll"):
            dst = tools / src.name
            try:
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dst)
            except OSError:
                pass  # in use by a running tool: that copy is already loaded


def main() -> int:
    args = set(sys.argv[1:])
    say("=" * 60)
    say("  LLM Training Studio")
    say("=" * 60)
    app = app_dir()
    app.mkdir(parents=True, exist_ok=True)
    version = unpack(app)
    if "--check" in args:
        say(f"\nCheck only: app folder {app} (version {version}); environment ready: {env_ready(app)}; uv: {uv_exe()}")
        return 0
    if not env_ready(app):
        setup(app)
    copy_vc_runtime(app)
    if "--install-only" in args:
        say("\nInstall finished. Start the app by running this program again.")
        return 0
    say("Starting LLM Training Studio ...")
    start = ["cmd", "/c", str(app / "start_app.bat")] if os.name == "nt" else ["bash", str(app / "start_app.sh")]
    return subprocess.run(start, cwd=app).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except SystemExit as e:
        if isinstance(e.code, str):
            say(e.code)
            if sys.stdin and sys.stdin.isatty():
                input("Press Enter to close ...")
            raise SystemExit(1)
        raise
