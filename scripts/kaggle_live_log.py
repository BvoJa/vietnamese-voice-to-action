"""Stream Version7 logs to a local file and open a VS Code tab.

Run: python scripts/kaggle_live_log.py
Ctrl+C stops reading logs; it does not cancel the Kaggle notebook.
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_KERNEL = "lhgbao/lifemate-gipformer-beam-search-val200"


def kaggle_environment(env_file: Path) -> dict[str, str]:
    values = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key.strip().startswith("KAGGLE_SOLITUDESHU_"):
            parts = shlex.split(value, comments=True)
            values[key.strip()] = parts[0] if parts else ""
    username = values.get("KAGGLE_SOLITUDESHU_USERNAME")
    key = values.get("KAGGLE_SOLITUDESHU_KEY")
    if not username or not key:
        raise ValueError("Missing KAGGLE_SOLITUDESHU_USERNAME or KAGGLE_SOLITUDESHU_KEY in .env")
    env = os.environ.copy()
    for name in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR"):
        env.pop(name, None)
    env.update(KAGGLE_USERNAME=username, KAGGLE_KEY=key, PYTHONUNBUFFERED="1")
    config = values.get("KAGGLE_SOLITUDESHU_CONFIG_DIR")
    if config:
        Path(config).mkdir(mode=0o700, parents=True, exist_ok=True)
        env["KAGGLE_CONFIG_DIR"] = config
    return env


def open_log(path: Path) -> None:
    code = shutil.which("code")
    if not code:
        print(f"VS Code CLI not found. Open manually: {path}", flush=True)
        return
    subprocess.Popen([code, "--reuse-window", str(path)], start_new_session=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default=DEFAULT_KERNEL, help="owner/notebook/version")
    parser.add_argument("--no-open", action="store_true", help="Write logs without opening a window")
    args = parser.parse_args()
    kaggle = shutil.which("kaggle")
    if not kaggle:
        parser.error("Kaggle CLI is not installed or is not on PATH")
    try:
        env = kaggle_environment(PROJECT / ".env")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = PROJECT / "kaggle/logs" / (args.kernel.replace("/", "_") + ".log")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch(mode=0o600)
    output.chmod(0o600)
    print(f"Live log: {output}\nCtrl+C stops the reader, not the notebook.", flush=True)
    with output.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([kaggle, "kernels", "logs", args.kernel, "-f"],
                                   env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            if not args.no_open:
                open_log(output)
            code = process.wait()
        except KeyboardInterrupt:
            print("\nLog reader stopped. Kaggle notebook is unaffected.", flush=True)
            code = 130
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if code not in (0, 130):
        print(f"Kaggle log reader exited with code {code}. Check {output}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
