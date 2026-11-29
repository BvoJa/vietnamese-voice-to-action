"""Kaggle Account Switcher and Rotation Manager.

Usage:
    python kaggle_switch.py status
    python kaggle_switch.py switch <account_name>
    python kaggle_switch.py auto
    python kaggle_switch.py run <account_name> <command...>
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

KAGGLE_DIR = Path(os.environ["USERPROFILE"]) / ".kaggle"
ACCOUNTS_FILE = KAGGLE_DIR / "accounts.json"


def load_accounts() -> dict[str, dict[str, str]]:
    if not ACCOUNTS_FILE.is_file():
        print(f"Error: {ACCOUNTS_FILE} does not exist.")
        sys.exit(1)
    return json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))


def get_account_quota(account_name: str, account_info: dict[str, str]) -> dict[str, float]:
    env = os.environ.copy()
    key = account_info.get("key", "")
    env["KAGGLE_API_TOKEN"] = key
    env["KAGGLE_USERNAME"] = account_info.get("username", "")
    env["KAGGLE_KEY"] = key

    res = subprocess.run(["kaggle", "quota"], capture_output=True, text=True, env=env)
    out = res.stdout

    gpu_rem = 0.0
    tpu_rem = 0.0

    gpu_match = re.search(r"GPU\s+[\d\.]+h\s+([\d\.]+)h", out)
    if gpu_match:
        gpu_rem = float(gpu_match.group(1))

    tpu_match = re.search(r"TPU\s+[\d\.]+h\s+([\d\.]+)h", out)
    if tpu_match:
        tpu_rem = float(tpu_match.group(1))

    return {"gpu_remaining": gpu_rem, "tpu_remaining": tpu_rem, "raw": out}


def set_active_account(account_name: str, account_info: dict[str, str]) -> None:
    # 1. Update kaggle.json
    kaggle_json = KAGGLE_DIR / "kaggle.json"
    kaggle_json.write_text(json.dumps(account_info, indent=2), encoding="utf-8")

    # 2. Update access_token file
    access_token = KAGGLE_DIR / "access_token"
    access_token.write_text(account_info["key"], encoding="utf-8")

    # 3. Set persistent user environment variable in Windows
    subprocess.run(["setx", "KAGGLE_API_TOKEN", account_info["key"]], capture_output=True)
    subprocess.run(["setx", "KAGGLE_USERNAME", account_info.get("username", "")], capture_output=True)
    subprocess.run(["setx", "KAGGLE_KEY", account_info["key"]], capture_output=True)

    print(f" Switched active Kaggle account to: {account_name} ({account_info.get('username')})")


def show_status() -> None:
    accounts = load_accounts()
    print("================ KAGGLE ACCOUNTS STATUS ================")
    for name, info in accounts.items():
        if info.get("key", "").startswith("z"):
            print(f"[{name}] {info.get('username')} -> Skipped (placeholder credentials)")
            continue
        try:
            q = get_account_quota(name, info)
            print(f"[{name}] {info.get('username')}:")
            print(f"   GPU Remaining: {q['gpu_remaining']:.2f}h")
            print(f"   TPU Remaining: {q['tpu_remaining']:.2f}h")
        except Exception as e:
            print(f"[{name}] Error querying quota: {e}")
    print("========================================================")


def auto_select() -> str | None:
    accounts = load_accounts()
    best_acc = None
    max_gpu = -1.0

    for name, info in accounts.items():
        if info.get("key", "").startswith("z"):
            continue
        q = get_account_quota(name, info)
        if q["gpu_remaining"] > max_gpu:
            max_gpu = q["gpu_remaining"]
            best_acc = (name, info)

    if best_acc and max_gpu > 0:
        name, info = best_acc
        set_active_account(name, info)
        print(f" Auto-selected {name} with {max_gpu:.2f}h GPU remaining.")
        return name
    else:
        print("❌ No accounts found with available GPU quota!")
        return None


def run_command(account_name: str, cmd_args: list[str]) -> None:
    accounts = load_accounts()
    if account_name not in accounts:
        print(f"Error: Unknown account '{account_name}'")
        sys.exit(1)
    info = accounts[account_name]
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = info["key"]
    env["KAGGLE_USERNAME"] = info["username"]
    env["KAGGLE_KEY"] = info["key"]

    proc = subprocess.run(cmd_args, env=env)
    sys.exit(proc.returncode)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return

    cmd = sys.argv[1].lower()
    if cmd == "status":
        show_status()
    elif cmd == "switch":
        if len(sys.argv) < 3:
            print("Usage: python kaggle_switch.py switch <account_name>")
            return
        name = sys.argv[2]
        accounts = load_accounts()
        if name not in accounts:
            print(f"Error: '{name}' not in accounts.json. Available: {list(accounts.keys())}")
            return
        set_active_account(name, accounts[name])
    elif cmd == "auto":
        auto_select()
    elif cmd == "run":
        if len(sys.argv) < 4:
            print("Usage: python kaggle_switch.py run <account_name> <command...>")
            return
        run_command(sys.argv[2], sys.argv[3:])
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
