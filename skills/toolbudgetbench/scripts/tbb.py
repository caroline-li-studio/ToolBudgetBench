#!/usr/bin/env python3
"""Run the local ToolBudgetBench CLI from a checked-out repo."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def find_repo(start: Path) -> Path | None:
    for candidate in [start, *start.parents]:
        if (candidate / "pyproject.toml").exists() and (
            candidate / "src" / "toolbudgetbench"
        ).is_dir():
            return candidate
    skill_path = Path(__file__).resolve()
    for candidate in skill_path.parents:
        if (candidate / "pyproject.toml").exists() and (
            candidate / "src" / "toolbudgetbench"
        ).is_dir():
            return candidate
    return None


def main(argv: list[str]) -> int:
    repo = find_repo(Path.cwd())
    if repo is None:
        print(
            "Could not find a ToolBudgetBench repo. Run from the repo root or a subdirectory.",
            file=sys.stderr,
        )
        return 2

    env = os.environ.copy()
    src = str(repo / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else f"{src}:{env['PYTHONPATH']}"
    cmd = [sys.executable, "-m", "toolbudgetbench", *argv]
    return subprocess.call(cmd, cwd=repo, env=env)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
