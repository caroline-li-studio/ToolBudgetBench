#!/usr/bin/env python3
"""Build the deterministic 200-tool realistic MCP fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from toolbudgetbench.realistic_expansion import build_expanded_fixture


def main() -> int:
    parser = argparse.ArgumentParser(description="Build expanded realistic MCP fixture")
    parser.add_argument("--input", default="data/realistic_mcp_fixture.json")
    parser.add_argument("--output", default="data/realistic_mcp_fixture_200.json")
    parser.add_argument("--target-tools", type=int, default=200)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    base_data = json.loads(input_path.read_text(encoding="utf-8"))
    expanded = build_expanded_fixture(base_data, target_tools=args.target_tools)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(expanded, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(expanded['tools'])} tools and {len(expanded.get('tasks', []))} tasks "
        f"to {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
