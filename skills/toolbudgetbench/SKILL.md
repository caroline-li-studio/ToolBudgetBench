---
name: toolbudgetbench
description: Evaluate large MCP-style tool registries with ToolBudgetBench. Use when Codex needs to benchmark tool-context/schema-budget strategies, validate a ToolBudgetBench fixture, import a BFCL/API-Bank/tau-bench/MCP-style local snapshot, run progressive disclosure demos, compare all-tools/top-k/progressive/adaptive exposure policies, or recommend which tool exposure strategy to use for many tools.
---

# ToolBudgetBench

Use this skill as a thin companion to the ToolBudgetBench repository. Prefer the
repo CLI as the source of truth; do not reimplement metrics in the conversation.

## Locate The Repo

If the current directory is not the repo root, find it by walking upward until
`pyproject.toml` and `src/toolbudgetbench` exist. If needed, ask for the repo
path.

For convenience, this skill includes `scripts/tbb.py`, which runs the local CLI
from the nearest ToolBudgetBench repo:

```bash
python3 skills/toolbudgetbench/scripts/tbb.py --help
```

## Common Workflows

Validate bundled fixtures:

```bash
make validate-fixtures
```

Run the lightweight disclosure demo:

```bash
make demo-disclosure
```

Run the standard deterministic benchmark:

```bash
make final-run
```

Run realistic MCP-style slices:

```bash
make realistic-run
make realistic-run-200
```

Build reports from an existing JSONL run:

```bash
PYTHONPATH=src python3 -m toolbudgetbench report \
  --input artifacts/final/runs.jsonl \
  --output artifacts/final/by_gold_source.md \
  --group-by gold_source
```

Import a local public-benchmark-shaped snapshot without vendoring raw external
data:

```bash
PYTHONPATH=src python3 -m toolbudgetbench import-adapter \
  --adapter bfcl \
  --input /path/to/local_snapshot.json \
  --output artifacts/public_adapter/bfcl_fixture.json \
  --target-tools 200 \
  --source-url local-or-reviewed-source-url \
  --source-version snapshot-version \
  --license-name reviewed-license \
  --redistribution-allowed no \
  --snapshot-notes "local reviewed snapshot"
```

## How To Interpret Results

Report success together with schema tokens and risk metrics. Never rank
strategies by success alone.

Use this default recommendation:

- For many tools, do not default to `all_tools`.
- Prefer `adaptive_context_portfolio` as the broad non-oracle deterministic
  default.
- Use `contrastive_sibling_routing` when the query or registry has
  admin/bulk/external/public sibling ambiguity.
- Use `sequence_aware_routing` for explicit ordered multi-step tasks.
- Use `compressed_description_top_k` when token cost matters more than maximum
  recall.
- Use `oracle_toolset` and `oracle_top_k` only as upper bounds, not deployable
  strategies.

State evidence level clearly:

- Deterministic-proxy results are reproducible harness evidence.
- Small OpenAI-compatible runs are validation pilots unless task counts are
  large enough for stable ranking.
- Public-derived adapter runs are not official public benchmark scores unless
  the exact reviewed snapshot and license allow that claim.

## Minimal Public Positioning

When summarizing the project, say:

> ToolBudgetBench is a benchmark, CLI, demo, paper, and installable skill for
> evaluating tool-context allocation in large MCP-style registries.

Avoid claiming that the project is a production MCP router or that one strategy
is universally optimal for all real LLM agents.
