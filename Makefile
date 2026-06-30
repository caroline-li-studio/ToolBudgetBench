.PHONY: test demo final-run realistic-run realistic-run-200 build-realistic-200 adapter-smoke public-adapter-suite audit-fixtures experiment-suite arxiv-package lint-dataset validate-fixtures demo-disclosure llm-smoke llm-incremental clean

test:
	PYTHONPATH=src python3 -m unittest discover -s tests

demo:
	PYTHONPATH=src python3 -m toolbudgetbench run --tasks 120 --tool-counts 20 50 100 --seed 13 --output artifacts/demo_runs.jsonl --report artifacts/demo_summary.md

final-run:
	PYTHONPATH=src python3 -m toolbudgetbench run --tasks 120 --total-tools 200 --tool-counts 20 50 100 200 --seed 13 --output artifacts/final/runs.jsonl --report artifacts/final/summary.md --artifacts-dir artifacts/final

realistic-run:
	PYTHONPATH=src python3 -m toolbudgetbench run --fixture data/realistic_mcp_fixture.json --tasks 32 --total-tools 48 --tool-counts 16 32 48 --strategies all_tools toolset_only semantic_top_k compressed_description_top_k progressive_disclosure progressive_disclosure_repair budgeted_toolset_risk_routing plan_guided_context_routing hybrid_plan_compress_routing contrastive_sibling_routing sequence_aware_routing adaptive_context_portfolio oracle_toolset oracle_top_k --output artifacts/realistic/runs.jsonl --report artifacts/realistic/summary.md --artifacts-dir artifacts/realistic

build-realistic-200:
	PYTHONPATH=src python3 scripts/build_realistic_expanded_fixture.py --input data/realistic_mcp_fixture.json --output data/realistic_mcp_fixture_200.json --target-tools 200

realistic-run-200: build-realistic-200
	PYTHONPATH=src python3 -m toolbudgetbench run --fixture data/realistic_mcp_fixture_200.json --tasks 32 --total-tools 200 --tool-counts 48 100 200 --strategies all_tools toolset_only semantic_top_k compressed_description_top_k progressive_disclosure progressive_disclosure_repair budgeted_toolset_risk_routing plan_guided_context_routing hybrid_plan_compress_routing contrastive_sibling_routing sequence_aware_routing adaptive_context_portfolio oracle_toolset oracle_top_k random_top_k --output artifacts/realistic_200/runs.jsonl --report artifacts/realistic_200/summary.md --artifacts-dir artifacts/realistic_200

adapter-smoke:
	@mkdir -p artifacts/adapter_smoke
	@printf '%s\n' '{"functions":[{"name":"crm.search_contacts","category":"crm","description":"Search CRM contacts by company, email, or person name.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"Company, email, or person name to search for."}},"required":["query"]}}],"tasks":[{"id":"bfcl_smoke_1","prompt":"Use crm.search_contacts with query Acme to find the Acme CRM contact.","expected_calls":[{"name":"crm.search_contacts","arguments":{"query":"Acme"}}]}]}' > artifacts/adapter_smoke/bfcl_like.json
	PYTHONPATH=src python3 -m toolbudgetbench import-adapter --adapter bfcl --input artifacts/adapter_smoke/bfcl_like.json --output artifacts/adapter_smoke/bfcl_fixture.json --target-tools 20 --source-url local://adapter-smoke/bfcl_like.json --source-version smoke-2026-06-29 --license-name synthetic-local-smoke --redistribution-allowed yes --snapshot-notes "synthetic smoke input, not official BFCL data"
	PYTHONPATH=src python3 -m toolbudgetbench validate-fixtures artifacts/adapter_smoke/bfcl_fixture.json
	PYTHONPATH=src python3 -m toolbudgetbench run --fixture artifacts/adapter_smoke/bfcl_fixture.json --tasks 1 --total-tools 20 --tool-counts 20 --strategies all_tools semantic_top_k progressive_disclosure --output artifacts/adapter_smoke/runs.jsonl --report artifacts/adapter_smoke/summary.md --artifacts-dir artifacts/adapter_smoke
	@printf '%s\n' '{"apis":[{"name":"hotel.search_hotels","domain":"hotel","description":"Search available hotels by city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"examples":[{"id":"api_bank_smoke_1","question":"Search hotels in Boston.","expected_calls":[{"name":"hotel.search_hotels","arguments":{"city":"Boston"}}]}]}' > artifacts/adapter_smoke/api_bank_like.json
	PYTHONPATH=src python3 -m toolbudgetbench import-adapter --adapter api_bank --input artifacts/adapter_smoke/api_bank_like.json --output artifacts/adapter_smoke/api_bank_fixture.json --target-tools 20 --source-url local://adapter-smoke/api_bank_like.json --source-version smoke-2026-06-30 --license-name synthetic-local-smoke --redistribution-allowed yes --snapshot-notes "synthetic smoke input, not official API-Bank data"
	PYTHONPATH=src python3 -m toolbudgetbench validate-fixtures artifacts/adapter_smoke/api_bank_fixture.json
	PYTHONPATH=src python3 -m toolbudgetbench run --fixture artifacts/adapter_smoke/api_bank_fixture.json --tasks 1 --total-tools 20 --tool-counts 20 --strategies all_tools semantic_top_k progressive_disclosure --output artifacts/adapter_smoke/api_bank_runs.jsonl --report artifacts/adapter_smoke/api_bank_summary.md --artifacts-dir artifacts/adapter_smoke/api_bank
	@printf '%s\n' '{"servers":[{"name":"github_mcp","tools":[{"name":"search_issues","category":"github","toolset":"github_issues","description":"Search GitHub issues by repository and query.","input_schema":{"type":"object","properties":{"repo":{"type":"string"},"query":{"type":"string"}},"required":["repo","query"]}}]}],"tasks":[{"task_id":"mcp_atlas_smoke_1","query":"Search app/api issues mentioning checkout.","gold_tools":["search_issues"],"expected_arguments":{"search_issues":{"repo":"app/api","query":"checkout"}},"required_toolsets":["github_issues"]}]}' > artifacts/adapter_smoke/mcp_atlas_like.json
	PYTHONPATH=src python3 -m toolbudgetbench import-adapter --adapter mcp_atlas --input artifacts/adapter_smoke/mcp_atlas_like.json --output artifacts/adapter_smoke/mcp_atlas_fixture.json --target-tools 20 --source-url local://adapter-smoke/mcp_atlas_like.json --source-version smoke-2026-06-29 --license-name synthetic-local-smoke --redistribution-allowed yes --snapshot-notes "synthetic smoke input, not official MCP-Atlas data"
	PYTHONPATH=src python3 -m toolbudgetbench validate-fixtures artifacts/adapter_smoke/mcp_atlas_fixture.json
	PYTHONPATH=src python3 -m toolbudgetbench audit-fixture --fixture artifacts/adapter_smoke/mcp_atlas_fixture.json --output artifacts/adapter_smoke/mcp_atlas_fixture_audit.md
	PYTHONPATH=src python3 -m toolbudgetbench run --fixture artifacts/adapter_smoke/mcp_atlas_fixture.json --tasks 1 --total-tools 20 --tool-counts 20 --strategies all_tools semantic_top_k progressive_disclosure --output artifacts/adapter_smoke/mcp_atlas_runs.jsonl --report artifacts/adapter_smoke/mcp_atlas_summary.md --artifacts-dir artifacts/adapter_smoke/mcp_atlas
	@printf '%s\n' '{"domains":[{"domain":"retail","actions":[{"name":"get_order","description":"Read a retail order by id.","schema":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}}]}],"tasks":[{"task_id":"tau_bench_smoke_1","query":"Look up order O-100.","gold_tools":["get_order"],"expected_arguments":{"get_order":{"order_id":"O-100"}},"execution_check":"external_state_goal"}]}' > artifacts/adapter_smoke/tau_bench_like.json
	PYTHONPATH=src python3 -m toolbudgetbench import-adapter --adapter tau_bench --input artifacts/adapter_smoke/tau_bench_like.json --output artifacts/adapter_smoke/tau_bench_fixture.json --target-tools 20 --source-url local://adapter-smoke/tau_bench_like.json --source-version smoke-2026-06-30 --license-name synthetic-local-smoke --redistribution-allowed yes --snapshot-notes "synthetic smoke input, not official tau-bench data"
	PYTHONPATH=src python3 -m toolbudgetbench validate-fixtures artifacts/adapter_smoke/tau_bench_fixture.json
	PYTHONPATH=src python3 -m toolbudgetbench run --fixture artifacts/adapter_smoke/tau_bench_fixture.json --tasks 1 --total-tools 20 --tool-counts 20 --strategies all_tools semantic_top_k progressive_disclosure --output artifacts/adapter_smoke/tau_bench_runs.jsonl --report artifacts/adapter_smoke/tau_bench_summary.md --artifacts-dir artifacts/adapter_smoke/tau_bench

public-adapter-suite:
	python3 scripts/run_public_adapter_suite.py --output-dir artifacts/public_adapter_suite

experiment-suite:
	python3 scripts/run_experiment_suite.py --output-dir artifacts/suite

arxiv-package:
	python3 scripts/build_arxiv_package.py

lint-dataset:
	PYTHONPATH=src python3 -m toolbudgetbench lint --tools 50 --seed 13

validate-fixtures: build-realistic-200
	PYTHONPATH=src python3 -m toolbudgetbench validate-fixtures data/human_verified_fixture.json data/execution_verified_fixture.json data/realistic_mcp_fixture.json data/realistic_mcp_fixture_200.json

audit-fixtures: build-realistic-200
	PYTHONPATH=src python3 -m toolbudgetbench audit-fixture --fixture data/realistic_mcp_fixture.json --output artifacts/fixture_audits/realistic_mcp_fixture.md
	PYTHONPATH=src python3 -m toolbudgetbench audit-fixture --fixture data/realistic_mcp_fixture_200.json --output artifacts/fixture_audits/realistic_mcp_fixture_200.md

demo-disclosure:
	PYTHONPATH=src python3 -m toolbudgetbench demo-disclosure --query "Find the ordinary non-admin CRM contact record for Acme."

llm-smoke:
	PYTHONPATH=src python3 -m toolbudgetbench run --agent openai_compatible --model $${TOOLBUDGETBENCH_MODEL:-gpt-4.1-mini} --tasks 30 --total-tools 200 --tool-counts 50 200 --strategies all_tools semantic_top_k progressive_disclosure dynamic_k --output artifacts/llm_smoke/runs.jsonl --report artifacts/llm_smoke/summary.md --artifacts-dir artifacts/llm_smoke

llm-incremental:
	python3 scripts/run_llm_incremental.py --model $${TOOLBUDGETBENCH_MODEL:-gpt-4.1-mini} --base-url $${OPENAI_BASE_URL:-https://api.openai.com/v1} --wire-api $${TOOLBUDGETBENCH_WIRE_API:-responses} --output-dir artifacts/llm_incremental

clean:
	rm -rf artifacts __pycache__ src/toolbudgetbench/__pycache__ tests/__pycache__ *.egg-info
