.DEFAULT_GOAL := help
.PHONY: help check

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-6s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check: ## Run the numeric check of every reading and compare the output
	uv run --no-project scripts/run_checks.py
