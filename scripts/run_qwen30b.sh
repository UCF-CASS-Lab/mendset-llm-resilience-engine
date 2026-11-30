#!/bin/bash
# Run the Qwen3-30B-A3B cells: scripts/run_cells.sh --model qwen30b [options].
# Usage: scripts/run_qwen30b.sh [--mode smoke|full] [--from CELL] [--only CELL] [--shard I/N] [--dry-run]
# See scripts/run_cells.sh --help for the options, the outputs and the exit status.
exec "$(dirname "$0")/run_cells.sh" --model qwen30b "$@"
