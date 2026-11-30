#!/bin/bash
# Run the gpt-oss-120b cells: scripts/run_cells.sh --model gptoss [options].
# Usage: scripts/run_gptoss.sh [--mode smoke|full] [--from CELL] [--only CELL] [--shard I/N] [--dry-run]
# See scripts/run_cells.sh --help for the options, the outputs and the exit status.
exec "$(dirname "$0")/run_cells.sh" --model gptoss "$@"
