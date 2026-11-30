#!/bin/bash
# Run the V4 Flash cells (and the two-node microbenchmarks): scripts/run_cells.sh --model flash [options].
# Usage: scripts/run_flash.sh [--mode smoke|full] [--from CELL] [--only CELL] [--shard I/N] [--dry-run]
# See scripts/run_cells.sh --help for the options, the outputs and the exit status.
exec "$(dirname "$0")/run_cells.sh" --model flash "$@"
