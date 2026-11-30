#!/usr/bin/env python3
"""harness/start/runtime_exec.py with dram_config_g3.generate (the pinned pool image admission)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_exec  # noqa: E402
import dram_config_g3  # noqa: E402

runtime_exec.generate = dram_config_g3.generate

if __name__ == '__main__':
    runtime_exec.main()
