#!/usr/bin/env python3
"""runtime_exec_goss.py with dram_config_g3.generate and the pinned pool image admission of
GHOSTSERVE_E39_POOLCHECK_DEV=1. With the flag on it admits four images on the node's live NUMA, cgroup and memlock
facts and exports GHOSTSERVE_E39_POOLCHECK_DEV_ADMIT_BYTES, else the launch refuses. With the flag off
dram_config_g3.generate is the base generate unchanged."""
from pathlib import Path
import sys

for _d in (Path(__file__).resolve().parent,):
    sys.path.insert(0, str(_d))
import runtime_exec_goss  # noqa: E402  (registers the goss geometry, binds runtime_exec as rx)
import dram_config_g3  # noqa: E402

runtime_exec_goss.rx.generate = dram_config_g3.generate

if __name__ == '__main__':
    runtime_exec_goss.main()
