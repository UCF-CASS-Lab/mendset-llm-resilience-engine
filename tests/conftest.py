"""Shared test setup. The repository root is importable (the ghostserve package), E39_RT names the python directory of
the installed sglang tree when it is not set, and Triton kernels run under the CPU interpreter."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if not os.environ.get("E39_RT"):
    _spec = importlib.util.find_spec("sglang")
    if _spec is not None and _spec.origin:
        os.environ["E39_RT"] = os.path.dirname(os.path.dirname(_spec.origin))

os.environ.setdefault("TRITON_INTERPRET", "1")
