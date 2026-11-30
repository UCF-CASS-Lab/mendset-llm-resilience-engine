"""CPU-only launch cgroup admission regressions."""
import ast
import os
from pathlib import Path
import re
import socket
import types
from unittest.mock import patch
import pytest

SOURCE = Path(os.environ["E39_RT"]) / "sglang/srt/managers/dsv4_parity_service.py"


def functions(cgroup, cpuset):
    tree = ast.parse(SOURCE.read_text())
    selected = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                              and n.name in {"launch_cpus", "admission"}], type_ignores=[])
    def read(path):
        if str(path) == "/proc/self/cgroup":
            return cgroup
        assert str(path) == "/sys/fs/cgroup/job/step/cpuset.cpus.effective"
        if isinstance(cpuset, Exception):
            raise cpuset
        return cpuset
    env = dict(Path=Path, re=re, os=types.SimpleNamespace(environ={"GHOSTSERVE_LAUNCH_ID": "test"},
               sched_getaffinity=lambda _: {0, 1}), socket=socket)
    exec(compile(selected, str(SOURCE), "exec"), env)
    return env, patch.object(Path, "read_text", read)


def test_unified_record_is_selected_and_service_can_widen_affinity():
    env, ctx = functions("7:memory:/legacy\n0::/job/step\n", "0-1,72-73,144-145,216-217\n")
    with ctx:
        assert env["launch_cpus"]() == {0, 1, 72, 73, 144, 145, 216, 217}


@pytest.mark.parametrize("cpuset", ["", "1-0", "0,,2", "-1", "1-2-3", "0,xyz", OSError("denied")])
def test_bad_cpuset_refuses_without_affinity_fallback(cpuset):
    env, ctx = functions("0::/job/step\n", cpuset)
    with ctx, pytest.raises(ValueError, match="cannot establish"):
        env["launch_cpus"]()


@pytest.mark.parametrize("record", ["7:cpuset:/job/step\n", "0::/job/step\n0::/other\n", "0::relative\n", "0::/../outside\n"])
def test_bad_cgroup_refuses(record):
    env, ctx = functions(record, "0-7")
    with ctx, pytest.raises(ValueError, match="cannot establish"):
        env["launch_cpus"]()


@pytest.mark.parametrize("cores,allowed", [([0,72,144,216], True), ([0,72,144,218], False)])
def test_admission_checks_cgroup_before_allocations(cores, allowed):
    env, ctx = functions("0::/job/step\n", "0-1,72-73,144-145,216-217")
    class PassedCPUCheck(Exception):
        pass
    def lifetime(_):
        raise PassedCPUCheck()
    env["host"] = types.SimpleNamespace(read_json=lifetime)
    cfg = dict(launch_id="test", members=[dict(host=socket.gethostname())],
               cpu_set=cores, group_lifetime_path="unused")
    with ctx:
        if allowed:
            with pytest.raises(PassedCPUCheck):
                env["admission"](cfg, None)
        else:
            with pytest.raises(ValueError, match="outside this launch"):
                env["admission"](cfg, None)
