import importlib
import sys

import pytest


@pytest.mark.parametrize("index,role,base", [(0,"active","0"), (1,"spare","4")])
def test_portable_launch_uses_the_native_recovery_settings(monkeypatch, tmp_path, index, role, base):
    monkeypatch.setenv("JOIN_LOG", str(tmp_path))
    monkeypatch.setenv("MODEL", "/model")
    monkeypatch.setenv("MENDSET_NODE_INDEX", str(index))
    monkeypatch.setenv("MENDSET_HTTP_PORT", "30000")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    name = "harness.drill.rank_memory.reintegrate"
    monkeypatch.delitem(sys.modules, name, raising=False)
    trial = importlib.import_module(name)
    monkeypatch.setattr(trial, "launch", lambda name, cmd, env: (name, cmd, env))
    host = "127.0.0.1" if index else "0.0.0.0"
    child, cmd, env = trial.serve(bind_host=host)
    assert (child, env["GHOSTSERVE_CP_ROLE"], env["GHOSTSERVE_CP_RANK_BASE"]) == (role, role, base)
    for flag, value in (("--model-path", "/model"), ("--tp-size","4"), ("--ep-size","4"),
                        ("--port","30000"), ("--host",host)):
        assert cmd[cmd.index(flag) + 1] == value
    assert env["GHOSTSERVE_DSV4_PARITY_GPU_FOLD"] == "1"
