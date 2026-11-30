"""Print metrics directly from a small GPT-OSS trial or the checked-in log excerpt."""
import argparse
import json
from pathlib import Path
import re
import statistics


def summary(folder):
    def log(name):
        path = folder / name
        if not path.is_file():
            path = folder / (name + ".txt")
        return path.read_text(errors="replace")
    active = log("active.log")
    coord = log("coordinator.log")
    phases = {phase: int(stamp)/1e9 for phase, stamp in re.findall(
        r"phase=(\w+) role=active tp_rank=0 gen=1 t_ns=(\d+)", active)}
    before = active.split("phase=reform_entry", 1)[0]
    rates = [float(x) for x in re.findall(r"Decode batch, .*?gen throughput \(token/s\): ([\d.]+)", before)]
    result = {"protected_server_decode_intervals_tok_s": rates}
    detect = re.search(r"DEATH VERDICT gen=1 .*?detect_ms=(\d+)", coord)
    verdict = re.search(r"phase=reform_entry role=active tp_rank=0 .*?t_verdict_ms=([\d.]+)", active)
    if detect:
        result["coordinator_heartbeat_stall_s"] = int(detect[1])/1000
    if verdict:
        verdict_s = float(verdict[1])/1000
        for phase in ("grow_done", "gate_done", "resume_loop"):
            if phase in phases:
                result["verdict_to_" + phase + "_s"] = round(phases[phase]-verdict_s, 4)
    for mode in ("baseline", "protected"):
        path = folder / (mode + ".json")
        if path.exists():
            rows = json.loads(path.read_text())["requests"]
            result[mode] = dict(output_tok_s=sum(r["tokens"] for r in rows)/sum(r["elapsed_s"] for r in rows),
                                median_ttft_ms=1000*statistics.median(r["ttft_s"] for r in rows),
                                measured_requests=len(rows))
    if "baseline" in result and "protected" in result:
        a,b = result["baseline"],result["protected"]
        result["throughput_drop_pct"] = 100*(1-b["output_tok_s"]/a["output_tok_s"])
        result["median_ttft_rise_pct"] = 100*(b["median_ttft_ms"]/a["median_ttft_ms"]-1)
    stream_path = folder / "stream.json"
    if stream_path.exists() and verdict and detect:
        trace = json.loads(stream_path.read_text())
        rows = trace["stream"]["arrivals"]
        boundary = trace["injection"]["tokens"]
        last = next(r for r in rows if r["tokens"] == boundary)
        # Queued output can reach the client after injection. Locate the
        # actual inter-arrival gap spanning the coordinator verdict.
        for prev, curr in zip(rows, rows[1:]):
            if prev["wall_s"] <= verdict_s < curr["wall_s"] and prev["tokens"] >= last["tokens"]:
                gap = curr["elapsed_s"] - prev["elapsed_s"]
                result["client_delivery_gap_s"] = gap
                result["stall_minus_detection_s"] = gap - result["coordinator_heartbeat_stall_s"]
                break
        result["stream_output_tokens"] = trace["stream"]["tokens"]
    result["native_acceptance_passed"] = (folder / "result.json").is_file()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summary(parser.parse_args().folder), indent=2))
