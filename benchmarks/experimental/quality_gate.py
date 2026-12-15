"""Validate generated text against a pinned run before aggregating throughput."""
import statistics


def index_runs(report):
    runs = {}
    for run in report["runs"]:
        key = run["mode"], run["trial"], run["prompt"]
        if key in runs:
            raise ValueError(f"Duplicate measurement {key}")
        runs[key] = run
    return runs


def validate(reference, candidate, mode="mtp"):
    """Require identical workloads and decoded text, including every repetition."""
    if any(reference[k] != candidate[k] for k in ("model", "prompts")):
        raise ValueError("Model or prompts changed")
    expected = index_runs(reference)
    measured = index_runs(candidate)
    expected_keys = {k for k in expected if k[0] == mode}
    if not expected_keys or {k for k in measured if k[0] == mode} != expected_keys:
        raise ValueError("Missing or unexpected trials")
    for key in sorted(expected_keys):
        a, b = expected[key], measured[key]
        if a["tokens"] != b["tokens"] or a["sha256"] != b["sha256"]:
            raise ValueError(f"Output changed at {key}")
    return [measured[key] for key in sorted(expected_keys)]


def rates(rows):
    # After the first token, all remaining decode time counts, including stalls.
    tokens = sum(r["tokens"] - 1 for r in rows)
    seconds = sum(r["decode_s"] for r in rows)
    return dict(decode_tps=round(tokens / seconds, 2),
                wall_tps=round(sum(r["tokens"] for r in rows) / sum(r["wall_s"] for r in rows), 2),
                median_tps=statistics.median(r["stream_tps"] for r in rows),
                minimum_tps=min(r["stream_tps"] for r in rows),
                runs_at_75=sum(r["stream_tps"] >= 75 for r in rows),
                trials=len(rows))
