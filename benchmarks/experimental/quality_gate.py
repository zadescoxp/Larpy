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
    """Require identical workloads and the text standard MLX saved for each trial."""
    if any(reference[k] != candidate[k] for k in ("model", "prompts")):
        raise ValueError("Model or prompts changed")
    expected = index_runs(reference)
    measured = index_runs(candidate)
    expected = {(mode, *k[1:]): run for k, run in expected.items() if k[0] == "mlx"}
    expected_keys = set(expected)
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


def verify_tokens(tokens, choices):
    """Require one reference decision per generated token, including the last."""
    if not tokens or len(tokens) != len(choices):
        raise ValueError("Incomplete token replay")
    for index, (token, choice) in enumerate(zip(tokens, choices), 1):
        if token != choice:
            raise ValueError(f"Reference mismatch at token {index}")


def block_budget(rows, target=75):
    """Show the required verification time at the observed draft acceptance."""
    blocks = sum(r["blocks"] for r in rows)
    tokens = sum(r["tokens"] - 1 for r in rows)
    seconds = sum(r["decode_s"] for r in rows)
    return dict(tokens_per_block=round(tokens / blocks, 3),
                ms_per_block=round(1000 * seconds / blocks, 2),
                target_tps=target,
                required_ms_per_block=round(1000 * tokens / blocks / target, 2))
