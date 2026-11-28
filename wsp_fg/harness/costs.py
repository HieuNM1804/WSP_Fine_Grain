"""Token use and cost of the editor's calls, from each turn's run.json (the CLI's result event).

Two figures per turn: the CLI's own cost, and an estimate from the token counts and the list prices below
(Anthropic first-party API, USD per million tokens; cache writes at 1.25x input for the 5-minute TTL and 2x for the
1-hour TTL). The CLI's total_cost_usd is cumulative over a resumed session (each `claude -p --resume` call reports
the session's total so far), so a turn's CLI cost is its difference from the previous call of the same session; the
token counts are per call. The CLI figure is the one reported; the estimate is a cross-check. Subscription tokens are not billed
per token: the figures then show what the same use would cost on the API.
"""
import glob
import json
import os

PRICES = {  # input, output, cache read (USD / 1M tokens)
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}
TOKEN_KEYS = ("input", "cache_write_5m", "cache_write_1h", "cache_read", "output", "thinking")


def turn_usage(record, model):
    """Token counts and costs of one turn from its run.json record (None if the call returned no usage)."""
    result = (record.get("audit") or {}).get("result") or {}
    usage = result.get("usage") or {}
    if not usage:
        return None
    created = usage.get("cache_creation_input_tokens") or 0
    detail = usage.get("cache_creation") or {}
    write_1h = detail.get("ephemeral_1h_input_tokens") or 0
    write_5m = detail.get("ephemeral_5m_input_tokens") or max(created - write_1h, 0)
    tokens = {"input": usage.get("input_tokens") or 0, "cache_write_5m": write_5m, "cache_write_1h": write_1h,
              "cache_read": usage.get("cache_read_input_tokens") or 0, "output": usage.get("output_tokens") or 0,
              "thinking": (usage.get("output_tokens_details") or {}).get("thinking_tokens") or 0}
    price_in, price_out, price_read = PRICES.get(model, PRICES["claude-opus-5-5"])
    estimate = (tokens["input"] * price_in + tokens["cache_write_5m"] * price_in * 1.25
                + tokens["cache_write_1h"] * price_in * 2.0 + tokens["cache_read"] * price_read
                + tokens["output"] * price_out) / 1e6
    cli = result.get("total_cost_usd")
    return {"tokens": tokens, "cost_cli_usd": float(cli) if isinstance(cli, (int, float)) else None,
            "cost_estimate_usd": estimate}


def summarize(turns_dir, model, upto_turn=None):
    """Totals over the turns of a run (optionally up to and including turn number upto_turn)."""
    total = {k: 0 for k in TOKEN_KEYS}
    cli, estimate, calls, missing_cli = 0.0, 0.0, 0, 0
    session_total = {}  # session id -> cumulative CLI cost reported by its last call
    for path in sorted(glob.glob(os.path.join(turns_dir, "t*", "run.json")),
                       key=lambda p: int(os.path.basename(os.path.dirname(p))[1:])):
        number = int(os.path.basename(os.path.dirname(path))[1:])
        if upto_turn is not None and number > upto_turn:
            continue
        try:
            record = json.load(open(path, encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        u = turn_usage(record, model)
        if u is None:
            continue
        calls += 1
        for k in TOKEN_KEYS:
            total[k] += u["tokens"][k]
        estimate += u["cost_estimate_usd"]
        session = record.get("session")
        if u["cost_cli_usd"] is None:
            missing_cli += 1
            cli += u["cost_estimate_usd"]
        else:
            before = session_total.get(session, 0.0) if record.get("resume") else 0.0
            cli += max(u["cost_cli_usd"] - before, 0.0)
            session_total[session] = u["cost_cli_usd"]
    total["input_all"] = total["input"] + total["cache_write_5m"] + total["cache_write_1h"] + total["cache_read"]
    return {"model": model, "editor_calls": calls, "tokens": total, "cost_usd": round(cli, 4),
            "cost_estimate_usd": round(estimate, 4), "calls_without_cli_cost": missing_cli,
            "upto_turn": upto_turn}


def describe(summary):
    t = summary["tokens"]
    return (f"{summary['editor_calls']} editor calls, input {t['input_all']:,} tokens "
            f"(cache read {t['cache_read']:,}, cache write {t['cache_write_5m'] + t['cache_write_1h']:,}, "
            f"uncached {t['input']:,}), output {t['output']:,} (thinking {t['thinking']:,}); "
            f"cost ${summary['cost_usd']:.2f} (estimate from tokens ${summary['cost_estimate_usd']:.2f})")
