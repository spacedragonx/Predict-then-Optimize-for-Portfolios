"""
Claim generation. Every sentence that states a ranking, a Sharpe comparison or
significance is produced here from bootstrap results, never typed by hand.

Rule: if the 90% interval of (strategy Sharpe - equal-weight Sharpe) includes
zero, the strategy is "not distinguishable from equal weight".
"""

import numpy as np

CHIPS = {
    "above": "significantly above EW",
    "below": "significantly below EW",
    "indistinguishable": "not distinguishable from EW",
    "benchmark": "benchmark",
    "unknown": "n/a (too few days)",
}

PHRASES = {
    "above": "significantly above equal weight",
    "below": "significantly below equal weight",
    "indistinguishable": "not distinguishable from equal weight",
    "unknown": "not comparable (too few days)",
}


def interval_status(lo, hi):
    if lo is None or hi is None:
        return "unknown"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "unknown"
    if lo > 0:
        return "above"
    if hi < 0:
        return "below"
    return "indistinguishable"


def chip(status):
    return CHIPS.get(status, "n/a")


def fmt_interval(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    return f"[{lo:+.2f}, {hi:+.2f}]"


def summary_text(fee_bps, start, end, n_days, matched, below, above, n_compared):
    """
    matched: dict(label, sharpe, ew_sharpe, point, lo, hi, status) for the SPO model
             trained at the fee nearest to the evaluation fee.
    below / above: lists of labels whose interval excludes zero.
    """
    if matched is None:
        return "No fee-aware SPO model is available in the artifacts."

    phrase = PHRASES.get(matched["status"], "not comparable")
    lines = [
        f"At **{fee_bps:g} bps** over **{n_days} trading days** ({start} to {end}), "
        f"**{matched['label']}** has a net Sharpe ratio of **{matched['sharpe']:.2f}** against "
        f"**{matched['ew_sharpe']:.2f}** for equal weight (point difference {matched['point']:+.2f}; "
        f"90% bootstrap interval {fmt_interval(matched['lo'], matched['hi'])}). "
        f"That is **{phrase}**."
    ]

    if below:
        lines.append("Significantly below equal weight at this fee: " + ", ".join(below) + ".")
    else:
        lines.append("No strategy is significantly below equal weight at this fee.")

    if above:
        lines.append("Significantly above equal weight at this fee: " + ", ".join(above) + ".")
    else:
        lines.append("No strategy is significantly above equal weight at this fee.")

    lines.append(
        f"{n_compared} strategies are compared with one benchmark on a single short window, "
        "so an occasional interval that excludes zero is expected by chance. "
        "Treat these results as indicative, not conclusive."
    )
    return "\n\n".join(lines)


def stage1_sentence(diagnostics):
    """Describe the return-forecast diagnostics from metrics.json['stage1_diagnostics']."""
    ts = []
    for name, d in diagnostics.items():
        t = d.get("t_stat")
        if isinstance(t, (int, float)) and np.isfinite(t):
            ts.append((name, float(t)))
    if not ts:
        return "No rank-IC statistics are available."
    name, t = max(ts, key=lambda kv: abs(kv[1]))
    if abs(t) < 2:
        return (f"No forecast has a rank-IC t-statistic above 2 in absolute value "
                f"(largest: {abs(t):.2f}), so there is no statistically significant "
                "out-of-sample ranking signal in the return forecasts.")
    return (f"At least one forecast has a rank-IC t-statistic above 2 in absolute value "
            f"({name}: {t:+.2f}); interpret with care given a single short window.")
