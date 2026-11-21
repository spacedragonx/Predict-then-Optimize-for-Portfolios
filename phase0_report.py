"""
Before / after comparison for Phase 0.

legacy : Results/test_outputs.pt   (original pipeline: misaligned target, no costs in training)
fixed  : Results/test_outputs_v1.pt (Phase 0 pipeline)

Legacy results contain no costs, so we apply the same cost rate to the legacy
weights afterwards (turnover computed from the saved weights) to make the
comparison like-for-like. The two test windows differ by a few days at the
start (70/10/20 vs 80/20 split) and the legacy target was shifted one day.

Run:  python phase0_report.py [--tag v1]
"""

import argparse

import numpy as np
import torch

from metrics import summarize, format_row, HEADER


def main(tag):
    legacy = torch.load("Results/test_outputs.pt", weights_only=False)
    fixed = torch.load(f"Results/test_outputs_{tag}.pt", weights_only=False)
    cost = float(fixed["cost_rate"])

    lw = np.asarray(legacy["weights"])
    l_turn = np.abs(np.diff(lw, axis=0, prepend=lw[:1])).sum(axis=1)   # row 0: zero cost
    l_gross = np.asarray(legacy["portfolio_returns"])
    l_net = l_gross - cost * l_turn

    print(f"\nCost rate applied: {cost * 1e4:g} bps per unit turnover")
    print(f"Legacy test days: {len(l_gross)} | Fixed test days: {len(fixed['net_returns'])}\n")
    print(HEADER)
    print(format_row("LEGACY SPO (gross, as reported)", summarize(l_gross, l_turn)))
    print(format_row("LEGACY SPO (net, costs added)", summarize(l_net, l_turn)))
    print(format_row("FIXED  SPO (gross)", summarize(fixed["gross_returns"], fixed["turnover"])))
    print(format_row("FIXED  SPO (net)", summarize(fixed["net_returns"], fixed["turnover"])))
    print(format_row("Equal weight (legacy window)", summarize(np.asarray(legacy["benchmark_returns"]))))
    print(format_row("Equal weight (fixed window)", summarize(fixed["benchmark_returns"])))
    print(format_row("SPY (fixed window)", summarize(fixed["spy_returns"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    main(p.parse_args().tag)
