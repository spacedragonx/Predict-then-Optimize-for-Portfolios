"""
Phase 3 tests for the Streamlit dashboard.  Run from the repo root:   pytest -q
"""

import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dashboard import claims, data as D, stats  # noqa: E402

ART = str(ROOT / "artifacts")
FORBIDDEN = ("outperform", "beats ", "superior")


# ---------------------------------------------------------------- isolation
def test_dashboard_does_not_import_torch_or_sklearn():
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import dashboard.data, dashboard.stats, dashboard.claims, app_data;"
        "bad=[m for m in ('torch','sklearn') if m in sys.modules];"
        "assert not bad, bad" % ROOT
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_sources_read_only_artifacts():
    for path in [ROOT / "app.py", *(ROOT / "dashboard").glob("*.py")]:
        src = path.read_text(encoding="utf-8")
        for bad in ("data_csv", "data_save", "data_parquet", "import torch", "import sklearn",
                    "from sklearn"):
            assert bad not in src, f"{path.name} references {bad}"


def test_requirements_are_minimal():
    names = set()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            names.add(re.split(r"[<>=!~ ]", line)[0].lower())
    assert names == {"streamlit", "pandas", "numpy", "plotly"}


# ---------------------------------------------------------------- discovery
def test_discovery_matches_artifact_files():
    art = D.get_artifacts(ART)
    ids = set(D.discover_strategies(art))
    for wf in glob.glob(os.path.join(ART, "weights_*.csv")):
        key = re.match(r"weights_(.+)\.csv", os.path.basename(wf)).group(1)
        expected = f"spo_{key}" if re.fullmatch(r"fee\d+", key) else key
        if expected in D.degenerate_equal_weight_ids(art):
            assert expected not in ids, expected      # literally equal weight: excluded
            continue
        assert expected in ids, expected
    assert {"spo_matched", "equal_weight", "spy"} <= ids


def test_degenerate_equal_weight_strategy_is_excluded_and_not_counted():
    art = D.get_artifacts(ART)
    assert D.degenerate_equal_weight_ids(art) == ["twostage_trainmean"]
    ids = D.discover_strategies(art)
    assert "twostage_trainmean" not in ids
    n_spo = len(D.trained_fees(art))
    # SPO models + invvol, minvar, naive, tuned + SPY; trainmean is no longer counted
    assert D.build_summary(ART, 5, None, None)["n_compared"] == n_spo + 5
    # genuine strategies are never flagged
    for k in ("invvol", "minvar", "twostage_naive", "twostage_tuned"):
        assert k not in D.degenerate_equal_weight_ids(art)


def test_nearest_trained_fee_and_ties():
    fees = [0, 5, 10, 25, 50]
    assert D.nearest_trained_fee(5, fees) == 5
    assert D.nearest_trained_fee(7, fees) == 5
    assert D.nearest_trained_fee(8, fees) == 10
    assert D.nearest_trained_fee(15, fees) == 10      # |15-10| < |25-15|
    assert D.nearest_trained_fee(2.5, fees) == 0      # tie -> lower fee
    assert D.nearest_trained_fee(40, fees) == 50


# ---------------------------------------------------------------- recost correctness
@pytest.mark.parametrize("sid,fee", [("spo_fee0", 0), ("spo_fee5", 5), ("spo_fee10", 10),
                                     ("spo_fee25", 25), ("spo_fee50", 50)])
def test_recost_matches_stored_spo_files(sid, fee):
    stored = pd.read_csv(Path(ART) / f"strategy_fee{fee}.csv", index_col=0)
    got = D.get_returns(ART, sid, fee)
    np.testing.assert_allclose(got["net"].to_numpy(), stored["net"].to_numpy(), atol=1e-9)
    np.testing.assert_allclose(got["turnover"].to_numpy(), stored["turnover"].to_numpy(), atol=1e-9)


@pytest.mark.parametrize("name", ["twostage_naive", "twostage_tuned", "minvar", "invvol"])
def test_recost_matches_stored_baselines_at_reference_fee(name):
    meta = D.get_artifacts(ART)["meta"]
    ref = float(meta["baseline_reference_fee_bps"])
    stored = pd.read_csv(Path(ART) / f"strategy_{name}.csv", index_col=0)
    got = D.get_returns(ART, name, ref)
    np.testing.assert_allclose(got["net"].to_numpy(), stored["net"].to_numpy(), atol=1e-9)


def test_benchmarks_and_stats_match_artifacts():
    art = D.get_artifacts(ART)
    bm = art["benchmarks"]
    ew = D.get_returns(ART, "equal_weight", 0)
    np.testing.assert_allclose(ew["gross"].to_numpy(), bm["equal_weight"].to_numpy(), atol=1e-9)
    spy = D.get_returns(ART, "spy", 37)               # fee must not matter
    np.testing.assert_allclose(spy["net"].to_numpy(), bm["spy"].to_numpy(), atol=1e-12)
    assert (spy["turnover"] == 0).all()

    m = art["metrics"]["equal_weight"]
    s = stats.summarize(ew["net"].to_numpy())
    assert abs(s["sharpe"] - m["sharpe"]) < 1e-6
    assert abs(s["max_drawdown"] - m["max_drawdown"]) < 1e-9
    assert abs(s["ann_return"] - m["ann_return"]) < 1e-9


def test_equal_weight_pays_for_drift_but_spy_does_not():
    to_ew = D.get_returns(ART, "equal_weight", 5)["turnover"].mean() * 252
    assert 0.5 < to_ew < 10
    assert D.get_returns(ART, "spy", 5)["turnover"].sum() == 0


def test_date_slicing_keeps_full_window_drift_turnover():
    full = D.get_returns(ART, "spo_fee5", 5)
    part = D.get_returns(ART, "spo_fee5", 5, "2025-03-03", "2025-06-30")
    np.testing.assert_allclose(part["net"].to_numpy(), full.loc[part.index, "net"].to_numpy())
    assert part.index[0] >= "2025-03-03" and part.index[-1] <= "2025-06-30"


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_is_deterministic_and_self_comparison_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0005, 0.01, 250)
    y = rng.normal(0.0003, 0.01, 250)
    a = stats.block_bootstrap_sharpe_diff(x, y)
    b = stats.block_bootstrap_sharpe_diff(x, y)
    assert a == b
    z = stats.block_bootstrap_sharpe_diff(x, x)
    assert z["lo"] == 0.0 and z["hi"] == 0.0 and z["point"] == 0.0


def test_bootstrap_detects_clear_difference_and_short_series():
    rng = np.random.default_rng(1)
    y = rng.normal(0.0, 0.01, 250)
    x = y + 0.004                                     # strictly better every day
    r = stats.block_bootstrap_sharpe_diff(x, y)
    assert r["lo"] > 0
    short = stats.block_bootstrap_sharpe_diff(x[:10], y[:10])
    assert np.isnan(short["lo"])


def test_equal_weight_vs_itself_in_dashboard_is_zero():
    b = D.sharpe_diff_vs_ew(ART, "equal_weight", 5)
    assert b["lo"] == 0.0 and b["hi"] == 0.0


# ---------------------------------------------------------------- claims
def test_interval_status_labels():
    assert claims.interval_status(0.1, 0.9) == "above"
    assert claims.interval_status(-0.9, -0.1) == "below"
    assert claims.interval_status(-0.3, 0.4) == "indistinguishable"
    assert claims.interval_status(0.0, 0.5) == "indistinguishable"     # touching zero is not significant
    assert claims.interval_status(float("nan"), 1.0) == "unknown"


@pytest.mark.parametrize("lo,hi,phrase", [
    (0.1, 0.9, "significantly above equal weight"),
    (-0.9, -0.1, "significantly below equal weight"),
    (-0.3, 0.4, "not distinguishable from equal weight"),
])
def test_summary_text_follows_interval_and_avoids_forbidden_words(lo, hi, phrase):
    matched = {"label": "SPO LSTM (trained @ 5 bps, matched)", "sharpe": 1.5, "ew_sharpe": 1.3,
               "point": 0.2, "lo": lo, "hi": hi, "status": claims.interval_status(lo, hi)}
    text = claims.summary_text(5, "2025-01-02", "2025-12-31", 250, matched, [], [], 9)
    assert phrase in text
    assert "9 strategies" in text
    for word in FORBIDDEN:
        assert word not in text.lower()


def test_dynamic_summary_on_real_artifacts_has_no_forbidden_words():
    for fee in (0, 5, 10, 25, 50):
        s = D.build_summary(ART, fee, None, None)
        text = claims.summary_text(fee, "a", "b", s["n_days"], s["matched"], s["below"],
                                   s["above"], s["n_compared"])
        for word in FORBIDDEN:
            assert word not in text.lower()
        # the status sentence must agree with the bootstrap interval
        m = s["matched"]
        expected = claims.PHRASES[claims.interval_status(m["lo"], m["hi"])]
        assert expected in text


def test_stage1_sentence_uses_data():
    weak = {"a": {"t_stat": 0.5}, "b": {"t_stat": -1.2}, "z": {"t_stat": "n/a"}}
    strong = {"a": {"t_stat": 2.6}}
    assert "no statistically significant" in claims.stage1_sentence(weak)
    assert "above 2" in claims.stage1_sentence(strong) and "no statistically" not in claims.stage1_sentence(strong)


# ---------------------------------------------------------------- app smoke tests
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _run(setup=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    if setup:
        setup(at)
        at.run()
    return at


def test_app_runs_with_defaults():
    at = _run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4


@pytest.mark.parametrize("fee", [0, 50])
def test_app_runs_at_extreme_fees(fee):
    at = _run(lambda a: a.sidebar.slider[0].set_value(fee))
    assert not at.exception, at.exception


def test_app_runs_with_single_and_all_strategies():
    ids = D.discover_strategies(D.get_artifacts(ART))
    at = _run(lambda a: a.sidebar.multiselect[0].set_value([ids[0]]))
    assert not at.exception, at.exception
    at = _run(lambda a: a.sidebar.multiselect[0].set_value(ids))
    assert not at.exception, at.exception


def test_app_handles_empty_selection():
    at = _run(lambda a: a.sidebar.multiselect[0].set_value([]))
    assert not at.exception, at.exception
    assert any("at least one strategy" in w.value.lower() for w in at.warning)
