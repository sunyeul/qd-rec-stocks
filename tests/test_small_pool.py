"""The small-pool experiment: sector sampling, the balanced baseline and its own output paths. No network."""

import asyncio
import json
from argparse import Namespace
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest

from evaluation.report import archive_metrics
from ingest import backfill, config, snapshot, universe
from scripts import backtest
from shared import archive_format, qd_loop


def _members(sizes):
    return pd.DataFrame([{"ticker": f"{s}{i}", "name": f"{s} {i}", "sector": s}
                         for s, n in sizes.items() for i in range(n)])


def test_sector_sample_is_even_and_repeatable():
    members = _members({"Tech": 70, "Energy": 20, "Utilities": 2})
    picked = universe.sector_sample(members, 12)
    assert picked["sector"].value_counts().to_dict() == {"Tech": 5, "Energy": 5, "Utilities": 2}
    shuffled = members.sample(frac=1, random_state=3)
    assert universe.sector_sample(shuffled, 12)["ticker"].tolist() == picked["ticker"].tolist()


def test_sector_sample_barely_changes_with_the_membership():
    members = _members({"Tech": 70, "Energy": 20})
    before = set(universe.sector_sample(members, 20)["ticker"])
    gone = sorted(before)[0]
    after = set(universe.sector_sample(members[members["ticker"] != gone], 20)["ticker"])
    assert before - after == {gone}


def test_sector_sample_refuses_more_than_there_are():
    with pytest.raises(ValueError):
        universe.sector_sample(_members({"Tech": 3}), 4)


def test_backfill_collects_only_the_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path / "snapshots")
    asked = {}
    monkeypatch.setattr(universe, "fetch_index_asof",
                        lambda index, when: (_members({"Tech": 9, "Energy": 9}), "rev"))
    monkeypatch.setattr(backfill, "_raw_cache", lambda tickers: asked.setdefault("raw", tickers) and {})
    monkeypatch.setattr(backfill, "_raw_closes", lambda *a: pd.DataFrame())
    monkeypatch.setattr(backfill.news_history, "collect", lambda members, t: members[["ticker"]])
    monkeypatch.setattr(backfill.prices, "collect", lambda tickers, t: pd.DataFrame({"ticker": tickers}))
    backfill.main(["--dates", "2026-04-30", "--sample", "4"])
    stored = snapshot.read("universe", pd.Timestamp("2026-04-30").date())
    assert stored["sector"].value_counts().to_dict() == {"Tech": 2, "Energy": 2}
    assert asked["raw"] == stored["ticker"].tolist()
    assert "4 sampled" in stored["source"][0]


# --- balanced baseline ------------------------------------------------------------

def _loop(tmp_path, monkeypatch, iterations, *, method="novelty", balanced=True, fail=(), n_items=7):
    """Run the shared loop on fake items; returns how often each item was evaluated."""
    monkeypatch.setattr(archive_format, "reasoning_effort_for", lambda model, effort: None)
    ids = [f"S{i}" for i in range(n_items)]
    entry = lambda i, item: {"entry_id": f"e{i}", "item_id": item, "status": "active", "method": "seed",
                             "hypothesis": "h", "embedding": [float(i), 1.0], "created_at": str(i),
                             "judgment": {"score": 5}}
    seeds = tmp_path / "2026-01-01_0000_tag_seed_p_j.json"
    seeds.write_text(json.dumps({"metadata": {"completed_at": "x", "config": {"num_seeds": 1}},
                                 "entries": [entry(0, "S0")]}))
    failing, calls = Counter(fail), []

    async def step(profile, item, context, snapshot_, method_):
        if failing[item["item_id"]]:
            failing[item["item_id"]] -= 1
            raise RuntimeError("transient")
        calls.append(item["item_id"])
        return {"new_entry": {**entry(len(calls), item["item_id"]), "method": method_}, "action": "added"}

    monkeypatch.setattr(qd_loop, "reconcile_batch",
                        lambda ok, entries, **kw: entries.extend(r["new_entry"] for r in ok))
    d = qd_loop.Domain(
        app="t", step=step, quality=lambda e: e["judgment"]["score"], quality_name="score", quality_max=10,
        revisit_items=True, replaced_reason="",
        config=SimpleNamespace(PROPOSER_SUFFIX="_p", JUDGE_SUFFIX="_j", ARCHIVES_DIR=str(tmp_path), PROPOSER_MODEL="p",
                               JUDGE_MODEL="j", REASONING_EFFORT=None, NUM_CONTEXT_SAMPLES=3, NUM_NEIGHBORS_NOVELTY=3,
                               DEDUP_SIMILARITY_THRESHOLD=0.9, NUM_PARALLEL_WORKERS=3),
        profiles=SimpleNamespace(get_profile_text=lambda p: p, profile_tag=lambda p: "tag"),
        items=SimpleNamespace(load_items=lambda p: [{"item_id": i} for i in ids],
                              load_item_embeddings=lambda p: {i: [1.0, 0.0] for i in ids}))
    asyncio.run(qd_loop._run(d, Namespace(profile="x", method=method, iterations=iterations, seed=0, balanced=balanced,
                                          ts_sigma=0.1, ts_diversity_beta=1.0, out_tag="balanced")))
    return Counter(calls)


def test_balanced_selection_visits_every_stock_equally(tmp_path, monkeypatch):
    assert set(_loop(tmp_path, monkeypatch, 14).values()) == {2}
    saved = next(tmp_path.glob("*_novelty_balanced_*.json"))
    assert json.loads(saved.read_text())["metadata"]["config"]["selection"] == "balanced"


def test_balanced_selection_retries_a_failed_stock_in_its_round(tmp_path, monkeypatch):
    visits = _loop(tmp_path, monkeypatch, 14, fail=["S2", "S5"])
    assert len(visits) == 7 and set(visits.values()) == {2}


def test_plain_random_selection_still_draws_with_replacement(tmp_path, monkeypatch):
    assert len(set(_loop(tmp_path, monkeypatch, 14, balanced=False).values())) > 1


def test_balanced_is_refused_for_the_bandit(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="balanced"):
        _loop(tmp_path, monkeypatch, 7, method="qd_rec")


# --- runner -----------------------------------------------------------------------

def _plan(tmp_path, monkeypatch, *argv):
    """The commands main() would run, with every step stubbed out."""
    commands, done = [], set()

    def run(module, *args, **env):
        commands.append((module, *args))
        if module == "apps.stocks.seed":
            done.add("seed")
        if module == "apps.stocks.qd_rec":
            done.add("_".join([args[args.index("--method") + 1], *args[args.index("--out-tag") + 1:][:1]]
                              if "--out-tag" in args else [args[args.index("--method") + 1]]))

    for key in ("QD_STOCKS_DATA", "QD_ARCHIVES_ROOT", "PYTHONUNBUFFERED"):
        monkeypatch.setenv(key, "")  # main() sets them; this restores them afterwards
    monkeypatch.setattr(backtest, "ROOT", tmp_path)
    monkeypatch.setattr(backtest, "run", run)
    monkeypatch.setattr(backtest, "latest", lambda tag, stage, n=None: stage if stage in done else None)
    monkeypatch.setattr(backtest, "remaining_budget", lambda: 5.0)
    monkeypatch.setattr(backtest, "settled_usage", lambda: 0.0)
    monkeypatch.setattr("sys.argv", ["backtest", *argv])
    backtest.main()
    return commands


def test_pool_run_is_small_and_leaves_the_full_backtest_alone(tmp_path, monkeypatch):
    commands = _plan(tmp_path, monkeypatch, "--pool-size", "50")
    assert commands[0] == ("ingest.backfill", "--dates", "2026-04-30", "--sample", "50")
    runs = [c[1:] for c in commands if c[0] == "apps.stocks.qd_rec"]
    assert runs == [("--method", "qd_rec", "--iterations", "100"),
                    ("--method", "novelty", "--iterations", "100", "--balanced", "--out-tag", "balanced")]
    assert commands[-1][-1] == "reports/pool50"
    assert not any("backtest500" in str(part) for c in commands for part in c)
    manifest = json.loads((tmp_path / "archives/pool50/runs.json").read_text())
    assert [r["method"] for r in manifest] == ["qd_rec", "novelty_balanced"]


def test_full_backtest_plan_is_unchanged(tmp_path, monkeypatch):
    commands = _plan(tmp_path, monkeypatch, "--dates", "2026-04-30")
    assert commands[0] == ("ingest.backfill", "--dates", "2026-04-30")
    runs = [c[1:] for c in commands if c[0] == "apps.stocks.qd_rec"]
    assert runs == [("--method", "qd_rec", "--iterations", "300"), ("--method", "novelty", "--iterations", "300")]
    assert commands[-1][-1] == "reports/backtest500"


def test_report_counts_stocks_with_rival_ideas():
    entry = lambda i, tk, status, score: {"entry_id": str(i), "item_id": tk, "status": status, "method": "qd_rec",
                                          "embedding": [1.0, float(i)], "created_at": str(i),
                                          "judgment": {"score": score}}
    entries = [entry(1, "A", "active", 4), entry(2, "A", "active", 5), entry(3, "B", "active", 3),
               entry(4, "B", "discarded", 0)]
    closes = pd.DataFrame({"A": 1.0, "B": 1.0, "SPY": 1.0}, index=pd.bdate_range("2026-04-30", periods=3))
    out = archive_metrics(entries, closes, pd.Timestamp("2026-04-30").date())
    assert out["stocks_with_2plus"] == 1 and out["mean_new_score"] == 3.0
