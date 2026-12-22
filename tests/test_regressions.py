"""Regression tests for the 2026-12 bug hunt: share classes, card text, number check, reruns, report. No network.

    uv run python -m pytest tests -q
"""

import asyncio
import json
import pickle
from datetime import date

import pandas as pd
import pytest

from apps.stocks import config as stocks_config
from apps.stocks import items, proposer, summaries
from apps.stocks.numbers import to_digits
from apps.stocks.verifier import verify
from evaluation.report import active_quality_curve, portfolio_metrics
from evaluation.returns import forward_returns
from ingest import backfill, config, news_history, snapshot
from scripts import backtest

T = date(2026, 4, 30)


# --- share classes -----------------------------------------------------------

def _raw(quoted, implied, diluted, net_income=100.0, equity=500.0):
    st = pd.DataFrame({"revenue": [900.0, 1000.0], "operating_income": [100.0, 150.0], "net_income": [80.0, net_income],
                       "diluted_shares": [diluted, diluted], "equity": [equity, equity], "debt": [50.0, 50.0]},
                      index=pd.to_datetime(["2024-12-31", "2025-12-31"]))
    return {"info": {"name": "X", "industry": "", "business_summary": "", "shares_now": quoted,
                     "shares_all_classes": implied}, "statements": st, "dividends": None}


def _fundamentals(raw):
    close = pd.Series(10.0, index=pd.bdate_range("2026-01-01", "2026-04-30"))
    return backfill.fundamentals_asof(raw, T, close, close)


def test_pe_counts_every_share_class():
    row = _fundamentals(_raw(quoted=54.56, implied=121.16, diluted=122.0))  # Alphabet's proportions
    assert row["market_cap"] == pytest.approx(1211.6)
    assert row["pe_trailing"] == pytest.approx(12.116) and row["pb"] == pytest.approx(1211.6 / 500)


def test_pe_ignores_units_whose_profit_is_not_in_net_income():
    row = _fundamentals(_raw(quoted=44.0, implied=170.0, diluted=44.5))  # Interactive Brokers' proportions
    assert row["market_cap"] == pytest.approx(1700) and row["pe_trailing"] == pytest.approx(4.4)


def test_share_counts_fall_back_to_the_quoted_class():
    assert backfill.share_counts({"shares_now": 10.0}) == (10.0, 10.0)
    assert backfill.share_counts({"shares_now": None}) == (None, None)


def test_negative_equity_gives_no_book_ratios():
    row = _fundamentals(_raw(10.0, 10.0, 10.0, equity=-50.0))
    assert row["negative_equity"] and row["roe"] is None and row["debt_to_equity"] is None and row["pb"] is None


# --- backfill reruns -----------------------------------------------------------

def test_old_raw_cache_entries_are_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "REQUEST_PAUSE_SEC", 0)
    old = _raw(1.0, 1.0, 1.0)
    del old["info"]["shares_all_classes"]
    (tmp_path / "history_raw.pkl").write_bytes(pickle.dumps({"OLD": old, "NEW": _raw(1.0, 1.0, 1.0)}))
    fetched = []
    monkeypatch.setattr(backfill, "fetch_raw", lambda tk: fetched.append(tk) or _raw(2.0, 2.0, 2.0))
    cache = backfill._raw_cache(["OLD", "NEW"])
    assert fetched == ["OLD"] and cache["OLD"]["info"]["shares_all_classes"] == 2.0


def test_interrupted_backfill_can_be_rerun(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path)
    idx = pd.bdate_range("2026-01-01", "2026-04-30")
    monkeypatch.setattr(backfill.universe, "collect", lambda f: pd.DataFrame({"ticker": ["X"], "name": ["X"], "sector": [""]}))
    monkeypatch.setattr(backfill, "_raw_cache", lambda tks: {"X": _raw(1.0, 1.0, 1.0)})
    monkeypatch.setattr(backfill, "_raw_closes", lambda tks, a, b: pd.DataFrame({"X": 10.0, "SPY": 10.0}, index=idx))
    monkeypatch.setattr(backfill.news_history, "collect", lambda m, t: pd.DataFrame({"ticker": ["X"]}))
    monkeypatch.setattr(backfill.prices, "collect", lambda tks, t: pd.DataFrame({"ticker": tks}))
    # Left behind by a run that stopped before the fundamentals.
    snapshot.write(pd.DataFrame({"ticker": ["HALF"]}), "universe", T)
    assert backfill.main(["--dates", str(T), "--universe-file", "u.csv"]) == 0
    assert snapshot.read("universe", T)["ticker"].tolist() == ["X"] and snapshot.exists("fundamentals", T)


# --- card --------------------------------------------------------------------

def _row(**kw):
    return {"ticker": "TRV", "name": "Travelers", "anon_id": "C-321", "sector": "Financials", "industry": "Insurance",
            "snapshot_date": "2026-04-30", "fundamentals_date": "2026-04-30", "fiscal_year_end": "2025-12-31",
            "market_cap": 6e10, "ret_1m": 0.046, "ret_3m": -0.077, "ret_12m": 0.155, "mom_12_1": 0.105, "vol_60d": 0.189,
            "avg_dollar_volume_20d": 4.5e8, "pe_trailing": 10.2, "pe_forward": None, "pb": 1.9, "dividend_yield": 1.5,
            "beta": 0.4, "revenue_growth_yoy": 0.052, "earnings_growth_yoy": 0.258, "operating_margin": 0.16,
            "profit_margin": 0.128, "roe": 0.19, "debt_to_equity": 28.2, "business_summary": "Insurer.",
            "news": {"n_articles": 1, "facts": ["Quarterly ROE reached 22%.", "Sold a unit for $450 million."]}, **kw}


def test_card_names_the_fiscal_year_and_drops_the_missing_forward_pe():
    card = items.item_text(_row())
    assert "fiscal year ended 2025-12-31" in card and "forward" not in card
    assert "forward 9.5" in items.item_text(_row(pe_forward=9.5))


def test_card_explains_negative_equity():
    card = items.item_text(_row(negative_equity=True, pb=None, roe=None, debt_to_equity=None))
    assert "ROE not meaningful (negative equity)" in card and "N/A%" not in card


def test_business_summary_is_not_cut_at_abbreviations():
    text = "Alphabet Inc. sells ads in the U.S. and Europe. It runs a cloud. It makes phones. Fourth."
    assert items._first_sentences(text) == "Alphabet Inc. sells ads in the U.S. and Europe. It runs a cloud. It makes phones."


# --- number check -------------------------------------------------------------

def _check(thesis):
    return verify({"thesis": thesis}, items.item_text(_row()), "3 to 12 months, S&P 500")["unmatched"]


@pytest.mark.parametrize("thesis", [
    "P/E of 10.2, ROE of 19% and earnings growth of 25.8%.",
    "A P/E of ten point two and a 1M return of plus four point six percent.",
    "After a 3M pullback of 7.7%, with a 3M return of -7.7%.",
    "1M and 12M returns of 4.6% and 15.5%.",          # a list is not tied to a metric
    "ROE of 22% last quarter.",                         # from the news
    "A $450 million sale; four hundred fifty million dollars in cash.",
    "Strong FY2026 and Q1 2026 results.",
    "A 25.8% earnings growth, net margin of 13%, 12-1M momentum of 10.5%.",
])
def test_numbers_from_the_card_pass(thesis):
    assert _check(thesis) == []


@pytest.mark.parametrize("thesis, unmatched", [
    ("ROE of 10.2%.", ["ROE 10.2"]),                    # the P/E
    ("3M return of +7.7%.", ["+7.7"]),                  # the card says -7.7%
    ("A strong 3M return of 7.7%.", ["3M return 7.7"]),
    ("Margins of fifty-five point five percent.", ["55.5"]),
    ("A $450 billion sale.", ["450"]),
    ("Revenue rose 18%.", ["18"]),
])
def test_changed_numbers_fail(thesis, unmatched):
    assert _check(thesis) == unmatched


def test_half_values_round_up_as_people_do():
    assert verify({"thesis": "P/E near 13."}, "P/E trailing 12.5")["passed"]


@pytest.mark.parametrize("text, digits", [
    ("thirty-one point six percent", "31.6 percent"), ("eight-point-seven billion", "8.7 billion"),
    ("ninety-seven point seventy-five percent", "97.75 percent"), ("one point zero five percent", "1.05 percent"),
    ("one hundred and eight percent", "108 percent"), ("minus seventeen percent", "-17 percent"),
    ("one of two brands", "one of two brands"),
])
def test_spelled_out_numbers(text, digits):
    assert to_digits(text) == digits


def test_summary_bullets_with_spelled_out_inventions_are_dropped():
    assert summaries.keep_grounded(["Sales rose forty percent.", "Sales rose eight percent."], "Sales rose 8%") == [
        "Sales rose eight percent."]


# --- summaries and critique ---------------------------------------------------

def test_summary_is_rebuilt_when_the_articles_change_but_not_their_number(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path / "snapshots")
    monkeypatch.setattr(stocks_config, "CARDS_DIR", tmp_path / "cards")
    seen = []

    async def fake(row, articles, anonymize):
        seen.append(articles["title"].tolist())
        return {"facts": [], "contested": [], "n_articles": len(articles)}

    monkeypatch.setattr(summaries, "summarize_one", fake)
    for title in ("old", "new", "new"):
        snapshot.write(pd.DataFrame([{"id": title, "ticker": "X", "title": title, "summary": "", "publisher": "p",
                                      "published_at": "2026-04-20T00:00:00+00:00"}]), "news", T, overwrite=True)
        asyncio.run(summaries.build_async(T, [{"ticker": "X"}], False))
    assert seen == [["old"], ["new"]]


def test_critique_given_as_a_list_is_joined(monkeypatch):
    class Reply:
        choices = [type("C", (), {"message": type("M", (), {"content": '{"critique": ["- a", "b"]}'})})]

    async def create(client, **kwargs):
        return Reply

    monkeypatch.setattr(proposer, "acreate", create)
    monkeypatch.setattr(proposer, "client", lambda: None)
    monkeypatch.setattr(proposer, "item_text", lambda s: "card")
    assert asyncio.run(proposer.critique_async({}, "thesis")) == "- a\n- b"


def test_news_query_keeps_names_that_are_everyday_words():
    assert news_history.search_name("News Corp (Class A)") == "News Corp"
    assert news_history.search_name("Dow Inc.") == "Dow Inc."


# --- backtest runner ------------------------------------------------------------

def test_a_trial_run_neither_replaces_nor_hides_a_full_run(tmp_path, monkeypatch):
    monkeypatch.setattr(stocks_config, "ARCHIVES_DIR", str(tmp_path))

    def archive(stamp, n, extra=""):
        path = tmp_path / f"{stamp}_tag_qd_rec{stocks_config.PROPOSER_SUFFIX}{stocks_config.JUDGE_SUFFIX}{extra}.json"
        path.write_text(json.dumps({"entries": [], "metadata": {"completed_at": "x", "config": {
            "num_iterations": n, "proposer_model": stocks_config.PROPOSER_MODEL,
            "judge_model": stocks_config.JUDGE_MODEL}}}))
        return str(path)

    archive("2026-10-24_0100", 10)
    assert backtest.latest("tag", "qd_rec", 300) is None
    full = archive("2026-10-24_0200", 300, "-2")
    archive("2026-10-24_0300", 10)
    assert backtest.latest("tag", "qd_rec", 300) == full


# --- evaluation -------------------------------------------------------------------

def test_a_stock_that_stops_trading_keeps_its_last_return():
    idx = pd.bdate_range("2026-04-30", periods=22)
    closes = pd.DataFrame({"A": 10.0, "B": [10.0, 5.0] + [None] * 20, "C": None, "SPY": 10.0}, index=idx, dtype=float)
    assert forward_returns(closes, T, 21)["B"] == pytest.approx(-0.5)
    out = portfolio_metrics(["A", "B", "C"], closes, T)
    assert out["n"] == 2 and out["excess_1m"] == pytest.approx(-0.25 - 0.002)


def test_metrics_before_the_horizon_has_passed_are_blank():
    closes = pd.DataFrame({"A": 10.0, "SPY": 10.0}, index=pd.bdate_range("2026-04-30", periods=5))
    out = portfolio_metrics(["A"], closes, T)
    assert pd.isna(out["excess_1m"]) and pd.isna(out["holding_corr"])


def test_quality_curve_does_not_count_a_replaced_idea():
    entries = [
        {"entry_id": "old", "method": "seed", "created_at": "1", "replaced_by_entry_id": "new", "replaced_at": "4",
         "judgment": {"score": 0}},
        {"entry_id": "new", "method": "qd_rec", "created_at": "3", "admit_path": "duel_win", "judgment": {"score": 4}}]
    assert active_quality_curve(entries) == [4.0]
