"""Run the backtest: backfill snapshots, build cards, seed, run each variant, report.

    uv run python -m scripts.backtest                  # every date
    uv run python -m scripts.backtest --step 1         # one more unfinished date, then report and stop
    uv run python -m scripts.backtest --dates 2026-04-30 --iterations 10   # a quick trial
    uv run python -m scripts.backtest --pool-size 50   # small, cheap experiment (see below)

--pool-size N runs on N stocks spread evenly over the sectors: one date and 2N evaluations
per method unless told otherwise, QD-Rec against a baseline that visits every stock equally
often. Its data, archives and report live under the name poolN, apart from the full backtest.

Every snapshot date is after the knowledge cutoff of the proposer, critique and
summary models (apps/stocks/config.py), so the models cannot know what followed.
Finished runs are skipped on a rerun.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from shared.archive_format import load_archive

ROOT = Path(__file__).resolve().parent.parent
# Month ends after the proposer's knowledge cutoff (gemini-3.5-flash-lite, March 2026),
# up to the last date with a full month of closes before 2026-10-22. Scored on 1-month
# returns (3 months where passed).
DATES = ["2026-04-30", "2026-05-29", "2026-06-30", "2026-07-31", "2026-08-31", "2026-09-22"]
# name -> (loop method, anonymized cards)
VARIANTS = {"qd_rec": ("qd_rec", False), "novelty": ("novelty", False), "qd_rec_anon": ("qd_rec", True),
            "novelty_balanced": ("novelty", False)}
# Runs with --balanced: every stock once per round, not drawn with replacement. The tag in the
# archive's name keeps them apart from plain Novelty runs.
BALANCED = {"novelty_balanced": "balanced"}
# QD-Rec against the Novelty contrast (random stocks, no few-shot evolution) on every date.
DEFAULT_VARIANTS = ["qd_rec", "novelty"]
# Anonymized QD-Rec on two dates: how much the model's knowledge of company names
# shifts the picks (the "distraction effect" of Glasserman & Lin).
EXTRA = {"2026-05-29": ["qd_rec_anon"], "2026-08-31": ["qd_rec_anon"]}
# A small pool is for revisits and rival ideas on one stock, so its baseline has to revisit
# stocks as often as QD-Rec can.
POOL_VARIANTS = ["qd_rec", "novelty_balanced"]


def env_for(name: str) -> dict[str, str]:
    """Where the experiment `name` keeps its data and archives."""
    return {"QD_STOCKS_DATA": f"data/{name}", "QD_ARCHIVES_ROOT": f"archives/{name}",
            "PYTHONUNBUFFERED": "1"}  # stream each step's progress into the log as it happens


def stage_of(variant: str) -> str:
    """The stage token of a variant's archive name: the method, plus the tag of a balanced run."""
    method = VARIANTS[variant][0]
    return f"{method}_{BALANCED[variant]}" if variant in BALANCED else method


def key_status() -> dict:
    """The OpenRouter key's spend so far ("usage") and "limit_remaining" (None without a limit)."""
    import requests
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return requests.get("https://openrouter.ai/api/v1/key", timeout=30,
                        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}).json()["data"]


def remaining_budget() -> float | None:
    """Dollars still spendable: the smaller of the key's limit and the account's credit
    balance (a key limit above the balance does not help)."""
    import requests

    status = key_status()  # also loads .env
    data = requests.get("https://openrouter.ai/api/v1/credits", timeout=30,
                        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}).json()["data"]
    left = [data["total_credits"] - data["total_usage"], status.get("limit_remaining")]
    return min(x for x in left if x is not None)


def settled_usage() -> float:
    """Spend so far, after a pause: OpenRouter books costs with a delay of some seconds.

    shortcut: per-run costs can still leak a little into the next run; the total is exact.
    """
    time.sleep(30)
    return key_status()["usage"]


def run(module: str, *args: str, **env: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"\n$ {' '.join(f'{k}={v}' for k, v in env.items())} {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env}, check=True)


def latest(tag: str, stage: str, iterations: int | None = None) -> str | None:
    """The newest completed archive for this tag, stage and pair of models, or None. With
    `iterations`, runs of another size are passed over, so a 10-evaluation trial neither
    stands in for a full run nor hides one."""
    from apps.stocks import config  # imported after the environment is set, for its model suffixes

    stem = f"*_{tag}_{stage}{config.PROPOSER_SUFFIX}{config.JUDGE_SUFFIX}"
    root = Path(config.ARCHIVES_DIR)
    # "-2" is what unique_archive_path adds to a second file of the same minute.
    paths = [*root.glob(f"{stem}.json"), *root.glob(f"{stem}-[0-9].json")]
    for path in sorted(paths, key=lambda p: (p.name[:15], p.stat().st_mtime), reverse=True):
        meta = load_archive(str(path))["metadata"]
        cfg = meta["config"]
        if (meta.get("completed_at") and iterations in (None, cfg.get("num_iterations"))
                and (cfg["proposer_model"], cfg["judge_model"]) == (config.PROPOSER_MODEL, config.JUDGE_MODEL)):
            return str(path)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool-size", type=int,
                    help="run on this many stocks, spread evenly over the sectors, under the name pool<N>")
    ap.add_argument("--dates", help=f"default: {','.join(DATES)}; with --pool-size only the first")
    ap.add_argument("--variants", help=f"any of {', '.join(VARIANTS)}; default: {','.join(DEFAULT_VARIANTS)}, "
                                       f"with --pool-size {','.join(POOL_VARIANTS)}")
    # About $0.002 per evaluation (measured 2026-10-24) plus $0.15 per date for news summaries.
    ap.add_argument("--iterations", type=int, help="per method (default: 300; with --pool-size N, 2N)")
    ap.add_argument("--min-budget", type=float, default=0.5,
                    help="stop starting new LLM runs when less than this many dollars can be spent")
    ap.add_argument("--step", type=int, default=0,
                    help="run LLM work for at most this many unfinished dates, then report on every finished "
                         "date and stop (0 = all)")
    ap.add_argument("--no-extra", action="store_true", help="skip the extra runs in EXTRA")
    ap.add_argument("--manifest", help="default: archives/<name>/runs.json")
    args = ap.parse_args()
    name = f"pool{args.pool_size}" if args.pool_size else "backtest500"
    extra = EXTRA if not (args.pool_size or args.variants or args.no_extra) else {}
    base_variants = args.variants.split(",") if args.variants else POOL_VARIANTS if args.pool_size else DEFAULT_VARIANTS
    dates = args.dates.split(",") if args.dates else DATES[:1] if args.pool_size else DATES
    iterations = args.iterations or (2 * args.pool_size if args.pool_size else 300)
    manifest = ROOT / (args.manifest or f"archives/{name}/runs.json")
    os.environ.update(env_for(name))

    run("ingest.backfill", "--dates", ",".join(dates), *(["--sample", str(args.pool_size)] if args.pool_size else []))
    from apps.stocks.profiles import DEFAULT_PROFILE

    runs = []
    out_of_budget = False
    started = 0
    # Spend and wall time per finished run, kept across calls for the report.
    costs_file = manifest.with_name(manifest.stem + "_costs.json")
    costs = json.loads(costs_file.read_text(encoding="utf-8")) if costs_file.exists() else {}

    def tag_of(t, variant):
        return f"{DEFAULT_PROFILE}-{t}-{'anon' if VARIANTS[variant][1] else 'named'}"

    for t in dates:
        variants = [*base_variants, *extra.get(t, [])]
        unfinished = [v for v in variants if not latest(tag_of(t, v), stage_of(v), iterations)]
        if unfinished and args.step and started >= args.step:
            continue  # left for the next --step call
        started += bool(unfinished)
        for variant in variants:
            method, anon = VARIANTS[variant]
            env = {"SNAPSHOT_DATE": t, "ANONYMIZE": "1" if anon else "0"}
            tag = tag_of(t, variant)
            if variant not in unfinished:
                runs.append({"t": t, "method": variant, "archive": latest(tag, stage_of(variant), iterations)})
                continue
            left = remaining_budget()
            if left is not None and left < args.min_budget:
                print(f"\n[budget] ${left:.2f} left, below --min-budget; reporting the {len(runs)} finished runs")
                out_of_budget = True
                break
            spent, started_at = settled_usage(), time.time()
            run("apps.stocks.create_embeddings", **env)
            # Each card mode gets its own seed archive, shared by the methods that use it.
            if not latest(tag, "seed"):
                run("apps.stocks.seed", **env)
            if not latest(tag, stage_of(variant), iterations):
                run("apps.stocks.qd_rec", "--method", method, "--iterations", str(iterations),
                    *(["--balanced", "--out-tag", BALANCED[variant]] if variant in BALANCED else []), **env)
            archive = latest(tag, stage_of(variant), iterations)
            # Includes this date's cards and seed when this run was the first to need them.
            costs[archive] = {"cost": round(settled_usage() - spent, 4),
                              "minutes": round((time.time() - started_at) / 60, 1)}
            costs_file.parent.mkdir(parents=True, exist_ok=True)
            costs_file.write_text(json.dumps(costs, indent=1), encoding="utf-8")
            runs.append({"t": t, "method": variant, "archive": archive})
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(runs, indent=1), encoding="utf-8")
        if out_of_budget:
            break

    run("evaluation.report", "--manifest", str(manifest), "--out", f"reports/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
