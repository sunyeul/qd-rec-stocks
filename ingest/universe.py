"""Universe: S&P 500 (or S&P 100) members as Wikipedia listed them on a past date, or a CSV you provide.

The membership is stored with every snapshot, so evaluation knows exactly
which tickers were investable on each date (no survivorship bias from
re-reading today's list).
"""

import hashlib
from io import StringIO

import pandas as pd
import requests

_HEADERS = {"User-Agent": "qd-rec-stocks/0.1 (personal research)"}


def to_yahoo_symbol(symbol: str) -> str:
    """BRK.B -> BRK-B (Yahoo uses a dash for share classes)."""
    return symbol.strip().upper().replace(".", "-")


# index -> (Wikipedia page title, plausible member count range)
INDEXES = {"sp100": ("S&P 100", (90, 110)), "sp500": ("List of S&P 500 companies", (480, 520))}


def fetch_index_asof(index: str, when) -> tuple[pd.DataFrame, str]:
    """Members of `index` from the last Wikipedia revision at or before `when` (an aware
    datetime), so a backfilled snapshot uses the membership of its own date.
    Returns (members, revision time)."""
    api = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "prop": "revisions", "titles": INDEXES[index][0], "rvprop": "ids|timestamp",
              "rvlimit": 1, "rvstart": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "format": "json"}
    page = next(iter(requests.get(api, params=params, headers=_HEADERS, timeout=30).json()["query"]["pages"].values()))
    rev = page["revisions"][0]
    resp = requests.get("https://en.wikipedia.org/w/index.php", params={"oldid": rev["revid"]},
                        headers=_HEADERS, timeout=30)
    resp.raise_for_status()
    return _parse(resp.text, index), rev["timestamp"]


def _parse(html: str, index: str) -> pd.DataFrame:
    """The member table: S&P 100 has Symbol/Name/Sector, S&P 500 Symbol/Security/GICS Sector."""
    tables = pd.read_html(StringIO(html), match="Symbol")
    table = next(t for t in tables if "Symbol" in t.columns and ({"Name", "Security"} & set(t.columns)))
    name = "Name" if "Name" in table else "Security"
    sector = next((c for c in ("Sector", "GICS Sector") if c in table), None)
    out = pd.DataFrame({
        "ticker": table["Symbol"].map(to_yahoo_symbol),
        "name": table[name].astype(str),
        "sector": table[sector].astype(str) if sector else "",
    })
    lo, hi = INDEXES[index][1]
    if not lo <= len(out) <= hi:
        raise ValueError(f"{index} table has {len(out)} rows; the page layout may have changed")
    return out.drop_duplicates("ticker").reset_index(drop=True)


def sector_sample(members: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """`n` members spread as evenly over the sectors as their sizes allow, in ticker order.

    Tickers are ranked by a hash, not by a draw from the list, so the sample uses nothing
    but names and sectors and stays almost the same when a few index members change.
    """
    if not 0 < n <= len(members):
        raise ValueError(f"cannot sample {n} of {len(members)} members")
    key = members["ticker"].map(lambda tk: hashlib.sha256(f"{seed}:{tk}".encode()).hexdigest())
    ranked = members.assign(_key=key).sort_values("_key")
    # Every sector's first stock, then every sector's second, ... until n are taken.
    ranked["_turn"] = ranked.groupby("sector").cumcount()
    picked = ranked.sort_values(["_turn", "_key"]).head(n)
    return picked.drop(columns=["_key", "_turn"]).sort_values("ticker").reset_index(drop=True)


def load_csv(path: str) -> pd.DataFrame:
    """A custom universe: a CSV with a 'ticker' column (name, sector optional)."""
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        raise ValueError(f"{path} needs a 'ticker' column")
    df["ticker"] = df["ticker"].map(to_yahoo_symbol)
    for col in ("name", "sector"):
        if col not in df.columns:
            df[col] = ""
    return df[["ticker", "name", "sector"]].drop_duplicates("ticker").reset_index(drop=True)


def collect(universe_file: str) -> pd.DataFrame:
    df = load_csv(universe_file)
    df["source"] = universe_file
    return df
