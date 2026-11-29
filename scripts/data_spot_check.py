"""Print a data-verification worksheet for the owner (read-only; changes nothing).

    uv run python scripts/data_spot_check.py            # writes artifacts/reports/spot_check.md
    uv run python scripts/data_spot_check.py --seed 7   # a different random sample

Every row has an empty "Source value" column: look the item up in an independent source
(see research/guide_steps_3_4.md) and fill it in by hand.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
PRICES = ROOT / "data" / "curated" / "prices.parquet"
MACRO = ROOT / "data" / "curated" / "macro_pit.parquet"
OUT = ROOT / "artifacts" / "reports" / "spot_check.md"

MACRO_CHECKS = [
    ("UNRATE", dt.date(2020, 4, 1), "Unemployment rate, April 2020 (BLS 'Employment Situation')"),
    ("CPIAUCSL", dt.date(2020, 1, 1), "CPI level, January 2020 (BLS CPI release)"),
    ("INDPRO", dt.date(2020, 3, 1), "Industrial production, March 2020 (Fed G.17 release)"),
    ("UNRATE", dt.date(2008, 10, 1), "Unemployment rate, October 2008"),
]


def table(df: pl.DataFrame, extra: list[str]) -> list[str]:
    cols = df.columns + extra
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells + [" "] * len(extra)) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    p = pl.read_parquet(PRICES)
    bars = p.filter(pl.col("close").is_not_null())
    out = [
        "# Data spot-check worksheet",
        "",
        f"Generated {dt.date.today()} · seed {args.seed}. Fill the empty columns by hand.",
        "Prices are Yahoo's split-adjusted values (see the guide before comparing).",
        "",
        "## 1. Random price bars",
        "",
    ]
    sample = (
        bars.filter(pl.col("date") >= dt.date(2008, 1, 1))
        .sample(10, seed=args.seed)
        .sort("ticker", "date")
        .select("ticker", "date", "open", "high", "low", "close", "volume")
    )
    out += table(sample, ["Source close", "Match? (Y/N + note)"])

    out += ["", "## 2. Split / spin-off events (check there is no price jump)", ""]
    splits = p.filter(pl.col("splits") > 0).select("ticker", "date", "splits", "close", "ret")
    out += table(splits, ["What happened (source)", "OK?"])

    out += ["", "## 3. Recent distributions (dividends)", ""]
    divs = (
        p.filter(pl.col("dividends") > 0)
        .sort("date")
        .group_by("ticker", maintain_order=True)
        .tail(1)
        .filter(pl.col("ticker").is_in(["SPY", "TLT", "HYG", "VNQ", "GLD"]))
        .select("ticker", "date", "dividends", "close")
    )
    out += table(divs, ["Sponsor ex-date", "Sponsor amount", "Match?"])
    out += [
        "",
        f"Total dividend events: {p.filter(pl.col('dividends') > 0).height}; "
        f"capital-gain events: {p.filter(pl.col('capital_gains') > 0).height}. "
        "GLD should have none (it holds gold, which pays no income).",
    ]

    out += ["", "## 4. Largest daily moves (outlier flags)", ""]
    big = (
        bars.filter(pl.col("ret").abs() > 0.07)
        .sort(pl.col("ret").abs(), descending=True)
        .head(15)
        .select("ticker", "date", "ret")
    )
    out += table(big, ["Real event? (news)", "Source return"])

    if MACRO.exists():
        m = pl.read_parquet(MACRO)
        out += ["", "## 5. Macro vintages (ALFRED)", ""]
        for sid, obs, label in MACRO_CHECKS:
            v = (
                m.filter((pl.col("series_id") == sid) & (pl.col("observed_on") == obs))
                .sort("realtime_start")
                .select("realtime_start", "value", "available_on")
            )
            out += [f"### {sid} — {label}", ""]
            out += table(v, ["ALFRED value", "Match?"])
            out.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"worksheet written → {OUT}")


if __name__ == "__main__":
    main()
