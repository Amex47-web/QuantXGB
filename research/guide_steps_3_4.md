# Beginner's guide to Step 3 (verify the data) and Step 4 (make the research decisions)

This guide is written for someone doing a quantitative-finance project for the first time.
It tells you exactly what to open, what to look at, what to write down, and which
concepts you need to understand along the way.

**Time:** Step 3 takes about 1–2 days including learning. Step 4 takes about 2–4 days
including learning. Don't rush Step 4 — it is the part of the project that is genuinely
*yours*, and interviewers will ask about it.

**Where you write things:** `research/research_spec.md` (sections 1–3) and `configs/*.yaml`.

**Golden rule:** in Step 4 you decide *before* you see any model results. If you change
a decision after looking at results, you are fitting the research to the data — the
exact mistake this whole project is designed to prevent.

---

## Contents

- [Part A — Concepts you need before Step 3](#part-a--concepts-you-need-before-step-3)
- [Part B — Step 3: verify the data, step by step](#part-b--step-3-verify-the-data-step-by-step)
- [Part C — Concepts you need before Step 4](#part-c--concepts-you-need-before-step-4)
- [Part D — Step 4: make each decision](#part-d--step-4-make-each-decision)
- [Part E — How to freeze your decisions](#part-e--how-to-freeze-your-decisions)
- [Part F — What to read, in order](#part-f--what-to-read-in-order)
- [Part G — Glossary](#part-g--glossary)

---

## Part A — Concepts you need before Step 3

Read each box, then check you can answer its "test yourself" question without looking.

### A1. Price, return and total return

- **Price** — what one share trades for at the end of the day (the *close*).
- **Simple return** over one day: `r = P_today / P_yesterday − 1`. A move from 100 to 102 is +2%.
- **Log return**: `ln(P_today / P_yesterday)`. Almost equal to the simple return for small
  moves; convenient because log returns add up over time. The features use log returns for
  volatility; labels and the backtest use simple returns.
- **Compounding**: two days of +10% and −10% leave you at 0.99, not 1.00. Returns multiply.
- **Total return** = price change **plus** cash paid to you (dividends). A bond ETF might
  barely move in price for years but still pay 3–5% per year in income. Ignoring dividends
  would make bonds look terrible and stocks look worse than they are.
- In this project the **total-return index** `tr_index` starts at 1.0 and compounds the
  daily total return: `ret = (close + dividend) / previous close − 1`.

*Test yourself:* an ETF closes at 50, pays a 0.50 dividend the next day and closes at 49.80.
What was the total return? *(Answer: (49.80 + 0.50)/50 − 1 = +0.6%, although the price fell.)*

### A2. ETFs (exchange-traded funds)

- An ETF is a fund that holds a basket (stocks, bonds, gold…) and trades on an exchange like
  a single stock. SPY holds the 500 S&P 500 stocks; TLT holds long-term US Treasury bonds.
- **Sponsor** = the company running the fund. Your 20 ETFs come from four sponsors:
  - State Street / Select Sector SPDRs: SPY, XLF, XLK, XLE, XLV, XLU, XLP, GLD (gold trust)
  - BlackRock iShares: IWM, EFA, EEM, SHY, IEF, TLT, TIP, LQD, HYG
  - Invesco: QQQ, DBC
  - Vanguard: VNQ
- **NAV** (net asset value) = the value of what the fund holds, per share. The **market
  price** (what you trade at) is usually very close to NAV but not identical. Your data is
  *market prices*; sponsor websites often show *NAV*. Small differences are normal.
- **Distributions** — ETFs pass on income: stock ETFs pay quarterly dividends, bond ETFs
  usually monthly, GLD pays nothing (gold earns no income). Some funds also distribute
  *capital gains* (your data has none — normal for these ETFs).
- **Ex-dividend date (ex-date)** — buy on or after this date and you do *not* get the
  dividend, so the price drops by roughly the dividend amount at the open. The *pay date*
  (when cash arrives) is later and irrelevant for returns. **Always compare ex-dates.**

*Test yourself:* why does the price drop on the ex-date, and why does that not hurt the
investor? *(The investor receives the cash instead; total return is unchanged.)*

### A3. Corporate actions and "adjusted" prices

- **Split** — a 2-for-1 split doubles the share count and halves the price. Your wealth
  does not change. Without adjustment, the price series shows a fake −50% "crash".
- **Split-adjusted history** — data vendors divide all *earlier* prices by the split ratio
  so the series is continuous. Consequence: **old prices in your data are not the prices
  printed in newspapers at the time.** Example from your data: XLK on 2013-05-17 shows a
  close of 16.10, but on that day it actually traded near 32 — because XLK split 2-for-1 on
  2025-12-05 and Yahoo rescaled all earlier prices.
- **Dividend-adjusted ("Adj Close")** — vendors also shrink earlier prices to account for
  dividends. Yahoo's `Adj Close` = split *and* dividend adjusted. We keep it only as a
  cross-check; we build our own total return.
- **Spin-off** — a fund gives holders shares of a *new* fund. Vendors often record it as a
  "split" with an odd ratio. Your data has one: XLF on 2016-09-19 with ratio 1.231, when real
  estate was carved out of the Financials sector into the new fund XLRE.
- What Yahoo gives this project (verified in Stage 1): `Close` is **split-adjusted but not
  dividend-adjusted**; dividends are on the same split-adjusted basis.

*Test yourself:* if you look up XLK's 2013 price on the sponsor website and see ~32, is
your data wrong? *(No — your data is split-adjusted; divide the sponsor's figure by 2.)*

### A4. Timing: look-ahead bias, release dates, revisions, vintages

This is the most important idea in the whole project.

- **Look-ahead bias** — using information in a backtest that was not yet available on that
  date. It produces backtests that look brilliant and are worthless.
- **Release date vs. observation period** — the unemployment rate *for April 2020* was
  published on **8 May 2020**. On 30 April 2020 nobody knew it. So "April 2020" (the
  observation) is not the same as "known from 8 May 2020" (availability).
- **Revisions** — governments revise statistics later. April 2020 unemployment was first
  published as **14.7%**, later revised to 14.8%, back to 14.7%, 14.9%, and currently 14.8%
  (all five versions are in your data). A model trained on today's revised number would be
  using numbers nobody had in 2020.
- **Vintage** — one published version of a series on a given date. **ALFRED** (archive of
  FRED) stores every vintage. Your pipeline uses, on each date, only the vintage published
  by then.
- **`available_on`** in your data = the first trading day at whose close the value may be
  used. The current rule is "the trading day *after* publication" (conservative), e.g.
  April 2020 unemployment (published Fri 8 May) → usable from Mon 11 May.

*Test yourself:* why can't a model on 1 May 2020 use the April 2020 unemployment rate?

### A5. Survivorship and selection bias

- **Survivorship bias** — studying only things that still exist today. Funds that failed
  or closed are missing, so history looks better than it really was.
- Your 20 ETFs were all chosen *today*, knowing they survived and became big. That is a
  mild form of this bias. You can't fully remove it with free data; you **document it**
  (it's already in `research/limitations.md`) and don't make claims beyond your universe.

### A6. The macro data in your features (what each series means)

| Series | Plain meaning | Why it might matter for asset returns |
|---|---|---|
| DGS10, DGS2, DGS3MO | Yield (interest rate) on 10-year, 2-year, 3-month US government debt | Discount rate for all assets; bond prices fall when yields rise |
| T10Y2Y, T10Y3M | "Yield curve slope": long minus short yield | Negative slope ("inverted curve") has preceded US recessions |
| BAA10Y | Extra yield on risky corporate bonds vs. government bonds ("credit spread") | Widens when investors fear defaults — a risk-off signal |
| VIXCLS | VIX — expected 30-day S&P 500 volatility implied by option prices ("fear index") | High VIX = stressed markets |
| DFF | Effective federal funds rate (the Fed's policy rate) | Monetary policy stance |
| CPIAUCSL | Consumer price index (inflation) | Inflation hurts bonds; regimes differ with inflation |
| UNRATE | Unemployment rate | Business-cycle indicator |
| INDPRO | Industrial production | Real economic activity |
| NFCI | Chicago Fed financial conditions index (>0 tighter than average) | Funding stress |

- **Basis point (bp)** = 0.01%. A yield move from 4.00% to 4.25% is +25 bp.
- Bond prices move **opposite** to yields; long-term bonds (TLT) move much more than
  short-term (SHY). This is called **duration**.

### A7. Volatility, outliers and errors

- **Volatility (σ)** — the standard deviation of returns; how much an asset typically moves.
  SPY moves ~1% per day; SHY (short Treasuries) ~0.05%.
- **Fat tails** — financial returns have far more extreme days than a bell curve predicts.
  A "8σ day" would essentially never happen under a normal distribution, yet markets have
  several per decade.
- **Outlier ≠ error.** A huge move can be a real event (a crash, a policy shock) or a data
  error (a bad price print). Your job in Step 3 is to tell them apart with a second source
  and the news.

### Learning resources for Part A (pick one per topic)

- Investopedia articles on: *total return*, *ex-dividend date*, *stock split*,
  *spin-off*, *NAV*, *yield curve*, *credit spread*, *VIX*, *basis point*, *duration*.
- FRED/ALFRED help pages on "real-time periods" and "vintage dates"
  (fred.stlouisfed.org → Help → "ALFRED" / "Real-Time Periods").
- López de Prado, *Advances in Financial Machine Learning*, ch. 1–2 (data and biases).
- The **"Employment Situation"** news release archive on bls.gov — read one release to see
  how a statistic is published.

---

## Part B — Step 3: verify the data, step by step

**Goal:** be personally confident that the prices, dividends, splits and macro numbers in
your dataset are correct, and record the evidence. This is the PRD's Stage 1 exit criterion.

### B0. Setup (10 minutes)

1. Generate your worksheet (already generated once; re-run any time):
   ```bash
   uv run python scripts/data_spot_check.py          # → artifacts/reports/spot_check.md
   ```
2. Open side by side in VS Code:
   - `artifacts/reports/data_quality.md` — the automatic data-quality report
   - `artifacts/reports/spot_check.md` — your worksheet to fill in
   - `research/research_spec.md` §3 — where the final evidence goes
3. Have these websites ready:
   - **Yahoo Finance history**: `finance.yahoo.com/quote/SPY/history` (change the ticker).
     Shows `Close*` (split-adjusted — should equal your `close`) and `Adj Close**`.
   - **A second, independent source** — e.g. stooq.com, nasdaq.com historical quotes, or
     Google Finance. Check whether that source adjusts for dividends; if it does, compare
     **daily returns**, not price levels.
   - **Sponsor sites** (distributions, splits, inception dates): sectorspdrs.com (XL*),
     ssga.com (SPY), spdrgoldshares.com (GLD), ishares.com, invesco.com, investor.vanguard.com.
   - **ALFRED**: alfred.stlouisfed.org (macro vintages); **bls.gov** (original releases).

> Why two price sources? Your data comes from Yahoo. Comparing Yahoo with Yahoo only checks
> that the download worked. Comparing with an independent source checks that Yahoo is right.

### B1. Read the data-quality report (30 minutes)

The report says **PASS** (no hard failures). It lists 30 *flags* (needs a human look) and
12 *warnings* (informational). What each check means:

| Check | What it tests | Your result |
|---|---|---|
| duplicates, non_positive_price, ohlc_consistency, availability_sanity | impossible data (would be **fail**) | none ✅ |
| calendar_completeness | trading days with no price | none ✅ |
| adjustment_reconciliation | our total return vs Yahoo's Adj Close differ > 0.5% on a day | none ✅ (whole-history difference < 0.13% for every ETF) |
| outlier_return | daily move > 25% or > 8σ of the past year | 18 flags |
| stale_price | ≥ 3 identical closes in a row while volume > 0 | 12 flags |
| split_events | a split/spin-off occurred | 8 warnings |
| first_vintage | first ALFRED vintage of a revised macro series | 4 warnings |

### B2. Outlier flags — real events or errors? (1–2 hours)

For each flagged date: (1) find the news event, (2) confirm the return in a second source.

Most of your flags are famous market days. Use this table as a starting point, but **check
each one yourself** (search "<date> stock market" in a news archive):

| Date | Likely event | Flagged tickers |
|---|---|---|
| 2008-09-16 … 2008-09-30 | Lehman Brothers bankruptcy (15 Sep), AIG rescue, US House rejects bank bailout (29 Sep) | HYG, LQD |
| 2008-10-13 | Huge rally after coordinated government bank rescues | SPY, EFA, HYG, XLU, XLV |
| 2011-08-08 | First trading day after S&P downgraded the US credit rating | HYG |
| 2013-04-15 | Gold crash | GLD |
| 2018-02-05 | "Volmageddon" — volatility spike, S&P −4% | SPY, EFA |
| 2020-03-09 … 2020-03-20 | COVID crash + oil price war | many |
| 2022-02-10 | Hot inflation (CPI) release → short-term yields jumped | SHY (only −0.51%, but SHY is so calm this is > 8σ) |
| 2025-04-09 | Tariff-pause rally, S&P ≈ +9.5% | SPY, QQQ, XLK |

**Two items need extra care (good exercises):**

1. **SPY on 2008-10-13 shows +14.5%**, while the S&P 500 *index* rose about 11.6% that day.
   Look at your data around it: SPY closed **88.50** on 2008-10-10, but the index closed at
   899.22 (≈ 89.9 in SPY terms). Compare SPY's 2008-10-10 close in a second source.
   - If the second source also says ~88.5, it's real (ETF closing prices can differ from the
     index close on chaotic days) — mark it OK and write down why.
   - If the second source says ~89.9, Yahoo's price is wrong. Write it down and tell me;
     we decide together whether to correct it (with a documented manual override) or
     accept it as a known limitation. One bad day among ~125,000 rows changes little, but
     you should *know* about it.
   - Do the same for **EEM 2008-10-13 (+22.8%)** and **EEM 2008-10-08**, which shows a return
     of exactly 0.0% in the middle of the crisis (suspicious: a stale price?).
2. **ETF vs index:** whenever an ETF's daily return differs from its index's return by
   more than ~0.5%, investigate. It is either a data problem or a real price-vs-NAV gap.

Record each flag in the worksheet as *Real event (source)*, *Data error (source)* or
*Unclear*.

### B3. Stale-price flags (30 minutes)

A "stale price" is the same close several days in a row. It can be an error (vendor
didn't update) or real (the price genuinely didn't move).

- **SHY has 50 of these.** SHY holds 1–3-year Treasuries; it often moves less than one
  cent a day, and prices are quoted to the cent. Example from your data: 83.60 on 10, 11
  and 14 Feb 2011, with normal volume. That is very likely real. Check one or two SHY dates
  in a second source and, if they match, mark the SHY group as "real (low volatility)".
- For the others (DBC 2011-08-01, EFA, HYG 2008-09-11, IEF, QQQ 2012-08-28, TIP, XLE, XLF,
  XLP, XLV), look up the closes in a second source. A *real* run of identical closes in a
  volatile ETF like QQQ is unusual — those deserve a look.

### B4. Price spot-check (1 hour)

Section 1 of your worksheet lists 10 random days. For each:

1. Open the Yahoo history page for the ticker; set the date range around the date.
2. Compare `Close*` with your `close`. They should match to the cent (it's the same source).
3. Compare with your second source. Tolerances:
   - Price level: within about ±0.02, **if** the source uses the same split adjustment.
     If it's off by a clean factor (×2, ×3, ×1.231) — that's split adjustment, not an error.
   - Volume: sources disagree by 5–20% (some count only one exchange). Ignore volume
     differences unless they are 10× off.
4. Watch out for **XLK 2013-05-17 (16.10)**, **XLE 2008-05-30** and **XLU 2020-08-07** —
   all from before the 2025 splits, so their "real" historical prices were about 2× higher.

### B5. Splits and spin-offs (45 minutes)

Section 2 of the worksheet. For each event, confirm on the sponsor's site or in news that
it happened on that date with that ratio, and confirm your `ret` that day is a normal-sized
number (no ±50% jump). In your data none of them jumps — the largest is EEM −3.7% on
2008-07-24, a normal day for emerging markets in July 2008.

| Ticker | Date | Ratio | What to confirm |
|---|---|---|---|
| QQQ | 2000-03-20 | 2:1 | Invesco split announcement |
| EEM, EFA | 2005-06-09 | 3:1 | iShares split |
| IWM | 2005-06-09 | 2:1 | iShares split |
| EEM | 2008-07-24 | 3:1 | iShares split |
| XLF | 2016-09-19 | 1.231 | **Not a split** — spin-off of XLRE when real estate left the Financials sector. Confirm on sectorspdrs.com/news. Our return that day (+0.64%) equals Yahoo's adjusted return, so the value of the XLRE shares was preserved. |
| XLK, XLE, XLU | 2025-12-05 | 2:1 | Sector SPDR split announcement |

### B6. Dividends (45 minutes)

Section 3 of the worksheet lists the latest dividend for SPY, TLT, VNQ and HYG.

1. Go to each sponsor page → "Distributions" (or "Dividends") tab.
2. Compare the **ex-date** and the **amount per share**.
3. Also pick one *old* dividend (e.g. 2012) for one ETF. Remember Yahoo's old dividends are
   split-adjusted too, so XLK's pre-2025 dividends will be half the sponsor's figure.
4. Confirm that GLD has no dividends (correct — gold pays no income).

### B7. Macro vintages (1 hour)

Section 5 of the worksheet. For each series:

1. Open alfred.stlouisfed.org and search the series id (e.g. `UNRATE`).
2. Choose the vintage date shown in `realtime_start` (ALFRED lets you pick "vintage dates").
3. Check the value for the observation month matches.
4. For the **first** vintage, also check the original press release (e.g. the BLS
   "Employment Situation" of 8 May 2020 for April 2020 unemployment: 14.7%).
5. Check `available_on` makes sense: it should be the **next trading day** after the
   release date (that's the rule in `configs/data.yaml → availability`).

Also understand the four `first_vintage` warnings:
- CPI, UNRATE and INDPRO vintages start in early 1990 — fine, long before your 2008 start.
- **NFCI vintages start on 2011-05-25.** Before then, a truthful pipeline has no NFCI value,
  so the feature is empty for 2008 → mid-2011 (about 19% of the development period).
  You'll decide in Step 4 (decision D11) whether to keep it.

### B8. Inception dates (15 minutes)

The DQ summary lists the first bar per ticker. Compare each with the fund's inception date on
the sponsor site. Yahoo may start a few days after the official launch (e.g. EFA's first bar
is 2001-08-27). If an inception date in `configs/data.yaml → approx_inception` is wrong, fix
it — it's informational only and doesn't affect results.

### B9. (Optional, recommended) Hand-check three features

This is the PRD's Stage 2 exit criterion, and it makes Step 4 much easier to reason about.

```bash
uv run python -c "
import polars as pl, glob
d = sorted(glob.glob('data/features/*/dataset.parquet'))[-1]
ds = pl.read_parquet(d)
print(ds.filter((pl.col('ticker')=='SPY') & (pl.col('date')==pl.date(2019,6,28))).select('date','ticker','ret_20','mom_12_1','vol_60').to_dicts())"
```
Then compute `ret_20` yourself: take SPY's total-return index on 2019-06-28 and 20 trading
days earlier from `data/curated/prices.parquet` (or Yahoo's Adj Close) and divide. Formulas
are in `research/feature_dictionary.md`.

### B10. Record and finish Step 3

1. Copy the key findings into `research/research_spec.md` §3 (the table is already there):
   date checked, item, source, result. Be specific: "SPY 2008-10-10 close: Yahoo 88.50,
   stooq 88.50 → OK".
2. **Definition of done:**
   - every flag classified (real / error / unclear)
   - 10 prices, 3+ dividends, all splits, 4 macro vintages checked against independent sources
   - any data error written down, and discussed with me if it needs a fix
3. If you found an error, *do not edit the parquet files by hand*. Tell me; we'll add a
   documented correction step so the fix is reproducible.

---

## Part C — Concepts you need before Step 4

### C1. Hypothesis, null hypothesis, kill criteria

- A **hypothesis** is a testable claim: "XGBoost ranking of these ETFs predicts which will
  do better over the next 20 days, better than simple momentum does."
- The **null hypothesis** is "there is no such effect". You only claim success if the data
  makes the null very unlikely.
- **Kill criteria** are the results that would make you *reject your own idea*, written down
  *before* you run anything. Example: "If XGBoost's out-of-sample rank IC is not higher than
  momentum's, or its 95% confidence interval includes zero, H1 is rejected."
- Why beforehand? If you decide after seeing results, you can always find a story that makes
  the result look good. This is called **HARKing** (hypothesising after results are known).

### C2. Momentum — the core idea being tested

- **Time-series momentum** — an asset that went up over the past months tends to keep going
  up (and down keeps going down) for a while.
- **Cross-sectional momentum** — among a group of assets, the recent winners tend to keep
  outperforming the recent losers.
- **12-1 momentum** — return over the last 12 months, skipping the most recent month
  (because very short-term returns tend to reverse). This is your `momentum` baseline.
- The project asks: *can XGBoost, using momentum plus volatility, trend, macro and regime
  information, rank assets better than plain momentum?*
- Read: Moskowitz, Ooi & Pedersen (2012) "Time Series Momentum"; Asness, Moskowitz &
  Pedersen (2013) "Value and Momentum Everywhere" (both free on AQR's website / SSRN).

### C3. Ranking vs predicting returns

- The XGBoost ranker doesn't predict "SPY will return +2%". It predicts an **ordering**:
  "SPY will do better than TLT, which will do better than GLD…" on each date.
- The **target** is the asset's 20-day return **minus the average of all assets** that day
  (the *excess* return), turned into grades 0–4 (bottom fifth … top fifth).
- Why relative? Predicting whether the whole market goes up is extremely hard; predicting
  which assets do *relatively* better is a more realistic goal and is what a portfolio needs.

### C4. Horizon, signal-to-noise and overlapping labels

- **Horizon (h)** — how far ahead you predict (20 trading days ≈ 1 month).
- Short horizons (5 days) are dominated by noise; longer horizons let slow signals like
  momentum show through, but give fewer independent observations.
- You make a prediction every week with a 20-day horizon, so consecutive labels **overlap**
  (each covers ~4 weeks). Overlapping labels are not independent, which is why the
  statistics use Newey–West corrections and why training data must be *purged*.

### C5. Rebalancing, turnover and transaction costs

- **Rebalancing** — trading to bring the portfolio to new target weights.
- **Turnover** — how much you trade: moving 10% of the portfolio from A to B is 20% turnover
  on a "sum of all buys and sells" basis (that's what the code measures).
- **Transaction costs** — the bid–ask spread, commissions and market impact. Expressed in
  basis points per unit traded. For big ETFs like SPY the real spread is ~0.1–1 bp; for
  smaller ones a few bp. The project uses 5/10/20 bp as deliberately pessimistic **stress
  scenarios**.
- A strategy that trades a lot can look good before costs and lose after costs. That's why
  every result is shown at three cost levels.

### C6. Train / validation / test, walk-forward, purging, embargo, holdout

- **Training data** — what the model learns from. **Test data** — data it has never seen,
  used to measure performance.
- **Walk-forward** — train on 2008–2013, test on the next 6 months; then train on 2008–mid
  2013, test on the next 6 months; and so on. Always predicting the *future* from the *past*,
  like real life.
- **Purging** — if a training example's 20-day label window overlaps the test period, it is
  removed (otherwise the model indirectly sees test-period prices).
- **Embargo** — an extra gap of a few days between training and testing, for safety.
- **Holdout** — a final period (Nov 2024 – Oct 2026) that is **never used** until the very
  end, and only once. It is your honest final exam.
- Read: López de Prado, *Advances in Financial ML*, ch. 7 (cross-validation in finance).

### C7. Risk and performance measures

- **Annualised volatility** = daily σ × √252 (252 trading days per year).
- **Sharpe ratio** = (return − risk-free rate) / volatility, annualised. Roughly: return per
  unit of risk. Long-run stock market ≈ 0.3–0.5; a sustained 1.0+ out of sample is rare.
- **Sortino** — like Sharpe but only penalises downside volatility.
- **Maximum drawdown** — the worst peak-to-trough fall (e.g. −34% for stocks in March 2020).
- **CAGR** — compound annual growth rate.
- **Information ratio** — Sharpe of your returns *minus a benchmark's* returns.
- **Correlation / diversification** — assets that don't move together reduce portfolio risk.
  Stocks and Treasuries often move in opposite directions in crises (not in 2022!).

### C8. Portfolio construction

- **Weights** — the fraction of money in each asset (sum to 1 = fully invested).
- **Long-only** — you only buy, never short-sell (no negative weights). Simpler and realistic
  for a first project.
- **Mean-variance optimisation (Markowitz)** — choose weights to maximise
  `expected return − λ × variance`. **λ (risk aversion)** controls how much you dislike risk.
- **Covariance matrix (Σ)** — how assets move together. Estimated from past returns; noisy,
  so the project "shrinks" it towards a simpler structure (**Ledoit–Wolf shrinkage**).
- **CVaR (conditional value at risk)** — the average loss in the worst 5% of outcomes. A CVaR
  optimiser targets tail risk instead of variance.
- **Constraints** — maximum weight per asset (e.g. 25%), maximum per asset class (e.g. 50% in
  all equities), maximum turnover per rebalance.

### C9. Measuring a signal: IC and friends

- **Rank IC (information coefficient)** — on each date, the correlation between the model's
  ranking and the actual ranking of returns. +1 = perfect, 0 = useless, −1 = perfectly wrong.
  In real markets an average IC of **0.02–0.05 is already meaningful**; 0.10 is excellent.
  Don't expect the 0.4 you saw in the synthetic demo.
- **ICIR** — mean IC / standard deviation of IC: how *consistent* the signal is.
- **t-statistic / confidence interval** — is the average IC distinguishable from 0?
  If the 95% interval includes 0, you can't claim a signal.
- **Deflated Sharpe Ratio (DSR)** — corrects a Sharpe ratio for how many strategies you
  tried. The more you try, the higher the bar. ≥ 0.95 is a common threshold.
- **PBO (probability of backtest overfitting)** — the chance that your "best" strategy in
  backtests is actually below average out of sample. Lower is better; > 0.5 is a red flag.

### C10. Regimes

- A **regime** is a market state: calm uptrend, volatile sell-off, etc. The project uses
  simple rules (VIX high or not × market above its 200-day average or not) and a Hidden
  Markov Model (HMM) that infers 2 hidden states from market returns and volatility.
- Question H3 asks whether the model works better in some regimes than others.

### Learning resources for Part C

- AQR papers above (momentum).
- Grinold & Kahn, *Active Portfolio Management*, ch. 6 (IC, "fundamental law") — or any
  online summary of "information coefficient" and "fundamental law of active management".
- Robert Carver, *Systematic Trading* — very readable on costs, turnover and position sizing.
- López de Prado, *Advances in Financial ML*, ch. 7, 11, 14 (CV, backtest overfitting, DSR).
- Bailey, Borwein, López de Prado & Zhu, "The Probability of Backtest Overfitting" (SSRN).
- MIT OpenCourseWare 18.S096 "Topics in Mathematics with Applications in Finance" — portfolio
  theory and regression lectures (free videos).

---

## Part D — Step 4: make each decision

For every decision card below:
1. read **what it controls** and the **options**;
2. write your choice and *one or two sentences of reasoning* in the table in
   `research/research_spec.md` §2;
3. edit the config value if you changed it.

The **beginner-friendly default** column is a sensible starting point, not an instruction.
Keeping a default is a valid decision — but you must be able to explain why.

### D1. Hypotheses and kill criteria (research_spec.md §1) — most important

Write these in your own words. Templates you can adapt:

- **H1 (alpha ranking):** "Using only information available at each weekly decision date,
  an XGBoost ranker with momentum, volatility, trend, liquidity, risk, cross-asset, macro and
  regime features ranks the 20 ETFs' next-20-day excess returns better than 12-1 momentum."
  - *Kill:* XGBoost mean out-of-sample rank IC ≤ momentum's, **or** the 95% CI of XGBoost's IC
    includes 0.
  - *Economic kill:* the optimised XGBoost portfolio's Sharpe at **10 bp** costs is not higher
    than equal weight's, or its active Deflated Sharpe < 0.95.
- **H2 (risk model):** "XGBoost quantile forecasts are better calibrated than unconditional
  historical quantiles."
  - *Kill:* pinball loss not lower than the baseline's, or 5–95% interval coverage outside
    85–95%.
- **H3 (regimes):** "Signal quality differs between high- and normal-volatility regimes."
  - *Kill:* IC difference between regimes smaller than its uncertainty (CIs overlap heavily).

Also write: **why** you think H1 could be true (momentum literature, macro conditions change
which assets lead) and **why it might fail** (only 20 assets, noisy 20-day returns, costs).

### D2. Universe — `configs/data.yaml → universe`

- **Controls:** which assets are ranked.
- **Options:** keep the 20; remove some; add some.
- **Trade-offs:** more assets = more ranking information per date, but newer ETFs shorten
  history (the panel is only complete from 2008-04, limited by HYG). Removing an asset because
  you *know* it did badly is look-ahead bias.
- **Beginner default:** keep the 20. Write down: "chosen ex ante for liquidity and
  asset-class coverage; survivorship bias acknowledged."
- **If you change it:** the feature build and every later step change. Decide now, not later.

### D3. Prediction horizon — `configs/labels.yaml → horizon`

- **Options:** 20 (≈ 1 month) or 5 (≈ 1 week).
- **Trade-offs:** 20 days suits slow momentum signals and allows monthly rebalancing (lower
  costs); 5 days is noisier and needs frequent trading.
- **Beginner default:** 20, with 5 as a later comparison experiment.

### D4. Signal frequency and rebalancing — `labels.yaml → signal_frequency`, `backtest.yaml → timing.rebalance_every_n_signals`

- **Controls:** you predict every week (signal), but trade only every n-th signal.
- **Trade-offs:** rebalancing every week → more responsive, more costs; every 4 weeks matches
  the 20-day horizon.
- **Beginner default:** weekly signals, rebalance every 4 signals.

### D5. Execution — `backtest.yaml → timing.execution_delay_sessions`

- **Controls:** you decide using Friday's close; you trade at the close of the *next* day.
- **Options:** delay 1 (default) or 2 (more conservative). Delay 0 is forbidden by the code
  (that would be trading at a price you only learn after the close).
- **Beginner default:** 1. It is realistic for daily data: you compute after the close and
  trade the next day at the close (closing auction).

### D6. Development period and holdout — `backtest.yaml → splits`

- **Controls:** which years are used for building/testing (development) and which are locked
  away for the final exam (holdout).
- Current: warm-up to 2008-03, development 2008-04 → 2024-09, a one-month gap, holdout
  2024-11 → 2026-10 (2 years).
- **Trade-offs:** a longer holdout is a more convincing final exam but leaves less data for
  development. Two years ≈ 100 weekly decisions ≈ 25 rebalances — enough to see if the edge
  survives, not enough to prove it statistically on its own.
- **Important honesty check:** you have probably already *seen* how markets behaved in
  2024–2026 (news, charts). That's unavoidable; the rule is just that **no model or setting
  choice may be based on holdout results**.
- **Beginner default:** keep as is.

### D7. Validation settings — `configs/validation.yaml`

- `min_train_years: 5` → first test block starts 2013-04. More years = more stable first model
  but fewer test periods.
- `test_months: 6` → ~23 walk-forward test blocks.
- `embargo_sessions: 5` → one extra week of gap after purging.
- **Beginner default:** keep all three.

### D8. Transaction costs — `backtest.yaml → costs_bps`, `base_cost_bps`

- **Controls:** the cost charged per unit traded (one-way) in each scenario; `base_cost_bps`
  is the scenario used for headline comparisons and the overfitting statistics.
- **Beginner default:** keep 5/10/20 with base 10. Write down: "these are stress
  assumptions; real spreads for these ETFs are mostly 1–5 bp."

### D9. Portfolio constraints — `backtest.yaml → constraints`

- `w_max: 0.25` — no single ETF above 25%. With 20 assets, at least 4 holdings.
- `asset_class_max: 0.50` — no more than 50% in any one class (e.g. all `equity_sector`
  funds together). Asset classes are in `data.yaml`.
- `turnover_max: 0.50` — at most 50% turnover per rebalance (not applied to the first trade).
- `long_only: true`.
- **Trade-offs:** tighter limits = more diversified, less "pure" signal; looser = more
  concentrated, riskier, more dependent on the model being right.
- **Beginner default:** keep. Note that "equity" is split into three classes here
  (`equity_us`, `equity_intl`, `equity_sector`), so total equity can exceed 50% — decide if
  that's what you want.

### D10. Optimiser — `backtest.yaml → optimizer`, `expected_returns`

- `type: mean_variance` (or `cvar`). Mean-variance is the standard first choice; CVaR is an
  extension experiment.
- `covariance: ledoit_wolf` over 252 days (1 year).
- `risk_aversion: 5.0` (λ) and `turnover_penalty: 0.001` (γ).
- `expected_returns.ic_min_history: 26` — the model's expected returns stay at zero until 26
  weeks of its own out-of-sample track record exist (so a model with no proven skill can't
  take big bets).
- **Beginner default:** keep all; run CVaR later as a pre-registered comparison.

### D11. Macro settings — `data.yaml → availability`, `features.yaml → macro`

- **Release lag** `revised_macro_lag_sessions: 1` — macro data becomes usable the trading day
  after release. 0 would be "same-day close" (releases are at 8:30 am, so defensible); 1 is
  safer. **Beginner default: 1.**
- **NFCI** — empty before mid-2011 (see B7). Options:
  - keep it (XGBoost handles missing values, but the feature only exists in later folds), or
  - remove the `nfci` line from `features.yaml → macro` for a cleaner comparison.
  **Beginner default:** remove it from the main run (simpler to explain), and test it later as
  a separate pre-registered experiment if you're curious. Either is fine — just write down why.

### D12. Hyperparameter tuning — `model.yaml → tuning.enabled`

- Off by default (uses fixed, conservative settings: shallow trees, strong regularisation).
- Turning it on runs 40 Optuna trials per fold — more chances to overfit, and more trials
  logged.
- **Beginner default:** keep **off** for the first runs; turn on later as a specific experiment.

### D13. Regimes — `model.yaml → regime`

- `high_vol_quantile: 0.80` — "high volatility" means VIX above its 80th percentile in the
  training window.
- HMM with `n_states: 2`.
- **Beginner default:** keep. Two states (calm / stressed) are easy to interpret.

### D14. Risk-free rate — `backtest.yaml → risk_free_series: DGS3MO`

- Used for Sharpe ratios and for the return on uninvested cash. The 3-month Treasury yield is
  the standard choice. **Keep.**

### D15. Things *not* to change now

- **Feature lookbacks** in `features.yaml` (5, 10, 20, 60, 120, 252 days…). They are standard
  choices from the literature. Changing them after you see results is a classic overfitting
  path. If you want to explore them, do it later as explicit ablation experiments.
- **Model parameters** in `model.yaml → ranker.params`.

---

## Part E — How to freeze your decisions

Once every row of the decision table in `research_spec.md` §2 is filled:

1. Edit the configs to match your decisions.
2. In **each** of the six files (`data.yaml`, `features.yaml`, `labels.yaml`, `model.yaml`,
   `validation.yaml`, `backtest.yaml`) change the first line:
   ```yaml
   status: frozen
   ```
3. Rebuild features if you changed anything in data/features/labels configs:
   ```bash
   make features
   ```
4. Add a line to PRD §18.2 "Decision log" (date, decision, rationale).
5. Commit:
   ```bash
   git add configs research PRD.md
   git commit -m "Freeze research specification (Stage 0)"
   git push
   ```

You can still *train* before freezing — `quantxgb train` just labels unfrozen runs
"exploratory". But the final holdout refuses to run until everything is frozen. If you later
need to change a frozen decision, write the reason in the decision log first; never change
it silently.

---

## Part F — What to read, in order

| When | Read | Unlocks |
|---|---|---|
| Before Step 3 | Investopedia: total return, ex-dividend date, stock split, spin-off, NAV, ETF | B2–B6 |
| Before Step 3 | ALFRED help: real-time periods / vintages; one BLS Employment Situation release | B7 |
| Before Step 4 | Moskowitz, Ooi & Pedersen — *Time Series Momentum*; Asness et al. — *Value and Momentum Everywhere* | D1, D2 |
| Before Step 4 | López de Prado, *Advances in Financial ML*, ch. 7 | D6, D7 |
| Before Step 4 | Grinold & Kahn ch. 6, or summaries of "information coefficient" and "fundamental law of active management" | D1 kill criteria |
| Before Step 4 | Carver, *Systematic Trading* — chapters on costs and position sizing | D4, D8, D9 |
| Before Step 5 | Bailey et al. — *The Probability of Backtest Overfitting*; Bailey & López de Prado — *The Deflated Sharpe Ratio* | reading your results |
| Anytime | `research/methodology.md` and `research/feature_dictionary.md` in this repo | the whole project |

Tip: after each reading, write 3–5 lines in `research/literature_review.md` in your own
words. That table becomes your interview preparation.

---

## Part G — Glossary

| Term | Meaning |
|---|---|
| Adjusted close | Historical price rescaled for splits (and possibly dividends) so the series is continuous |
| Alpha | Return not explained by simply holding the market |
| ALFRED | Archive of every published version (vintage) of FRED data |
| Basis point (bp) | 0.01% |
| Benchmark | What you compare against (here: equal weight, 60/40, SPY, momentum) |
| CAGR | Compound annual growth rate |
| Covariance matrix | Table of how every pair of assets moves together |
| CVaR | Average loss in the worst X% of outcomes |
| Drawdown | Fall from a previous peak |
| Duration | Sensitivity of a bond's price to interest-rate changes |
| Embargo | Extra gap between training and test data |
| Ex-dividend date | First day a buyer no longer receives the dividend |
| Excess return | Asset return minus the cross-sectional average (here) |
| Holdout | Final, untouched test period used once |
| IC | Correlation between predicted and actual ranking |
| Look-ahead bias | Using information not available at the time |
| NAV | Value of a fund's holdings per share |
| Overfitting | Fitting noise in historical data that won't repeat |
| Purging | Removing training rows whose labels overlap the test period |
| Rebalance | Trade back to target weights |
| Regime | A persistent market state (calm, stressed, …) |
| Sharpe ratio | Excess return per unit of volatility |
| Survivorship bias | Studying only what survived |
| Turnover | How much of the portfolio is traded |
| Vintage | One published version of a statistic |
| Volatility | Standard deviation of returns |
| Walk-forward | Repeatedly train on the past, test on the next period |
| Yield curve | Interest rates across maturities; "inverted" = short rates above long rates |
