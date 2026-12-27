# Known limitations

Technical limitations known from the implementation. The owner should extend this with
findings from data verification and experiments.

## Data and licensing
- **yfinance is unofficial**; Yahoo data is for personal research use. Downloaded data must
  not be redistributed, so it is git-ignored and every user downloads their own.
- Yahoo can **silently revise history**. Raw snapshots are immutable and dated, so a
  revision shows up as a difference between snapshots, but the code does not diff them
  automatically.
- Yahoo provides no truly unadjusted close: `Close` is split-adjusted. Distributions are
  assumed to be on the same split-adjusted basis (verify on real split events).
- **FRED attribution** is required; some FRED series carry third-party copyright. Series
  `notes` are saved to `data/raw/fred/series_metadata.json` for review.
- Non-revised FRED series (yields, VIX, spreads) are assumed never to be revised; only the
  latest values are downloaded for them.
- ALFRED vintages begin at different dates per series. Observations published before the
  first vintage become "available" only from that first vintage (see the DQ report).

## Universe and bias
- Static 20-ETF universe chosen with hindsight: all of these funds survived, so some
  **survivorship / selection bias** remains. Results do not generalise to "the market".
- Unbalanced panel: assets enter after 252 sessions of history, so early cross-sections are
  smaller (HYG limits the full universe to ~2008-04 onwards).

## Methodology
- Costs are fixed one-way bps on traded notional (5/10/20). Daily OHLCV cannot support a
  spread or market-impact model.
- Execution at the close of t+1 assumes the closing price can be achieved.
- Cash earns DGS3MO (PIT) when available, otherwise 0.
- Grinold μ uses IC̄ from past OOS predictions; with fewer than 26 realised dates μ = 0
  and the optimiser only minimises risk + turnover.
- HMM states are ordered by mean volatility; giving them economic labels is an
  interpretation.
- Market-wide (macro / regime) features are constant within a ranking group and can only
  act through interactions with asset-level features.
- PBO is computed across the strategies of one run (models and baselines), not across
  every configuration ever tried; DSR uses the full trial log.
- SHAP values explain the ranking score (ordinal units) and are not causal.
- **Docker image build not verified** in the development environment (daemon not running).

## Findings from the 2026-12-27 pre-training audit
Fixed before training: look-ahead shorter than a week was invisible to the leakage tests;
freezing a config invalidated every build and run; monthly macro transforms spanned 13 months
across the unpublished October 2025 CPI/UNRATE; seven wrong Yahoo dividends; stale feature builds
were accepted; the holdout lock was written only after results were on disk.

Still open, before training (owner decisions, see `hypothesis_proposal.md` section 7):
- FRED daily series are posted after the close of the session on which they are marked usable, so a
  one-session lag assumes the decision is made that evening. BAA10Y can be later around holidays.
- NFCI is null for the first 19% of development rows (no vintage before 2011-05-25).
- `rank:ndcg` with its default gain favours volatile assets even without a signal.
- Early stopping on `ndcg@5` is noisy and can select only a few trees, giving tied scores. Trees per
  fold and distinct scores per date are reported.

Still open, before relying on the backtest:
- A second backtest of the same run overwrites the first, and only one optimiser runs per config, so
  the portfolio half of H2 (CVaR vs mean-variance) cannot be tested yet.
- With λ = 5 the optimiser stays close to minimum variance. A zero-forecast control portfolio is
  needed to separate signal from the low-volatility tilt.
- No confidence interval exists for portfolio differences against `opt_momentum`.
- PBO pools static baselines with models and uses raw returns; DSR barely deflates when trials are
  near-identical. Treat both as weak diagnostics.
- Only one of the four possible weekly rebalance offsets is run.
- Reported turnover is two-way (buys plus sells), while the PRD says one-way.
- Top-k hit rate and quantile spread break tied scores by ticker order.

Minor:
- The HMM is fitted on data that includes the inner early-stopping slice (never the test block).
- Ledoit-Wolf shrinkage overstates the volatility of very low-volatility assets such as SHY.
- VIXCLS has observations on some NYSE holidays, so its 252-observation window is slightly short.
- The last bar of a fresh Yahoo snapshot can have non-final volume.
- The 2026-10-30 holdout date has no label until prices through 2026-12-01 are ingested.
- EEM's 2008-10-28 close and a possible extra QQQ dividend on 2011-12-27 conflict between vendors.
