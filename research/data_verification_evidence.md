# Data verification evidence (agent-collected)

Collected on 2026-12-27 by an automated audit of the 2026-11-28 snapshot. It supports, but does not
replace, the owner's own checks in `research_spec.md` section 3. Entries marked CONFIRMED were compared
with the cited source; where an entry says so, that source was a search excerpt or a second vendor.

## Checked

- SPLIT XLK/XLE/XLU 2025-12-05 2:1: CONFIRMED. https://www.businesswire.com/news/home/20251120957218/en (post-split trading from 2025-12-05), and SSGA NAV history halves that day (XLK 291.04 to 146.62, XLE 92.23 to 45.93, XLU 87.41 to 43.29). Curated returns +0.73%, -0.41%, -0.94% show no jump. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xlk.xlsx (also -xle, -xlu)
- SPLIT XLF 2016-09-19 factor 1.231: CONFIRMED as the XLRE in-kind distribution, not a split. 0.139146 XLRE per share (https://infomemo.theocc.com/infomemos?number=39722), worth $4.44356 (https://www.marketscreener.com/quote/stock/STATE-STREET-CORPORATION-14499/news/State-Street-Global-Advisors-Announces-Dividend-Distributions-Resulting-From-Modifications-to-The-23076667). Implied factor 23.62/(23.62-4.44356)=1.2317. Curated ret +0.64% vs +0.57% using the sponsor value, about 7bp apart.
- SPLIT EEM 2008-07-24 3:1: CONFIRMED. https://www.cmegroup.com/tools-information/lookups/advisories/clearing/Chadv08-158.html. No price jump.
- SPLIT IWM 2:1, EFA 3:1, EEM 3:1 on 2005-06-09: date CONFIRMED by https://www.financial-planning.com/news/barclays-plans-ishares-split; ratios CONFIRMED from secondary sources only (https://www.digrin.com/stocks/detail/EFA/stock_split, also EEM and IWM pages; https://www.stocksplithistory.com/?symbol=IWM), read as search excerpts. No price jump.
- SPLIT QQQ 2000-03-20 2:1: CONFIRMED from a search excerpt of the Nasdaq release. https://mondovisione.com/news/nasdaq100-index-tracking-stock-sm-tops-10-billion-in-assets-and-effects-stock-sp-2011124
- PRICE BAR XLE 2008-05-30 close 43.000: CONFIRMED vs SSGA NAV 86.115/2=43.06. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xle.xlsx
- PRICE BAR XLF 2024-06-06 close 41.29: CONFIRMED vs SSGA NAV 41.302. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xlf.xlsx
- PRICE BAR XLK 2013-05-17 close 16.10: CONFIRMED vs SSGA NAV 32.203/2=16.10. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xlk.xlsx
- PRICE BAR XLU 2020-08-07 close 30.745: CONFIRMED vs SSGA NAV 61.493/2=30.75. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xlu.xlsx
- PRICE BAR XLV 2020-10-12 close 109.10: CONFIRMED vs SSGA NAV 109.079. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xlv.xlsx
- PRICE BAR EFA 2017-07-31: CONFIRMED on OHLC proportions and volume (20,998,840 vs 20,998,800); the source is dividend-adjusted (close 50.86), so the 66.93 level itself was not checked. https://www.statmuse.com/money/ask/efa-closing-price-july-31-2017
- PRICE BAR HYG 2010-11-30: CONFIRMED on OHLC proportions, volume (1,459,205 vs 1,459,300) and daily change (+0.2%); source is dividend-adjusted. https://www.statmuse.com/money/ask/hyg-closing-price-november-30-2010
- PRICE BAR IWM 2015-02-09: CONFIRMED on OHLC proportions, volume (32,367,850 vs 32,367,900) and daily change (-0.8%); source is dividend-adjusted. https://www.statmuse.com/money/ask/iwm-closing-price-february-9-2015
- PRICE BAR TLT 2009-12-04: CONFIRMED on OHLC proportions, volume (6,108,059 vs 6,108,100) and daily change (-1.1%); source is dividend-adjusted. https://www.statmuse.com/money/ask/tlt-closing-price-december-4-2009
- PRICE BAR TIP 2022-05-20: CONFIRMED on OHLC proportions and daily change (+0.04%); volume NOT confirmed (page shows only intraday bars, whose sum did not match 5,597,600). https://www.statmuse.com/money/ask/tip-etf-closing-price-may-20-2022
- SPDR PRICE SERIES XLK, XLE, XLF, XLU, XLV, SPY: curated close / SSGA NAV has a yearly median within about 0.1% of the expected split factor in every year 2003-12 to 2026-11 (5,785 matched days each). Median absolute daily return gap is 3-5bp. In the rows printed (up to the last 15 gaps over 2% per ticker) every date was in Jul-Nov 2008 or a split or spin-off date.
- DISTRIBUTION TLT 2026-11-02 0.343: CONFIRMED, sponsor 0.343177. https://www.ishares.com/us/products/239454/ishares-20-year-treasury-bond-etf
- DISTRIBUTION HYG 2026-11-02 0.401: CONFIRMED, sponsor 0.401391. https://www.ishares.com/us/products/239565/ishares-iboxx-high-yield-corporate-bond-etf
- DISTRIBUTION SPY 2026-09-18 1.889: CONFIRMED from search excerpts (1.8888). https://marketchameleon.com/Overview/SPY/Dividends/ and https://ycharts.com/companies/SPY/income
- DISTRIBUTION VNQ 2026-09-23 0.805: CONFIRMED from search excerpts (0.8046). https://stockanalysis.com/etf/vnq
- DISTRIBUTION HISTORY for the 9 iShares ETFs vs sponsor tables: every ex-date and amount since 2004 agrees within 1bp of price, except the 2012-11-01 omissions (DATA-1) and the TIP 2008-04-03 phantom (DATA-2). Errors in 2003 affect warm-up only.
- DISTRIBUTION HISTORY for SPY, XLF, XLK, XLE, XLV, XLU, XLP, VNQ vs dividendvision.com: no missing or extra development-period ex-dates. The only warm-up differences are XLV 2000-12-15 missing (19bp) and a small XLE 2006-09-15 amount difference. dividendvision may share an upstream vendor, so this is weaker evidence than the sponsor tables.
- DISTRIBUTION XLE 2019-12-30 0.8955 (split-adjusted; 1.791 original): CONFIRMED, OCC memo 1.791209. https://www.miaxglobal.com/sites/default/files/alert-files/XLE_Dividend_46261.pdf. XLV 0.666 the same day matches the OCC figure 0.66554 seen in a search excerpt.
- DISTRIBUTION DBC 2018, 2019, 2022-2025: ex-dates and amounts match search excerpts from ycharts, stockanalysis and an Invesco notice. GLD has no distributions, as expected.
- LARGE MOVE EEM 2008-10-13 +22.77%: CONFIRMED (+22.8%). https://www.statmuse.com/money/ask/eem-closing-price-october-13-2008
- LARGE MOVE EEM 2008-10-15 -16.17%: CONFIRMED (-16.2%). https://www.statmuse.com/money/ask/eem-closing-price-october-15-2008
- LARGE MOVE XLE 2020-03-09 -20.14%: CONFIRMED, NAV -20.19%. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xle.xlsx
- LARGE MOVE XLE 2020-03-24 +16.04%: CONFIRMED, NAV +16.22%. Same SSGA XLE file.
- LARGE MOVE XLE 2008-10-13 +16.47%: direction and scale CONFIRMED, but NAV was +19.1% (close was 0.4% below NAV). Same SSGA XLE file.
- LARGE MOVE VNQ 2008-12-01 -19.51%: CONFIRMED (-19.5%). https://www.statmuse.com/money/ask/vnq-price-december-1-2008
- LARGE MOVE VNQ 2020-03-16 -17.73%: CONFIRMED (-17.7%). https://www.statmuse.com/money/ask/vnq-closing-price-march-16-2020
- LARGE MOVE VNQ 2008-11-24 +17.01%: CONFIRMED (+17.0%). https://www.statmuse.com/money/ask/vnq-closing-price-november-24-2008
- LARGE MOVE VNQ 2009-03-23 +16.17%: CONFIRMED (+16.2%). https://www.statmuse.com/money/ask/vnq-closing-price-march-23-2009
- LARGE MOVE QQQ 2001-01-03 +16.84%: CONFIRMED (+16.8%, emergency Fed rate cut). https://www.statmuse.com/money/ask/qqq-closing-price-january-3-2001
- LARGE MOVE XLK 2001-01-03 +16.10%: CONFIRMED (+16.1%). https://www.statmuse.com/money/ask/xlk-closing-price-january-3-2001
- LARGE MOVES XLF 2008-12-01 -16.67%, 2009-01-20 -16.53%, 2009-03-23 +16.46%: CONFIRMED, NAV -16.92%, -16.66%, +17.72%. https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xlf.xlsx
- UNRATE Apr-2020 vintage 2020-05-08 = 14.7: CONFIRMED. https://www.bls.gov/news.release/archives/empsit_05082020.htm
- UNRATE Apr-2020 vintage 2021-01-08 = 14.8: CONFIRMED in Table A (first computed 14.7, revised 14.8). https://www.bls.gov/news.release/archives/empsit_01082021.htm
- UNRATE Apr-2020 vintages 2024-01-05 = 14.9 and 2024-01-10 = 14.8: event and dates CONFIRMED, values not shown. BLS says April-December 2020 data published 2024-01-05 were incorrect and were corrected by 2024-01-10. https://www.bls.gov/cps/notices/2024/errata-january-2024-seasonally-adjusted-data.htm
- UNRATE Oct-2008 vintages 2008-11-07 = 6.5 and 2009-01-09 = 6.6: CONFIRMED. https://www.bls.gov/news.release/archives/empsit_11072008.htm and https://www.bls.gov/news.release/archives/empsit_01092009.htm (Table B)
- INDPRO Mar-2020, first six vintages: CONFIRMED to one decimal against Fed G.17: 2020-04-15 103.7, 05-15 104.3, 06-16 104.4, 07-15 104.5, 08-14 104.6, 09-15 104.5. https://www.federalreserve.gov/releases/g17/20200415/ (also /20200515/, /20200616/, /20200715/, /20200814/, /20200915/)
- SNAPSHOT DIFF 2026-11-22 vs 2026-11-28, 20 tickers: no revision to any historical open, high, low, close, dividend or split. The later file adds 4 sessions (11-23, 24, 25, 27). adj_close changed by at most 2.4e-6 relative, consistent with float noise. The only other change is the 2026-11-20 volume (DATA-8).
- RAW INTEGRITY: all 52 raw manifest records match their file SHA-256. Curated prices use only the 2026-11-28 snapshot.
- TOTAL RETURN INDEX: independent recompute from raw close, dividends and capital gains matches curated tr_index for all 20 tickers, max relative error 1.6e-14.
- TOTAL RETURN vs YAHOO ADJ CLOSE: annualised gap is at most 1.03bp (VNQ -1.03, EEM -0.52, XLU -0.51, others smaller). The largest daily gaps (XLE 2020-03-23 14.9bp, XLF 2008-09-19 12.3bp) fall on ex-dates and fit the different dividend-adjustment formula.
- TOTAL RETURN vs SPONSOR NAV RETURNS: monthly comparison for 9 iShares ETFs over 233-316 months, median gap within 2.3bp for all. Larger monthly gaps in EFA, EEM, HYG, LQD and TLT look like premium/discount and closing-time effects; I did not investigate each one.
- PRICE GRID: no missing sessions, no OHLC-ordering violations and no zero-volume bars for any ticker.
- FEATURE RECOMPUTE: 44 of 60 features recomputed with independent numpy/pandas/scipy code from curated prices and raw FRED files, on 4 dates (2009-03-06, 2015-08-28, 2020-03-20, 2023-10-27) for TLT and XLE. Worst relative error 1.2e-11 (slope_60).
- FEATURE mom_12_1 (stored = recomputed): TLT 0.156894, 0.047334, 0.217664, -0.054084; XLE -0.366320, -0.259712, -0.137749, 0.079861, in the date order above.
- FEATURE vol_60: TLT 0.240042, 0.164004, 0.357205, 0.197273; XLE 0.491799, 0.270887, 0.775916, 0.203271. Match.
- FEATURE beta_mkt_252: TLT -0.208531, -0.392027, -0.372305, 0.175654; XLE 1.251990, 1.171946, 1.291075, 0.730515. Match.
- FEATURE dd_252: TLT -0.140054, -0.102008, -0.069239, -0.209271; XLE -0.566178, -0.317597, -0.600861, -0.086876. Match.
- FEATURE amihud_20: TLT 0.038775, 0.007234, 0.007017, 0.003275; XLE 0.013527, 0.012289, 0.041623, 0.005469. Match.
- FEATURE macro as-of values: cpi_yoy -0.001511, 0.002117, 0.023181, 0.036899; unrate_chg_3m 1.0, -0.1, 0.0, 0.2; credit_chg_20 0.05, 0.27, 1.96, 0.05; vix_pct_252 0.781746, 0.980159, 0.984127, 0.757937. Match when rebuilt from raw vintages with a one-session lag.
- FEATURES ret_60_xsrank and avg_corr_60: exact and 1e-15 matches on 3 dates.
- REAL-DATA TRUNCATION TEST: rebuilding features from prices dated up to 2024-09-30 and macro rows available by then reproduces all 60 stored features for 22,562 rows up to 2024-09-27, with no difference over 1e-8 and the same null pattern. No look-ahead found in the stored build.
- LABELS (checked alone, never against features): fwd_ret, label_start and label_end recomputed for all 17,219 development rows, max error 0 and 0 date mismatches. Grades 0-4 all appear on all 861 dates (3,444 each for 0-3, 3,443 for 4). The latest development label ends 2024-10-28, before the holdout starts.
- BUILD CURRENCY: current config section hash is 8bf1a9fac335, equal to the build directory and meta.json. Recomputed curated hashes (prices d486891ed1b6e842, macro c12bff0fed891050) equal manifest.json and meta data_hash. Recomputed dataset hash is 48001a40f3bc8ab9, as stored.
- ROW COUNTS: full dataset 24,822 rows x 68 columns (60 features), 2001-01-05 to 2026-11-27. Development: 17,219 rows on 861 weekly dates, exactly the calendar's weekly decision dates, no duplicates, no null labels.
- ELIGIBLE ASSETS: 19 on 2008-04-04, then 20 on every date from 2008-04-11 to 2024-09-27.
- NULL RATES in development: 0 for 57 features; rel_class_20 and rel_class_60 5.01% each (consistent with VNQ being alone in its class); nfci 19.04% (DATA-6). No NaN values.
- WALK-FORWARD: 23 folds. The first tests 2013-04-05 to 2013-09-27 (label cutoff 2013-03-28); the last tests 2024-04-05 to 2024-09-27 (label cutoff 2024-03-28).

## Not checked

- CPIAUCSL January 2020: none of the six seasonally adjusted index vintages could be verified. The BLS release prints only unadjusted levels and percent changes, and the ALFRED CSV request failed.
- UNRATE April 2020 vintage 2022-01-07 = 14.7 (that release's tables start in December 2020), UNRATE October 2008 vintage 2012-01-06 = 6.5, and the exact 14.9 and 14.8 values for January 2024.
- INDPRO March 2020 vintages from 2021-05-28 onward (six annual-revision values).
- QQQ 2020-09-21, 2010-06-25 and 2011-12-27 were checked only against third-party dividend sites, not an Invesco or SEC document.
- GLD, DBC, QQQ and VNQ daily prices were not checked against a sponsor NAV series; the GLD archive URL returned a gold bar list instead.
- The two-snapshot comparison covers prices only; FRED has one snapshot (2026-11-28), so silent macro revisions cannot be tested.
- 16 of the 60 features were not recomputed independently: most other xsrank and voladj variants, px_ema_50, ema_20_50, vol_ratio_20_120, rel_mkt_20, rel_mkt_120, rel_class_20 and rel_class_60. They are covered by the truncated rebuild, which uses the project's own code.
- Holdout exposure disclosure: I loaded the full dataset file to verify its hash, shape and date range, and read raw prices, distributions and macro values after 2024-10 for source checks. I did not print or analyse holdout feature or label values, and computed no feature-return relationship on any period.
- Several source confirmations rest on search-result excerpts or a small model's reading of a page, as marked in each entry.

## Problems found

- **DATA-1** Yahoo is missing 5 real distributions inside the development window (SHY/TLT/LQD/HYG 2012-11-01, QQQ 2020-09-21); total returns and labels are wrong there
- **DATA-2** Phantom duplicate distributions in Yahoo data: TIP 2008-04-03 (+58bp) and QQQ 2010-06-25 (+20bp); QQQ 2011-12-27 (+9bp) is suspect
- **DATA-3** Macro transforms shift by row, not calendar month: the missing October 2025 CPI and UNRATE observations corrupt cpi_yoy and unrate_chg_3m in the holdout and live period
- **DATA-4** Nothing checks that the feature build matches the current curated data or code before training
- **DATA-5** The last holdout decision date (2026-10-30) has no label in the current snapshot
- **DATA-6** nfci is null for the first 164 of 861 development dates (19.0% of rows)
- **DATA-7** VIXCLS has observations on NYSE holidays, so vix_pct_252 counts observations rather than sessions
- **DATA-8** The volume of the last bar in a fresh Yahoo snapshot is not final
- **DATA-9** EEM close on 2008-10-28 conflicts with a second vendor

DATA-1 and DATA-2 are corrected in `research/data_corrections.csv` (QQQ 2011-12-27 is left unchanged:
sources disagree). DATA-3 and DATA-4 are fixed in code. The others are in `limitations.md`.
