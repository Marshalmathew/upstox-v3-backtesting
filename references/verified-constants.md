# Verified Constants Register

Every number the cost model, calendar and tax guidance depend on, with its status. "Verified" means
checked against the circular text or an official/broker announcement on **2026-11-28**; mirrors of NSE
circulars (rhnvrm.github.io) were used where NSE's own site was not fetchable. Re-check after any
Union Budget or exchange circular, and run `scripts/calibrate_broker.py` against the live API.

## Verified
| Constant | Value | Source |
|---|---|---|
| STT, delivery | 0.1% buy and sell (unchanged) | NSE STT circular, effective 1 Apr 2026: [mirror](https://rhnvrm.github.io/stock-market-circulars/circulars/nse/2026/nse-2026-03-31-2f6e7cf0d5f77d5f-changes-in-rates-of-securities-transaction-tax) |
| STT, intraday sell | 0.025% (unchanged) | same |
| STT, futures sell | 0.02% to 31 Mar 2026, **0.05%** from 1 Apr 2026 | same |
| STT, option sale (premium) | 0.10% to 31 Mar 2026, **0.15%** from 1 Apr 2026 | same |
| STT, option exercise | 0.125% to 31 Mar 2026, **0.15%** from 1 Apr 2026 | same |
| Exchange charge (transaction + IPFT), per crore | cash **₹307**, futures **₹183**, options **₹3,553** of premium, both sides. Unchanged in total by the 1 Mar 2026 revision (₹10/₹10/₹50 moved from IPFT into the transaction charge) | [NSE/FA/73061](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf) |
| Exchange charge, 1 Apr 2023 headline slab, per lakh | cash 3.25, futures 1.90, options 50.0 (replacing 3.45 / 2.00 / 53.0) | [NSE/FA/56129](https://nsearchives.nseindia.com/content/circulars/FA56129.pdf) |
| Stamp duty (buy side), uniform from 1 Jul 2020 | delivery 0.015%, intraday 0.003%, futures 0.002%, options 0.003% | [Upstox announcement](https://upstox.com/announcements/updates/revision-in-stamp-duty-rates-on-1st-july-2020) |
| Nifty 50 lot size | 25 to 75 (30 Oct 2015), 50 to 25 (26 Apr 2024), 75 to 65 (first 65-lot expiries: weekly 6 Jan 2026, monthly 27 Jan 2026) | [Business Standard](https://www.business-standard.com/markets/stock-market-news/nse-halves-lot-size-for-trading-derivatives-contracts-for-nifty50-index-124040201141_1.html), [Kotak](https://www.kotakneo.com/bulletins/lot-size-changes-in-index-derivatives-effective-december-30-2025/) |
| Other index lots from Dec 2025 | Bank Nifty 35 to 30, Fin Nifty 65 to 60, Midcap Select 140 to 120, Nifty Next 50 25 | Kotak, as above (NSE circular FAOP70616) |
| Weekly expiry day | NSE (Nifty) **Tuesday**, BSE (Sensex) Thursday, from 1 Sep 2025; weekly contracts only | [All India Radio](https://www.newsonair.gov.in/nse-bse-swap-derivatives-expiry-days) |
| Equity capital gains (FY2025-26 article) | STCG 20% (under 12 months), LTCG 12.5% above ₹1.25 lakh a year, F&O = business income at slab | [Business Today](https://www.businesstoday.in/personal-finance/tax/story/how-your-investments-are-taxed-in-2026-27-itr-filing-guide-for-stocks-fds-gold-mutual-funds-539428-2026-06-26) |

## Corrected during verification
- The fixed `PRE_APRIL_2026` regime previously used exchange charges **without IPFT** (₹297 / ₹173 / ₹3,503 per crore).
  NSE/FA/73061's "existing" column shows the total in force just before March 2026 was ₹307 / ₹183 / ₹3,553, so the
  regime now uses totals. The 1 Mar 2026 change did **not** raise costs.

## Plausible but not verified here
| Constant | Status |
|---|---|
| GST 18% on brokerage and exchange charges (since 1 Jul 2017); 14.5%/15% service tax earlier | Widely documented, not re-checked |
| SEBI turnover fee ₹10 per crore | Not re-checked (NSE page was not fetchable) |
| STT steps before Oct 2024 (futures 0.01% to Mar 2023, 0.0125% to Sep 2024; options 0.05%, 0.0625%) | From memory of the Finance Acts; tagged "medium" |
| Exchange charges from 1 Oct 2024 (297 / 173 / 3,503 transaction charge plus IPFT) | Transaction-charge component matches the circular's "existing" column; IPFT start date unknown, so tagged "medium" |
| Exchange charges before 1 Apr 2023 and before Dec 2020 | Dec-2020 slab rates applied backwards; tagged "low" |
| Nifty 75 to 50 lot change | Sources conflict (Jan 2020 vs Oct 2021); do not rely on a date. The engine reads `lot_size` from instrument data per contract, so this only matters for hand checks |
| Monthly-expiry weekday history | Not checked |
| Tax rates for FY2026-27 | The article fetched covered FY2025-26; a Business Standard headline says LTCG rates are unchanged for FY27 but was not read in full. Confirm before filing |
| Upstox brokerage plan, DP charge | Plan-specific and changes over time; use `calibrate_broker.py` |
