# Architecture: `when-pairs-break`

## Two-Lane Pipeline
1. **Price Lane (`data/` → `pairs/` → `backtest/` → `eval/`):**
   - Point-in-time historical S&P 500 membership for Utilities, Financials (Diversified + Regional Banks), and Consumer Staples (replacing Energy, dropped at 36.36% ticker missing rate as a survivorship case study).
   - Within-sector Engle–Granger cointegration (alphabetical dependent leg, MacKinnon p-values), naive vs. BH vs. BY selection.
   - Static OLS hedge ratio on log prices ($\hat\beta \in [0.2, 5.0]$), OU half-life ($0 < b < 1$, $t_{1/2} \in [1, 63]$ days).
   - Fixed-slot walk-forward backtest (12m formation / 6m trading, 1/20 slot equity, next-open fills, costs, 1% annual borrow, delisting sensitivity).
2. **Text Lane (`data/edgar.py` → `nlp/` → `events/` → `veto/`):**
   - SEC 8-K filings fetched strictly for naive-selected pair tickers (+ 5 trading-day lookback), usable only at the first market open strictly after EDGAR acceptance time.
   - Three sentiment models (TF-IDF + LR, Loughran–McDonald, plain-PyTorch fine-tuned BERT with validation temperature scaling).
   - Event study (`[-5, +20]` days), walk-forward RQ4 stop-out logistic model, entry veto, and 1,000-repetition matched placebo.
