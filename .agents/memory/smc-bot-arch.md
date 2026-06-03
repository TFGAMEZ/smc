---
name: SMC Trading Bot Architecture
description: Key design decisions for the XAUUSD low-frequency signal system at artifacts/trading-bot
---

## Core files
- `signal_engine.py`  — Multi-TF analysis (4H→1H→15M), Type A/B/C/D classification, scoring, SL/TP
- `journal_db.py`     — SQLite journal (journal.db), all signals with outcome tracking
- `weight_engine.py`  — Dynamic strategy weights persisted to strategy_weights.json
- `zone_tracker.py`   — Zone freshness/retest decay persisted to zone_state.json
- `backtest_engine.py`— Walk-forward on 4H candles, classifies A/B/C/D, updates weights
- `app.py`            — Flask app with 3 background threads: price(60s), scanner(10min), monitor(10s)
- `smc_engine.py`     — Data infrastructure: fetch_ohlcv, resample_to_4h, NAIROBI_TZ (do not rewrite)

## Thread design
- Fast monitor (10s): checks active journal signals vs live price, auto-closes TP/SL hits
- Deep scanner (10min): runs generate_signal(), saves to journal with dedup hash
- Daily restart: sys.exit(0) at 00:30 Nairobi — workflow manager auto-restarts process

## Signal deduplication
- SHA256 hash of symbol:direction:type:round(zone_level,-1) (first 16 chars)
- is_duplicate() checks journal for active signal with same hash

## Scoring system
- Base = 3+2+2+3+1+2+session(−2 to +2)+2 = max ~17
- Final = base × strategy_weight × regime_weight × zone_freshness_multiplier
- Threshold = 8.0 (dynamic: −0.05×(WR−60) if WR>60%, +0.1×(50−WR) if WR<50%)

## Zone freshness multipliers
- Fresh (0 tests): 1.0, Once tested: 0.8, Twice tested: 0.5, Stale (3+): 0.0

## Strategy weights bounds
- Range: [0.7, 1.3], max change ±10% per cycle, requires ≥30 trades to update
- Rolling window: last 100 trades per strategy type

**Why:** yfinance 4H uses resample from 1H data; SYMBOL_TICKERS maps XAUUSD→GC=F
