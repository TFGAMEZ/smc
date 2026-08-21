---
name: Twelve Data feed
description: Market-data provider constraints for the SMC trading bot
---

Twelve Data is the market-data source for the primary XAUUSD workflow. Requests must be cached and spaced because provider rate limits are reached quickly when the scanner, dashboard, and price thread fetch the same timeframes.

**Why:** The previous implementation requested several symbols every minute and triggered HTTP 429 responses, which appeared in the UI as indefinite loading.

**How to apply:** Keep XAUUSD as the live primary instrument, reuse timeframe responses, and show an explicit unavailable state for secondary symbols rather than silently retrying them.