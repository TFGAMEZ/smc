---
name: Telegram alerts
description: Telegram connector and alert delivery constraints for the trading bot
---

The trading bot should call Telegram through the shared Node API bridge rather than importing a Python connector package; the Python package is not available in the workspace registry.

**Why:** The connected Telegram integration exposes an authenticated API-key proxy through the JavaScript connector SDK, while direct Telegram calls from Python cannot access the managed credential.

**How to apply:** Keep bot credentials inside the connected API service, pass only the non-secret channel destination to the Python service, and treat 401 responses as a connection-repair issue rather than requesting a token in chat.