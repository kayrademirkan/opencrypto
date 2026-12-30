"""
OpenCrypto — Sentiment Plugin (Optional)

Daily mention counts and a 0-100 sentiment index for a coin, from the AssetFeed
Market Data API, as extra candle columns:
https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=opencrypto
Read-only. Off unless ASSETFEED_API_KEY is set in .env.

The columns are for your own strategy to read. They are not trading signals.
"""

from __future__ import annotations

import logging
import time

import httpx
import pandas as pd

from opencrypto.core.config import ASSETFEED_API_KEY

logger = logging.getLogger(__name__)

API_URL = "https://api.assetfeed.com/api/v2"
QUOTE_ASSETS = ("USDT", "USDC", "FDUSD", "BUSD")
MAX_CARRY_DAYS = 2
# The values are daily and a key has a request limit, so answers are reused.
CACHE_SECONDS = 12 * 3600
RETRY_SECONDS = 3600

_cache: dict[tuple[str, int], tuple[float, pd.DataFrame]] = {}


def _coin_symbol(symbol: str) -> str:
    """Turn a pair such as ``1000PEPEUSDT.P`` into the coin symbol ``PEPE``."""
    base = symbol.upper().removesuffix(".P")
    for quote in QUOTE_ASSETS:
        if base.endswith(quote) and len(base) > len(quote):
            base = base.removesuffix(quote)
            break
    # Some futures pairs quote 1000 units of a coin as one contract.
    return base.removeprefix("1000000").removeprefix("1000")


async def _get(client: httpx.AsyncClient, name: str, params: dict[str, str | int]) -> dict | None:
    """Call one endpoint. Returns its ``data`` object, or None on any failure."""
    try:
        resp = await client.get(
            f"{API_URL}/{name}",
            params=params,
            headers={"Authorization": f"Bearer {ASSETFEED_API_KEY}"},
        )
        resp.raise_for_status()
        body = resp.json()
        if body["success"] and isinstance(body["data"], dict):
            return body["data"]
        logger.warning("AssetFeed %s returned no data", name)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            logger.warning("AssetFeed refused the API key (HTTP %s), check ASSETFEED_API_KEY", status)
        elif status == 429:
            logger.warning("AssetFeed: the request limit of this key is reached (HTTP 429), try again later")
        else:
            logger.warning("AssetFeed %s failed with HTTP %s", name, status)
    except Exception as exc:
        logger.warning("AssetFeed %s failed: %s", name, exc)
    return None


async def _series(client: httpx.AsyncClient, asset: str, kind: str, days: int) -> pd.Series | None:
    """One chart as a float series indexed by UTC day. A null value stays NaN. None if the call failed."""
    params: dict[str, str | int] = {"class": "crypto", "identifier": asset, "kind": kind, "days": days}
    data = await _get(client, "get_chart_data", params)
    if data is None:
        return None
    try:
        points = {pd.Timestamp(p["date"]): p["value"] for p in data.get("series", [])}
        return pd.Series(points, dtype="float64")
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("AssetFeed %s series for %s is not readable: %s", kind, asset, exc)
        return None


async def fetch_sentiment(
    symbol: str,
    days: int = 7,
    *,
    identifier: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> pd.DataFrame:
    """Fetch daily mentions and the sentiment index for one coin.

    Args:
        symbol: Trading pair or coin symbol (e.g. "BTCUSDT").
        days: How many days of history to ask for.
        identifier: AssetFeed coin slug (e.g. "bitcoin"). When omitted, the
            symbol is looked up and used; pass it if two coins share a symbol.
        client: Optional httpx client to reuse.

    Returns:
        DataFrame with columns day, mentions, sentiment_index (0 = very bearish,
        100 = very bullish), oldest day first. NaN means the API had no value.
        Empty when the plugin is disabled or nothing could be fetched.
        An answer is reused for 12 hours (a failure for one hour).
    """
    empty = pd.DataFrame(columns=["day", "mentions", "sentiment_index"])
    if not ASSETFEED_API_KEY:
        return empty
    key = (identifier or _coin_symbol(symbol), days)
    cached = _cache.get(key)
    if cached and time.monotonic() < cached[0]:
        return cached[1].copy()
    if client is None:
        async with httpx.AsyncClient(timeout=15) as own_client:
            return await fetch_sentiment(symbol, days, identifier=identifier, client=own_client)

    asset = identifier
    if not asset:
        coin = _coin_symbol(symbol)
        details = await _get(client, "get_crypto_details", {"identifier": coin})
        if details is None:
            _cache[key] = (time.monotonic() + RETRY_SECONDS, empty)
            return empty.copy()
        if str(details.get("symbol", "")).upper() == coin:
            asset = coin
        if not asset:
            logger.warning("AssetFeed has no coin for %s", symbol)
            _cache[key] = (time.monotonic() + CACHE_SECONDS, empty)
            return empty.copy()

    mentions = await _series(client, asset, "mentions", days)
    # A refused mentions call means the second one would be refused too.
    index = None if mentions is None else await _series(client, asset, "index", days)
    keep = RETRY_SECONDS if mentions is None or index is None else CACHE_SECONDS
    nothing = pd.Series(dtype="float64")
    daily = pd.DataFrame(
        {
            "mentions": nothing if mentions is None else mentions,
            "sentiment_index": nothing if index is None else index,
        }
    )
    result = empty if daily.empty else daily.sort_index().rename_axis("day").reset_index()
    _cache[key] = (time.monotonic() + keep, result)
    return result.copy()


def add_sentiment(df: pd.DataFrame, daily: pd.DataFrame, lag_days: int = 2) -> pd.DataFrame:
    """Return a copy of ``df`` with mentions, sentiment_index and sentiment_day columns.

    A day's value is only published after that day ends, so a candle gets the
    value dated ``lag_days`` before its own UTC date. This keeps a backtest from
    reading numbers that a live bot would not have had yet. If that day has not
    arrived, the latest earlier one is used, at most two days older.

    Args:
        df: Candles with a ``timestamp`` column, as returned by DataBridge.
        daily: Result of ``fetch_sentiment``.
        lag_days: Age in days of the value a candle is allowed to see.
    """
    out = df.copy()
    stamps = pd.to_datetime(out["timestamp"])
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
    wanted = stamps.dt.normalize() - pd.Timedelta(days=lag_days)

    by_day = daily.set_index(pd.to_datetime(daily["day"])).sort_index()
    used = pd.Series(by_day.index, index=by_day.index).reindex(
        wanted, method="ffill", tolerance=pd.Timedelta(days=MAX_CARRY_DAYS)
    )
    out["sentiment_day"] = used.to_numpy()
    for column in ("mentions", "sentiment_index"):
        out[column] = by_day[column].astype("float64").reindex(used).to_numpy()
    return out


async def attach_sentiment(
    symbol: str,
    df: pd.DataFrame,
    days: int = 7,
    *,
    identifier: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> pd.DataFrame:
    """Fetch sentiment for ``symbol`` and add it to the candles in ``df``."""
    daily = await fetch_sentiment(symbol, days, identifier=identifier, client=client)
    return add_sentiment(df, daily)
