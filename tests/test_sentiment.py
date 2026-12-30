"""Tests for the sentiment plugin — mocked HTTP, no network calls."""

from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd
import pytest

from opencrypto.indicators import compute_all_indicators
from opencrypto.plugins import sentiment
from opencrypto.plugins.sentiment import add_sentiment, attach_sentiment, fetch_sentiment

TODAY = datetime.now(UTC).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
# Seven days ending the day before yesterday, which is what a late feed returns.
DAYS = [TODAY - timedelta(days=offset) for offset in range(8, 1, -1)]
MENTIONS = [410, 388, 402, 291, 305, 377, 399]
INDEX = [44, 51, 47, None, 58, 61, 55]


def _series(values):
    return [{"date": day.strftime("%Y-%m-%d"), "value": value} for day, value in zip(DAYS, values, strict=True)]


def _ok(data):
    return httpx.Response(200, json={"success": True, "data": data, "meta": None})


def _api(seen, *, symbol="BTC", mentions=None, index=None):
    def handler(request):
        seen.append(request)
        if request.url.path.endswith("/get_crypto_details"):
            return _ok({"symbol": symbol, "name": symbol})
        if request.url.params["kind"] == "mentions":
            return mentions or _ok({"series": _series(MENTIONS)})
        return index or _ok({"series": _series(INDEX)})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _candles(start, periods, freq="D"):
    return pd.DataFrame({"timestamp": pd.date_range(start, periods=periods, freq=freq), "close": 1.0})


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setattr(sentiment, "ASSETFEED_API_KEY", "test-key")
    sentiment._cache.clear()


async def test_disabled_without_key_makes_no_request(monkeypatch):
    monkeypatch.setattr(sentiment, "ASSETFEED_API_KEY", "")
    seen = []
    async with _api(seen) as client:
        daily = await fetch_sentiment("BTCUSDT", client=client)

    assert seen == []
    assert daily.empty
    assert list(daily.columns) == ["day", "mentions", "sentiment_index"]


async def test_fetches_seven_days_of_mentions_and_index():
    seen = []
    async with _api(seen) as client:
        daily = await fetch_sentiment("BTCUSDT", client=client)

    assert [r.url.path for r in seen] == [
        "/api/v2/get_crypto_details",
        "/api/v2/get_chart_data",
        "/api/v2/get_chart_data",
    ]
    assert seen[0].url.params["identifier"] == "BTC"
    assert [r.url.params["kind"] for r in seen[1:]] == ["mentions", "index"]
    for request in seen[1:]:
        assert request.url.params["class"] == "crypto"
        assert request.url.params["identifier"] == "BTC"
        assert request.url.params["days"] == "7"
    assert all(r.headers["Authorization"] == "Bearer test-key" for r in seen)
    assert list(daily["day"]) == DAYS
    assert list(daily["mentions"]) == MENTIONS
    assert daily["sentiment_index"].isna().tolist() == [False, False, False, True, False, False, False]


@pytest.mark.parametrize("pair", ["BTCUSDT", "btcusdt.p", "BTC", "1000BTCUSDC"])
async def test_pair_is_reduced_to_the_coin_symbol(pair):
    seen = []
    async with _api(seen) as client:
        await fetch_sentiment(pair, client=client)

    assert seen[0].url.params["identifier"] == "BTC"


async def test_identifier_skips_the_lookup():
    seen = []
    async with _api(seen) as client:
        await fetch_sentiment("BTCUSDT", identifier="bitcoin", client=client)

    assert [r.url.path for r in seen] == ["/api/v2/get_chart_data"] * 2


async def test_lookup_returning_another_coin_is_ignored():
    seen = []
    async with _api(seen, symbol="WBTC") as client:
        daily = await fetch_sentiment("BTCUSDT", client=client)

    assert len(seen) == 1
    assert daily.empty


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(429, json={"success": False, "error": {"code": "credits_exhausted"}}),
        httpx.Response(200, text="<html>maintenance</html>"),
        httpx.Response(200, json={"success": False}),
        httpx.Response(200, json={"success": True, "data": {"series": [{"date": "soon", "value": 1}]}}),
    ],
)
async def test_bad_chart_response_keeps_the_other_series(response):
    async with _api([], index=response) as client:
        daily = await fetch_sentiment("BTCUSDT", client=client)

    assert list(daily["mentions"]) == MENTIONS
    assert daily["sentiment_index"].isna().all()


async def test_network_error_returns_empty_frame():
    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        daily = await fetch_sentiment("BTCUSDT", client=client)

    assert daily.empty


def _daily(index=INDEX):
    return pd.DataFrame({"day": DAYS, "mentions": MENTIONS, "sentiment_index": pd.array(index, dtype="float64")})


def test_candles_only_see_values_from_two_days_earlier():
    candles = _candles(DAYS[0], periods=9)

    out = add_sentiment(candles, _daily())

    assert out["mentions"].isna().tolist()[:2] == [True, True]
    assert out["mentions"].tolist()[2:] == MENTIONS
    assert out["sentiment_day"].tolist()[2:] == DAYS
    assert "mentions" not in candles.columns


def test_null_day_stays_empty_and_is_not_filled_from_the_day_before():
    out = add_sentiment(_candles(DAYS[0], periods=9), _daily())

    null_candle = out.iloc[5]
    assert null_candle["sentiment_day"] == DAYS[3]
    assert pd.isna(null_candle["sentiment_index"])
    assert null_candle["mentions"] == MENTIONS[3]


def test_null_latest_day_stays_empty_today():
    out = add_sentiment(_candles(TODAY, periods=3, freq="h"), _daily([*INDEX[:-1], None]))

    assert out["sentiment_index"].isna().all()
    assert (out["mentions"] == MENTIONS[-1]).all()


def test_late_data_is_carried_for_two_days_at_most():
    out = add_sentiment(_candles(TODAY, periods=4), _daily())

    assert out["mentions"].tolist()[:3] == [MENTIONS[-1]] * 3
    assert pd.isna(out["mentions"].iloc[3])
    assert pd.isna(out["sentiment_day"].iloc[3])


def test_timezone_aware_timestamps_are_read_as_utc():
    candles = pd.DataFrame({"timestamp": pd.to_datetime([DAYS[2] + timedelta(hours=1)]).tz_localize("Etc/GMT-3")})

    out = add_sentiment(candles, _daily())

    # 01:00 at UTC+3 is still the previous UTC day.
    assert pd.isna(out["mentions"].iloc[0])


def test_columns_exist_when_there_is_no_data():
    out = add_sentiment(_candles(TODAY, periods=2), pd.DataFrame(columns=["day", "mentions", "sentiment_index"]))

    assert out["mentions"].isna().all()
    assert out["sentiment_index"].isna().all()
    assert out["sentiment_day"].isna().all()


async def test_attached_columns_survive_the_indicators():
    candles = _candles(TODAY, periods=60, freq="min").assign(open=1.0, high=1.0, low=1.0, volume=1.0)
    async with _api([]) as client:
        out = await attach_sentiment("BTCUSDT", candles, client=client)

    out = compute_all_indicators(out)

    assert out["mentions"].iloc[-1] == MENTIONS[-1]
    assert out["sentiment_index"].iloc[-1] == INDEX[-1]
    assert "rsi" in out.columns


async def test_a_second_call_is_answered_from_memory():
    seen = []
    async with _api(seen) as client:
        first = await fetch_sentiment("BTCUSDT", client=client)
        second = await fetch_sentiment("btcusdt.p", client=client)

    assert len(seen) == 3
    pd.testing.assert_frame_equal(first, second)


async def test_memory_expires_after_twelve_hours(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(sentiment.time, "monotonic", lambda: now[0])
    seen = []
    async with _api(seen) as client:
        await fetch_sentiment("BTCUSDT", client=client)
        now[0] += 13 * 3600
        await fetch_sentiment("BTCUSDT", client=client)

    assert len(seen) == 6


@pytest.mark.parametrize("status, words", [(401, "refused the API key"), (429, "request limit")])
async def test_key_and_limit_failures_are_named_once(caplog, status, words):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json={"success": False, "error": {"code": "x"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await fetch_sentiment("BTCUSDT", client=client)
        await fetch_sentiment("BTCUSDT", client=client)

    assert len(seen) == 1
    assert words in caplog.text
    assert "has no coin" not in caplog.text
