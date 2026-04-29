import json
import os
from datetime import date, datetime, time, timedelta
from math import sqrt
from statistics import stdev
from zoneinfo import ZoneInfo

import boto3
import requests


AWS_PROFILE = os.getenv("AWS_PROFILE", "GSB570-BedrockOnly-KK")
AWS_REGION = os.getenv("AWS_REGION", "us-west-2")
MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID",
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
)

MARKET_TZ = ZoneInfo("America/New_York")
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"

COMMON_TICKERS = {
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "apple": "AAPL",
    "meta": "META",
    "microsoft": "MSFT",
    "netflix": "NFLX",
    "nvidia": "NVDA",
    "tesla": "TSLA",
}

# Creates the AWS Bedrock client using AWS profile and region.
def get_bedrock_client():
    session = boto3.Session(profile_name=AWS_PROFILE)
    return session.client("bedrock-runtime", region_name=AWS_REGION)

# Gets today’s date in New York market time.
def current_market_date():
    return datetime.now(MARKET_TZ).date()

# Converts today’s market date into text like 2026-04-29
def current_market_date_text():
    return current_market_date().isoformat()

# Turns "today", "yesterday", blank input, or YYYY-MM-DD into an actual Python date
def resolve_date(date_text):
    if not date_text:
        return current_market_date()

    normalized = str(date_text).strip().lower()
    if normalized in {"today", "current", "now"}:
        return current_market_date()
    if normalized == "yesterday":
        return current_market_date() - timedelta(days=1)

    return date.fromisoformat(normalized)

# Converts common names like nvidia into NVDA, and cleans ticker strings like $AAPL
def normalize_ticker(value):
    text = str(value or "").strip()
    if not text:
        return ""

    lower_text = text.lower()
    if lower_text in COMMON_TICKERS:
        return COMMON_TICKERS[lower_text]

    return text.upper().replace("$", "")

# Converts a date/time into the Unix timestamp for the Yahoo Finance date format
def unix_time(day, clock_time):
    return int(datetime.combine(day, clock_time, tzinfo=MARKET_TZ).timestamp())

# Calls Yahoo Finance’s chart API for a ticker and date range
def yahoo_chart_request(ticker, start_date, end_date=None):
    if end_date is None:
        requested_date = start_date
        start_date = requested_date - timedelta(days=10)
        end_date = requested_date + timedelta(days=2)

    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date.")

    response = requests.get(
        YAHOO_CHART_URL.format(ticker=ticker),
        params={
            "period1": unix_time(start_date, time.min),
            "period2": unix_time(end_date, time.max),
            "interval": "1d",
            "events": "history",
            "includeAdjustedClose": "true",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=15,
    )
    response.raise_for_status()

    payload = response.json()
    chart_error = payload.get("chart", {}).get("error")
    if chart_error:
        raise ValueError(chart_error.get("description", str(chart_error)))

    results = payload.get("chart", {}).get("result") or []
    if not results:
        raise ValueError(f"No Yahoo Finance chart data returned for {ticker}.")

    return results[0]

# Fetches Yahoo data, converts it into rows, filters by date, and sorts it
def load_history(ticker, start_date, end_date):
    chart = yahoo_chart_request(ticker, start_date, end_date)
    meta = chart.get("meta", {})
    rows = [
        row for row in chart_rows(chart)
        if start_date <= row["date"] <= end_date
    ]
    rows.sort(key=lambda row: row["date"])
    return meta, rows

# Converts raw Yahoo chart JSON into usable rows with date, open, high, low, close, volume, and adjusted close
def chart_rows(chart):
    timestamps = chart.get("timestamp") or []
    indicators = chart.get("indicators", {})
    quote = (indicators.get("quote") or [{}])[0]
    adjclose = (indicators.get("adjclose") or [{}])[0].get("adjclose") or []
    exchange_tz_name = chart.get("meta", {}).get("exchangeTimezoneName")
    exchange_tz = ZoneInfo(exchange_tz_name or "America/New_York")

    rows = []
    for idx, ts in enumerate(timestamps):
        close = list_value(quote.get("close"), idx)
        if close is None:
            continue

        rows.append({
            "date": datetime.fromtimestamp(ts, exchange_tz).date(),
            "open": list_value(quote.get("open"), idx),
            "high": list_value(quote.get("high"), idx),
            "low": list_value(quote.get("low"), idx),
            "close": close,
            "volume": list_value(quote.get("volume"), idx),
            "adjusted_close": adjclose[idx] if idx < len(adjclose) else None,
        })

    return rows

# Safely gets a value from a list without crashing if the list is missing or too short
def list_value(values, idx):
    if not values or idx >= len(values):
        return None
    return values[idx]

# Converts "adjusted" or "unadjusted" into the right internal price field
def parse_price_type(value, default="adjusted"):
    normalized = str(value or default).strip().lower()
    if normalized in {"adjusted", "adjusted_close", "adj", "adjclose"}:
        return "adjusted_close"
    if normalized in {"unadjusted", "close", "raw", "regular"}:
        return "close"
    raise ValueError("price_type must be 'adjusted' or 'unadjusted'.")

# Converts the internal field name back into a human-readable label
def price_label(price_field):
    if price_field == "adjusted_close":
        return "adjusted"
    return "unadjusted"

# Gets either adjusted close or unadjusted close from a price row
def row_price(row, price_field):
    value = row.get(price_field)
    if value is None and price_field == "adjusted_close":
        value = row.get("close")
    return value

# Formats one price row for the tool result
def row_to_output(row, price_field):
    return {
        "trading_date": row["date"].isoformat(),
        "price": row_price(row, price_field),
        "close": row["close"],
        "adjusted_close": row["adjusted_close"],
    }

# Finds the first trading day on or after a requested start date
def first_row_on_or_after(rows, target_date):
    return next((row for row in rows if row["date"] >= target_date), None)

# Finds the most recent trading day on or before a requested end date
def last_row_on_or_before(rows, target_date):
    candidates = [row for row in rows if row["date"] <= target_date]
    if not candidates:
        return None
    return candidates[-1]

# Checks whether today’s final close is actually available yet, based on market state
def final_close_available_for_date(target_date, status):
    return not (
        target_date == current_market_date()
        and status["market_state"] in {"PRE", "REGULAR"}
    )

# Adds common metadata to results: ticker, company name, currency, and source
def summarize_data_source(ticker, meta):
    return {
        "ticker": ticker,
        "company_name": meta.get("longName") or meta.get("shortName"),
        "currency": meta.get("currency"),
        "source": "Yahoo Finance chart API",
    }

# Creates a consistent error response for tools
def error_result(message, **extra):
    result = {"error": message}
    result.update(extra)
    return result

# Pulls market state, latest market time, and latest price from Yahoo metadata
def market_status(meta):
    state = meta.get("marketState", "UNKNOWN")
    regular_time = meta.get("regularMarketTime")
    latest_time = None

    if regular_time:
        latest_time = datetime.fromtimestamp(
            regular_time,
            MARKET_TZ,
        ).isoformat(timespec="seconds")

    return {
        "market_state": state,
        "latest_market_time": latest_time,
        "latest_price": meta.get("regularMarketPrice"),
    }

# Returns today’s market date
def get_today_date_tool():
    print("\n--- TOOL CALL: get_today_date ---")
    result = {
        "today": current_market_date_text(),
        "timezone": "America/New_York",
    }
    print(f"Tool Result: {result}")
    print("---")
    return result

# Gets closing price data for a ticker/date (returns both adjusted and unadjusted close when available)
def get_stock_price_tool(inputs):
    print("\n--- TOOL CALL: get_stock_price ---")
    print(f"Tool input: {json.dumps(inputs, indent=2)}")

    try:
        ticker = normalize_ticker(inputs.get("ticker"))
        requested_date = resolve_date(inputs.get("date"))
    except Exception as exc:
        result = {"error": f"Invalid tool input: {exc}"}
        print(f"Tool Result: {result}")
        print("---")
        return result

    if not ticker:
        result = {"error": "Missing ticker symbol."}
        print(f"Tool Result: {result}")
        print("---")
        return result

    if requested_date > current_market_date():
        result = {
            "ticker": ticker,
            "requested_date": requested_date.isoformat(),
            "error": "Requested date is in the future.",
        }
        print(f"Tool Result: {result}")
        print("---")
        return result

    try:
        chart = yahoo_chart_request(ticker, requested_date)
        meta = chart.get("meta", {})
        rows = chart_rows(chart)
    except Exception as exc:
        result = {
            "ticker": ticker,
            "requested_date": requested_date.isoformat(),
            "error": f"Could not fetch Yahoo Finance data: {exc}",
        }
        print(f"Tool Result: {result}")
        print("---")
        return result

    exact_row = next((row for row in rows if row["date"] == requested_date), None)
    status = market_status(meta)
    is_today = requested_date == current_market_date()

    if exact_row:
        final_close_available = not (
            is_today and status["market_state"] in {"PRE", "REGULAR"}
        )

        result = {
            "ticker": ticker,
            "company_name": meta.get("longName") or meta.get("shortName"),
            "requested_date": requested_date.isoformat(),
            "trading_date": exact_row["date"].isoformat(),
            "currency": meta.get("currency"),
            "close": exact_row["close"],
            "adjusted_close": exact_row["adjusted_close"],
            "open": exact_row["open"],
            "high": exact_row["high"],
            "low": exact_row["low"],
            "volume": exact_row["volume"],
            "final_close_available": final_close_available,
            "source": "Yahoo Finance chart API",
            **status,
        }
    else:
        previous_rows = [row for row in rows if row["date"] < requested_date]
        previous_row = previous_rows[-1] if previous_rows else None
        result = {
            "ticker": ticker,
            "company_name": meta.get("longName") or meta.get("shortName"),
            "requested_date": requested_date.isoformat(),
            "currency": meta.get("currency"),
            "final_close_available": False,
            "source": "Yahoo Finance chart API",
            "message": "No trading data was returned for the requested date.",
            **status,
        }

        if previous_row:
            result.update({
                "previous_trading_date": previous_row["date"].isoformat(),
                "previous_close": previous_row["close"],
                "previous_adjusted_close": previous_row["adjusted_close"],
            })

    print(f"Tool Result: {json.dumps(result, indent=2)}")
    print("---")
    return result

# Calculates return between two prices (defaults to adjusted closing)
def get_stock_return_tool(inputs):
    print("\n--- TOOL CALL: get_stock_return ---")
    print(f"Tool input: {json.dumps(inputs, indent=2)}")

    try:
        ticker = normalize_ticker(inputs.get("ticker"))
        end_date = resolve_date(inputs.get("end_date") or inputs.get("date"))
        price_field = parse_price_type(inputs.get("price_type"), "adjusted")
        period_days = inputs.get("period_days")
        requested_start = (
            resolve_date(inputs.get("start_date"))
            if inputs.get("start_date")
            else None
        )

        if period_days is not None and requested_start is None:
            requested_start = end_date - timedelta(days=int(period_days))
    except Exception as exc:
        result = error_result(f"Invalid tool input: {exc}")
        print(f"Tool Result: {result}")
        print("---")
        return result

    if not ticker:
        result = error_result("Missing ticker symbol.")
        print(f"Tool Result: {result}")
        print("---")
        return result

    if end_date > current_market_date():
        result = error_result(
            "End date is in the future.",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    if requested_start and requested_start > end_date:
        result = error_result(
            "start_date must be on or before end_date.",
            ticker=ticker,
            start_date=requested_start.isoformat(),
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    history_start = requested_start or (end_date - timedelta(days=14))

    try:
        meta, rows = load_history(ticker, history_start, end_date)
        status = market_status(meta)
    except Exception as exc:
        result = error_result(
            f"Could not fetch Yahoo Finance data: {exc}",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    end_row = last_row_on_or_before(rows, end_date)
    if not end_row:
        result = error_result(
            "No trading data was returned on or before the requested end date.",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    if requested_start:
        start_row = first_row_on_or_after(rows, requested_start)
    else:
        previous_rows = [row for row in rows if row["date"] < end_row["date"]]
        start_row = previous_rows[-1] if previous_rows else None

    if not start_row or start_row["date"] >= end_row["date"]:
        result = error_result(
            "Not enough trading data to calculate a return.",
            ticker=ticker,
            requested_start_date=(
                requested_start.isoformat() if requested_start else None
            ),
            requested_end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    start_price = row_price(start_row, price_field)
    end_price = row_price(end_row, price_field)
    if not start_price or not end_price:
        result = error_result(
            f"Missing {price_label(price_field)} price data for return.",
            ticker=ticker,
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    return_decimal = (end_price / start_price) - 1
    result = {
        **summarize_data_source(ticker, meta),
        "metric": "return",
        "price_type": price_label(price_field),
        "requested_start_date": requested_start.isoformat() if requested_start else None,
        "requested_end_date": end_date.isoformat(),
        "start": row_to_output(start_row, price_field),
        "end": row_to_output(end_row, price_field),
        "return_decimal": return_decimal,
        "return_percent": return_decimal * 100,
        "holding_period_calendar_days": (
            end_row["date"] - start_row["date"]
        ).days,
        "final_end_close_available": final_close_available_for_date(
            end_row["date"],
            status,
        ),
        **status,
    }

    print(f"Tool Result: {json.dumps(result, indent=2)}")
    print("---")
    return result

# Calculates an X-trading-day simple moving average
def get_moving_average_tool(inputs):
    print("\n--- TOOL CALL: get_moving_average ---")
    print(f"Tool input: {json.dumps(inputs, indent=2)}")

    try:
        ticker = normalize_ticker(inputs.get("ticker"))
        window_days = int(inputs.get("window_days") or inputs.get("days") or 20)
        end_date = resolve_date(inputs.get("end_date") or inputs.get("date"))
        price_field = parse_price_type(inputs.get("price_type"), "adjusted")
    except Exception as exc:
        result = error_result(f"Invalid tool input: {exc}")
        print(f"Tool Result: {result}")
        print("---")
        return result

    if not ticker:
        result = error_result("Missing ticker symbol.")
        print(f"Tool Result: {result}")
        print("---")
        return result

    if window_days < 1:
        result = error_result("window_days must be at least 1.", ticker=ticker)
        print(f"Tool Result: {result}")
        print("---")
        return result

    if end_date > current_market_date():
        result = error_result(
            "End date is in the future.",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    lookback_days = max(window_days * 3, window_days + 20, 30)
    history_start = end_date - timedelta(days=lookback_days)

    try:
        meta, rows = load_history(ticker, history_start, end_date)
        status = market_status(meta)
    except Exception as exc:
        result = error_result(
            f"Could not fetch Yahoo Finance data: {exc}",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    usable_rows = [
        row for row in rows
        if row["date"] <= end_date and row_price(row, price_field) is not None
    ]
    selected_rows = usable_rows[-window_days:]

    if len(selected_rows) < window_days:
        result = error_result(
            "Not enough trading data to calculate the moving average.",
            ticker=ticker,
            requested_window_days=window_days,
            prices_available=len(selected_rows),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    prices = [row_price(row, price_field) for row in selected_rows]
    moving_average = sum(prices) / len(prices)
    result = {
        **summarize_data_source(ticker, meta),
        "metric": "simple_moving_average",
        "price_type": price_label(price_field),
        "window_trading_days": window_days,
        "requested_end_date": end_date.isoformat(),
        "start_trading_date": selected_rows[0]["date"].isoformat(),
        "end_trading_date": selected_rows[-1]["date"].isoformat(),
        "moving_average": moving_average,
        "latest_price_in_average": prices[-1],
        "final_end_close_available": final_close_available_for_date(
            selected_rows[-1]["date"],
            status,
        ),
        **status,
    }

    print(f"Tool Result: {json.dumps(result, indent=2)}")
    print("---")
    return result

# Calculates rolling volatility from daily returns, then annualizes it with sqrt(252)
def get_volatility_tool(inputs):
    print("\n--- TOOL CALL: get_volatility ---")
    print(f"Tool input: {json.dumps(inputs, indent=2)}")

    try:
        ticker = normalize_ticker(inputs.get("ticker"))
        window_days = int(inputs.get("window_days") or inputs.get("days") or 30)
        end_date = resolve_date(inputs.get("end_date") or inputs.get("date"))
        price_field = parse_price_type(inputs.get("price_type"), "adjusted")
    except Exception as exc:
        result = error_result(f"Invalid tool input: {exc}")
        print(f"Tool Result: {result}")
        print("---")
        return result

    if not ticker:
        result = error_result("Missing ticker symbol.")
        print(f"Tool Result: {result}")
        print("---")
        return result

    if window_days < 2:
        result = error_result(
            "window_days must be at least 2 for volatility.",
            ticker=ticker,
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    if end_date > current_market_date():
        result = error_result(
            "End date is in the future.",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    lookback_days = max((window_days + 1) * 3, window_days + 30, 60)
    history_start = end_date - timedelta(days=lookback_days)

    try:
        meta, rows = load_history(ticker, history_start, end_date)
        status = market_status(meta)
    except Exception as exc:
        result = error_result(
            f"Could not fetch Yahoo Finance data: {exc}",
            ticker=ticker,
            end_date=end_date.isoformat(),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    usable_rows = [
        row for row in rows
        if row["date"] <= end_date and row_price(row, price_field) is not None
    ]
    selected_rows = usable_rows[-(window_days + 1):]

    if len(selected_rows) < window_days + 1:
        result = error_result(
            "Not enough trading data to calculate volatility.",
            ticker=ticker,
            requested_window_days=window_days,
            prices_available=len(selected_rows),
        )
        print(f"Tool Result: {result}")
        print("---")
        return result

    prices = [row_price(row, price_field) for row in selected_rows]
    daily_returns = [
        (prices[idx] / prices[idx - 1]) - 1
        for idx in range(1, len(prices))
    ]
    daily_volatility = stdev(daily_returns)
    annualized_volatility = daily_volatility * sqrt(252)

    result = {
        **summarize_data_source(ticker, meta),
        "metric": "rolling_volatility",
        "price_type": price_label(price_field),
        "window_trading_days": window_days,
        "requested_end_date": end_date.isoformat(),
        "start_trading_date": selected_rows[1]["date"].isoformat(),
        "end_trading_date": selected_rows[-1]["date"].isoformat(),
        "daily_volatility_decimal": daily_volatility,
        "daily_volatility_percent": daily_volatility * 100,
        "annualized_volatility_decimal": annualized_volatility,
        "annualized_volatility_percent": annualized_volatility * 100,
        "annualization_trading_days": 252,
        "final_end_close_available": final_close_available_for_date(
            selected_rows[-1]["date"],
            status,
        ),
        **status,
    }

    print(f"Tool Result: {json.dumps(result, indent=2)}")
    print("---")
    return result


datetime_tool_spec = {
    "name": "get_today_date",
    "description": "Returns today's U.S. market date in YYYY-MM-DD format.",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {},
            "required": [],
        }
    },
}

stock_price_tool_spec = {
    "name": "get_stock_price",
    "description": (
        "Gets stock price data from Yahoo Finance. Use this for current, latest, "
        "or closing prices. Returns both adjusted and unadjusted closing prices "
        "when available. If the user says today and no date is supplied, the tool "
        "resolves today using America/New_York market time."
    ),
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": (
                        "Ticker symbol or common company name, e.g. NVDA, NVIDIA, "
                        "AAPL, Apple."
                    ),
                },
                "date": {
                    "type": "string",
                    "description": (
                        "Optional date in YYYY-MM-DD format. Leave this blank if "
                        "the user says today."
                    ),
                },
            },
            "required": ["ticker"],
        }
    },
}

stock_return_tool_spec = {
    "name": "get_stock_return",
    "description": (
        "Calculates a stock return over a date range using Yahoo Finance prices. "
        "Use this for daily returns, percent returns, Y-day returns, or returns "
        "between two dates. Defaults to adjusted prices unless the user asks for "
        "unadjusted returns."
    ),
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Ticker symbol or common company name.",
                },
                "start_date": {
                    "type": "string",
                    "description": "Optional start date in YYYY-MM-DD format.",
                },
                "end_date": {
                    "type": "string",
                    "description": (
                        "Optional end date in YYYY-MM-DD format. Leave blank "
                        "for today."
                    ),
                },
                "period_days": {
                    "type": "integer",
                    "description": (
                        "Optional calendar days to look back from end_date, "
                        "e.g. 30 for a 30-day return."
                    ),
                },
                "price_type": {
                    "type": "string",
                    "description": "Either 'adjusted' or 'unadjusted'.",
                },
            },
            "required": ["ticker"],
        }
    },
}

moving_average_tool_spec = {
    "name": "get_moving_average",
    "description": (
        "Calculates an X-trading-day simple moving average for a stock using "
        "Yahoo Finance close prices. Defaults to adjusted prices unless the user "
        "asks for unadjusted prices."
    ),
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Ticker symbol or common company name.",
                },
                "window_days": {
                    "type": "integer",
                    "description": "Number of trading days in the moving average.",
                },
                "end_date": {
                    "type": "string",
                    "description": (
                        "Optional ending date in YYYY-MM-DD format. Leave blank "
                        "for today."
                    ),
                },
                "price_type": {
                    "type": "string",
                    "description": "Either 'adjusted' or 'unadjusted'.",
                },
            },
            "required": ["ticker", "window_days"],
        }
    },
}

volatility_tool_spec = {
    "name": "get_volatility",
    "description": (
        "Calculates rolling historical volatility from daily returns over an "
        "X-trading-day window. Returns daily and annualized volatility. Defaults "
        "to adjusted prices unless the user asks for unadjusted prices."
    ),
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Ticker symbol or common company name.",
                },
                "window_days": {
                    "type": "integer",
                    "description": (
                        "Number of daily returns in the volatility window, e.g. "
                        "30 for 30-day rolling volatility."
                    ),
                },
                "end_date": {
                    "type": "string",
                    "description": (
                        "Optional ending date in YYYY-MM-DD format. Leave blank "
                        "for today."
                    ),
                },
                "price_type": {
                    "type": "string",
                    "description": "Either 'adjusted' or 'unadjusted'.",
                },
            },
            "required": ["ticker", "window_days"],
        }
    },
}

tool_config = {
    "tools": [
        {"toolSpec": datetime_tool_spec},
        {"toolSpec": stock_price_tool_spec},
        {"toolSpec": stock_return_tool_spec},
        {"toolSpec": moving_average_tool_spec},
        {"toolSpec": volatility_tool_spec},
    ],
    "toolChoice": {"auto": {}},
}


def run_tool(name, inputs):
    if name == "get_today_date":
        return get_today_date_tool()
    if name == "get_stock_price":
        return get_stock_price_tool(inputs)
    if name == "get_stock_return":
        return get_stock_return_tool(inputs)
    if name == "get_moving_average":
        return get_moving_average_tool(inputs)
    if name == "get_volatility":
        return get_volatility_tool(inputs)
    raise ValueError(f"Unknown tool: {name}")


def system_prompt():
    today = current_market_date_text()
    return (
        f"Today's U.S. market date is {today} in America/New_York. "
        "Use tools for stock prices. Do not invent market data. "
        "When the user asks for today's closing price, call get_stock_price. "
        "Use get_stock_return for stock returns, get_moving_average for X-day "
        "moving averages, and get_volatility for rolling or historical "
        "volatility. Prefer adjusted prices for returns, moving averages, and "
        "volatility unless the user asks for unadjusted prices. "
        "If the tool says final_close_available is false, explain that the final "
        "closing price is not available and report the latest or previous price "
        "provided by the tool."
    )

# triggered after user inputs
def ask_bedrock(prompt):
    client = get_bedrock_client()
    messages = [
        {
            "role": "user",
            "content": [{"text": prompt}],
        }
    ]

    print(f"\nUser: {prompt}")
    print(f"System date context: {current_market_date_text()} America/New_York")
    print("Sending to Bedrock...")

    while True:
        response = client.converse(
            modelId=MODEL_ID,
            system=[{"text": system_prompt()}],
            messages=messages,
            toolConfig=tool_config, # LLM sees the available tools here
        )

        output_msg = response["output"]["message"]
        messages.append(output_msg)

        # loop through the tools that LLM finds
        tool_uses = [
            block["toolUse"]
            for block in output_msg["content"]
            if "toolUse" in block
        ]

        if tool_uses:
            tool_results = []
            for tool_use in tool_uses:
                print(f"\nModel requested tool: {tool_use['name']}")
                print(f"Tool input: {json.dumps(tool_use['input'], indent=2)}")

                try:
                    result_data = run_tool(tool_use["name"], tool_use["input"])
                    status = "success"
                except Exception as exc:
                    result_data = {"error": str(exc)}
                    status = "error"

                tool_results.append({
                    "toolResult": {
                        "toolUseId": tool_use["toolUseId"],
                        "content": [{"json": result_data}],
                        "status": status,
                    }
                })

            messages.append({"role": "user", "content": tool_results})
            print("\nSending tool results back to model...")
            continue

        final_text = next(
            (block["text"] for block in output_msg["content"] if "text" in block),
            "",
        )
        return final_text


if __name__ == "__main__":
    user_prompt = input("Ask the stock agent: ")
    answer = ask_bedrock(user_prompt)
    print(f"\nFinal Answer:\n{answer}")
