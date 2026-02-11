"""
SNIPER FRAMEWORK — FLASK-SOCKETIO REAL-TIME CHART SERVER
Serves the candlestick chart UI and streams live bar updates over WebSocket.

REST endpoints:
  GET /              → Serve chart HTML
  GET /api/symbols   → Available symbols
  GET /api/data      → Historical OHLCV + indicators + signals (JSON)

WebSocket namespace  /chart:
  client → subscribe   {symbol, timeframe}   start streaming
  client → unsubscribe                        stop streaming
  server → candle_update   latest bar + indicators every 3 s
  server → regime_change   when regime label changes
  server → signal_fired    when a confirmed meta-label signal triggers

Usage:
  python server.py          (or use run_chart.py which wraps this)
"""

# ── eventlet monkey-patch MUST come before any other import ──────────────
import eventlet
eventlet.monkey_patch()

import os
import sys
import time
import traceback
from datetime import datetime

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit, Namespace

# Add project root to path so "from config import …" works
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import STRATEGY
from data.yfinance_provider import YFinanceProvider
from strategy.core_engine import run_strategy

# ─── Flask + SocketIO setup ──────────────────────────────────────────────
app = Flask(__name__, static_folder=".")
app.config["SECRET_KEY"] = "sniper-live-chart"
CORS(app)
socketio = SocketIO(
    app,
    async_mode="eventlet",
    cors_allowed_origins="*",
    ping_interval=10,
    ping_timeout=20,
)

# ─── Symbols ─────────────────────────────────────────────────────────────
SYMBOLS = [
    "NIFTY", "BANKNIFTY", "RELIANCE", "TCS",
    "INFY", "HDFCBANK", "ICICIBANK", "SBIN",
]

# ─── Subscription registry ───────────────────────────────────────────────
#   sid → { "symbol": str, "timeframe": str, "greenlet": eventlet.GreenThread }
_subscriptions: dict = {}


# ╔══════════════════════════════════════════════════════════════════════════
# ║  REST ENDPOINTS
# ╚══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the chart HTML page."""
    here = os.path.dirname(os.path.abspath(__file__))
    return send_from_directory(here, "sniper_chart.html")


@app.route("/api/symbols")
def api_symbols():
    return jsonify({"symbols": SYMBOLS, "timestamp": _now()})


@app.route("/api/data")
def api_data():
    """Return full history: OHLCV + indicators + signals as JSON."""
    symbol = request.args.get("symbol", "NIFTY").upper()
    bars = int(request.args.get("bars", 200))
    timeframe = request.args.get("timeframe", "5m")

    if symbol not in SYMBOLS:
        return jsonify({"error": f"Unknown symbol: {symbol}", "available": SYMBOLS}), 400

    try:
        df = _fetch_and_process(symbol, timeframe, bars)
        data = _df_to_records(df)

        sig_df = df[df["signal"] != 0]
        return jsonify({
            "symbol": symbol,
            "timeframe": timeframe,
            "bars": len(data),
            "data": data,
            "timestamp": _now(),
            "stats": {
                "total_bars": len(df),
                "signals": len(sig_df),
                "long_signals": int((sig_df["signal"] == 1).sum()) if len(sig_df) else 0,
                "short_signals": int((sig_df["signal"] == -1).sum()) if len(sig_df) else 0,
                "last_price": float(df["close"].iloc[-1]),
            },
            "config": {
                "ema_fast": STRATEGY["ema_fast"],
                "ema_slow": STRATEGY["ema_slow"],
                "ema_trend": STRATEGY["ema_trend"],
                "rsi_period": STRATEGY["rsi_period"],
            },
        })
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "timestamp": _now()})


# ╔══════════════════════════════════════════════════════════════════════════
# ║  WEBSOCKET  /chart  NAMESPACE
# ╚══════════════════════════════════════════════════════════════════════════

class ChartNamespace(Namespace):
    """Handles subscribe / unsubscribe on the /chart namespace."""

    def on_connect(self):
        sid = request.sid
        print(f"[WS] Client connected: {sid}")
        emit("connection_ack", {"status": "connected", "timestamp": _now()})

    def on_disconnect(self):
        sid = request.sid
        self._stop_stream(sid)
        print(f"[WS] Client disconnected: {sid}")

    # ── subscribe ────────────────────────────────────────────────────────
    def on_subscribe(self, payload):
        sid = request.sid
        symbol = (payload.get("symbol") or "NIFTY").upper()
        timeframe = payload.get("timeframe") or "5m"

        # Stop any existing stream for this client first
        self._stop_stream(sid)

        print(f"[WS] {sid} subscribing to {symbol}@{timeframe}")

        # Spawn a background greenlet that streams candle updates
        g = eventlet.spawn(self._stream_loop, sid, symbol, timeframe)
        _subscriptions[sid] = {
            "symbol": symbol,
            "timeframe": timeframe,
            "greenlet": g,
        }

    # ── unsubscribe ──────────────────────────────────────────────────────
    def on_unsubscribe(self, _payload=None):
        sid = request.sid
        self._stop_stream(sid)
        print(f"[WS] {sid} unsubscribed")

    # ── internal: streaming loop ─────────────────────────────────────────
    def _stream_loop(self, sid: str, symbol: str, timeframe: str):
        """
        Background loop: every 3 s fetch latest data, run strategy,
        emit the last bar.  Detect regime changes and new signals.
        """
        prev_regime = None
        prev_signal_count = 0
        retry_backoff = 0          # seconds to sleep on rate-limit

        while sid in _subscriptions:
            try:
                if retry_backoff:
                    eventlet.sleep(retry_backoff)
                    retry_backoff = 0

                df = _fetch_and_process(symbol, timeframe, bars=250)

                if df.empty:
                    eventlet.sleep(3)
                    continue

                last = df.iloc[-1]
                bar = _row_to_dict(df.index[-1], last)

                # ── emit candle_update ───────────────────────────────
                socketio.emit(
                    "candle_update", bar,
                    namespace="/chart", to=sid,
                )

                # ── detect regime change ─────────────────────────────
                cur_regime = bar.get("regime")
                if prev_regime is not None and cur_regime != prev_regime:
                    socketio.emit(
                        "regime_change",
                        {"old": prev_regime, "new": cur_regime, "timestamp": _now()},
                        namespace="/chart", to=sid,
                    )
                prev_regime = cur_regime

                # ── detect new signal ────────────────────────────────
                sig_count = int((df["signal"] != 0).sum())
                if sig_count > prev_signal_count and prev_signal_count > 0:
                    # Find the newest signal row
                    sig_rows = df[df["signal"] != 0]
                    newest = sig_rows.iloc[-1]
                    socketio.emit(
                        "signal_fired",
                        _row_to_dict(sig_rows.index[-1], newest),
                        namespace="/chart", to=sid,
                    )
                prev_signal_count = sig_count

            except Exception as exc:
                msg = str(exc).lower()
                if "rate" in msg or "limit" in msg or "429" in msg:
                    print(f"[WS] Rate-limited on {symbol}, backing off 10 s")
                    retry_backoff = 10
                else:
                    print(f"[WS] Stream error for {sid}: {exc}")

            eventlet.sleep(3)

    # ── internal helpers ─────────────────────────────────────────────────
    @staticmethod
    def _stop_stream(sid: str):
        sub = _subscriptions.pop(sid, None)
        if sub and sub.get("greenlet"):
            sub["greenlet"].kill()


socketio.on_namespace(ChartNamespace("/chart"))


# ╔══════════════════════════════════════════════════════════════════════════
# ║  HELPERS
# ╚══════════════════════════════════════════════════════════════════════════

def _now() -> str:
    return datetime.now().isoformat()


def _fetch_and_process(symbol: str, timeframe: str, bars: int = 200) -> pd.DataFrame:
    """Fetch OHLCV via yfinance provider, run strategy pipeline."""
    provider = YFinanceProvider()
    df = provider.fetch(symbol=symbol, timeframe=timeframe, bars=bars)
    if df.empty:
        return df
    df = run_strategy(df)
    return df


def _row_to_dict(idx, row) -> dict:
    """Convert a single DataFrame row to a JSON-safe dict."""
    bar: dict = {
        "datetime": idx.isoformat() if hasattr(idx, "isoformat") else str(idx),
        "timestamp": int(idx.timestamp() * 1000) if hasattr(idx, "timestamp") else 0,
        "open": float(row["open"]),
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "volume": int(row["volume"]),
    }
    for col in ("ema_fast", "ema_slow", "ema_trend", "rsi", "atr", "vol_ratio", "ml_score"):
        if col in row.index and pd.notna(row[col]):
            bar[col] = float(row[col])
    if "signal" in row.index:
        v = int(row["signal"])
        if v != 0:
            bar["signal"] = "LONG" if v == 1 else "SHORT"
            bar["signal_value"] = v
    if "regime" in row.index:
        bar["regime"] = str(row["regime"])
    if "shock_detected" in row.index:
        bar["shock_detected"] = bool(row["shock_detected"])
    # every emit must carry a server timestamp
    bar["server_ts"] = _now()
    return bar


def _df_to_records(df: pd.DataFrame) -> list:
    """Convert full DataFrame to list of bar dicts."""
    return [_row_to_dict(idx, row) for idx, row in df.iterrows()]


# ╔══════════════════════════════════════════════════════════════════════════
# ║  MAIN
# ╚══════════════════════════════════════════════════════════════════════════

def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   SNIPER FRAMEWORK — REAL-TIME CHART  (WebSocket)       ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print("  Chart live at   http://localhost:5000")
    print("  REST API        http://localhost:5000/api/data")
    print("  WebSocket       ws://localhost:5000/chart")
    print()
    print("  Press Ctrl+C to stop")
    print()

    socketio.run(app, host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()
