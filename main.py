import asyncio
import json
import logging
import os
from datetime import datetime, timezone

import httpx
import pandas as pd
import websockets
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from indicators import analyze_candles
from notifier import init_firebase, send_signal_notification

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("trading-server")

TWELVE_DATA_API_KEY = os.getenv("TWELVE_DATA_API_KEY", "")
TIMEFRAME = os.getenv("TIMEFRAME", "5min")
MIN_SCORE = int(os.getenv("MIN_SCORE", "7"))

# الأصول المطلوبة (يمكن تعديل NDX إلى QQQ حسب باقتك في Twelve Data)
SYMBOLS = ["XAU/USD", "BTC/USD", "EUR/USD", "GBP/USD", "NDX"]

# تخزين الشموع وآخر وقت إشعار لكل أصل لمنع التكرار
candles_store: dict[str, pd.DataFrame] = {}
last_alerted_candle: dict[str, str] = {}
latest_signals: list[dict] = []

app = FastAPI(title="Trading Signals Backend")


def _interval_seconds(tf: str) -> int:
    mapping = {
        "1min": 60,
        "5min": 300,
        "15min": 900,
        "30min": 1800,
        "1h": 3600,
        "4h": 14400,
    }
    return mapping.get(tf.lower(), 300)


async def fetch_initial_history(symbol: str, interval: str = "5min", outputsize: int = 250) -> pd.DataFrame:
    if not TWELVE_DATA_API_KEY:
        return pd.DataFrame()

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY,
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(url, params=params)
        data = resp.json()

    values = data.get("values")
    if not values:
        logger.warning("No historical candles for %s: %s", symbol, data.get("message", data))
        return pd.DataFrame()

    df = pd.DataFrame(values)
    # Twelve Data تعيد الأحدث أولاً؛ نعكس الترتيب ليكون من الأقدم للأحدث
    df = df.iloc[::-1].reset_index(drop=True)
    df.rename(columns={"datetime": "timestamp"}, inplace=True)
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def update_candle_with_tick(symbol: str, price: float, tick_ts: float, interval: str) -> str | None:
    """
    يحدّث الشمعة الحالية بالـ Tick الجديد، وإذا بدأت شمعة جديدة يُعيد طابع الشمعة المغلقة للتقييم.
    """
    df = candles_store.get(symbol)
    if df is None or df.empty:
        return None

    bucket_sec = _interval_seconds(interval)
    bucket_start = int(tick_ts // bucket_sec) * bucket_sec
    candle_ts_str = datetime.fromtimestamp(bucket_start, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    last_idx = df.index[-1]
    last_ts = str(df.loc[last_idx, "timestamp"])

    closed_candle_ts = None

    if last_ts == candle_ts_str:
        df.loc[last_idx, "close"] = price
        if pd.isna(df.loc[last_idx, "high"]) or price > df.loc[last_idx, "high"]:
            df.loc[last_idx, "high"] = price
        if pd.isna(df.loc[last_idx, "low"]) or price < df.loc[last_idx, "low"]:
            df.loc[last_idx, "low"] = price
    else:
        closed_candle_ts = last_ts
        new_row = {
            "timestamp": candle_ts_str,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 0.0,
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True).tail(300).reset_index(drop=True)
        candles_store[symbol] = df

    return closed_candle_ts


async def evaluate_and_notify(symbol: str, candle_ts: str) -> None:
    if last_alerted_candle.get(symbol) == candle_ts:
        return

    df = candles_store.get(symbol)
    signal = analyze_candles(df, symbol=symbol, timeframe=TIMEFRAME, min_score=MIN_SCORE)
    if signal:
        last_alerted_candle[symbol] = candle_ts
        signal["timestamp"] = candle_ts
        latest_signals.insert(0, signal)
        del latest_signals[50:]
        send_signal_notification(signal)


async def websocket_worker() -> None:
    init_firebase()

    for sym in SYMBOLS:
        hist = await fetch_initial_history(sym, interval=TIMEFRAME, outputsize=250)
        if not hist.empty:
            candles_store[sym] = hist
            logger.info("Loaded %d candles for %s", len(hist), sym)
        await asyncio.sleep(1.0)

    if not TWELVE_DATA_API_KEY:
        logger.warning("TWELVE_DATA_API_KEY is not set. Waiting in idle mode.")
        while True:
            await asyncio.sleep(60)

    ws_url = f"wss://ws.twelvedata.com/v1/quotes/price?apikey={TWELVE_DATA_API_KEY}"

    while True:
        try:
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                subscribe_msg = {
                    "action": "subscribe",
                    "params": {"symbols": ",".join(SYMBOLS)},
                }
                await ws.send(json.dumps(subscribe_msg))
                logger.info("Subscribed to Twelve Data WebSocket for: %s", SYMBOLS)

                async for raw_msg in ws:
                    data = json.loads(raw_msg)
                    if data.get("event") == "price":
                        sym = data.get("symbol")
                        price_raw = data.get("price")
                        if sym in SYMBOLS and price_raw is not None:
                            price = float(price_raw)
                            ts_val = float(data.get("timestamp") or datetime.now(timezone.utc).timestamp())
                            closed_ts = update_candle_with_tick(sym, price, ts_val, TIMEFRAME)
                            if closed_ts:
                                await evaluate_and_notify(sym, closed_ts)
        except Exception as exc:
            logger.error("WebSocket error: %s. Reconnecting in 5s...", exc)
            await asyncio.sleep(5)


@app.on_event("startup")
async def on_startup() -> None:
    asyncio.create_task(websocket_worker())


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "symbols_loaded": {k: len(v) for k, v in candles_store.items()},
        "recent_signals_count": len(latest_signals),
    }


@app.post("/test-signal")
def test_signal():
    sample = {
        "symbol": "BTC/USD",
        "timeframe": TIMEFRAME,
        "side": "BUY",
        "score": 8,
        "entry": 95000.0,
        "sl": 94200.0,
        "tp1": 96200.0,
        "tp2": 97400.0,
        "reasons": "فوق EMA 200 | SuperTrend صاعد | تقاطع MACD إيجابي",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    sent = send_signal_notification(sample)
    return {"notification_sent": sent, "signal": sample}


@app.get("/signals")
def get_signals(test: bool = False):
    if test and not latest_signals:
        sample = {
            "symbol": "XAU/USD",
            "timeframe": TIMEFRAME,
            "side": "BUY",
            "score": 8,
            "entry": 2650.40,
            "sl": 2638.00,
            "tp1": 2668.00,
            "tp2": 2685.00,
            "reasons": "فوق EMA 200 | SuperTrend صاعد | تقاطع MACD إيجابي",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        return {"signals": [sample]}
    return {"signals": latest_signals}


@app.get("/", response_class=HTMLResponse)
def web_app():
    return """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#0d1117" />
  <title>تنبيهات الصفقات اللحظية</title>
  <style>
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; padding: 14px; }
    .top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
    h1 { font-size: 18px; margin: 0; }
    .btns button { background: #161b22; color: #58a6ff; border: 1px solid #30363d; border-radius: 8px; padding: 6px 12px; cursor: pointer; margin-right: 6px; }
    .status { color: #8b949e; font-size: 12px; margin-bottom: 10px; }
    .filters { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 8px; margin-bottom: 8px; }
    .chip { background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 999px; padding: 6px 12px; font-size: 13px; cursor: pointer; white-space: nowrap; }
    .chip.active { background: #00e676; color: #0d1117; border-color: #00e676; font-weight: bold; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 14px; padding: 14px; margin-bottom: 12px; }
    .card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
    .badge-buy { background: rgba(0,230,118,0.16); color: #00e676; padding: 4px 10px; border-radius: 8px; font-weight: bold; font-size: 13px; }
    .badge-sell { background: rgba(255,82,82,0.16); color: #ff5252; padding: 4px 10px; border-radius: 8px; font-weight: bold; font-size: 13px; }
    .prices { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; text-align: center; margin-bottom: 10px; }
    .price-box small { display: block; color: #8b949e; font-size: 11px; }
    .price-box strong { font-size: 14px; }
    .reasons { color: #8b949e; font-size: 12px; margin-bottom: 8px; }
    .card-foot { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: #6e7681; }
    .copy-btn { background: transparent; color: #58a6ff; border: none; cursor: pointer; font-size: 13px; }
  </style>
</head>
<body>
  <div class="top">
    <h1>تنبيهات الصفقات اللحظية</h1>
    <div class="btns">
      <button id="btnTest" type="button">تجربة</button>
      <button id="btnRefresh" type="button">تحديث</button>
    </div>
  </div>
  <div id="status" class="status">جاري الاتصال بالسيرفر...</div>
  <div id="symbolFilters" class="filters"></div>
  <div id="scoreFilters" class="filters"></div>
  <div id="list"></div>

  <script>
    var symbols = ["الكل", "XAU/USD", "NDX", "BTC/USD", "EUR/USD", "GBP/USD"];
    var scores = [6, 7, 8];
    var selectedSymbol = "الكل";
    var minScore = 7;
    var allSignals = [];

    function renderFilters() {
      var symEl = document.getElementById("symbolFilters");
      symEl.innerHTML = "";
      for (var i = 0; i < symbols.length; i++) {
        (function(symVal) {
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = selectedSymbol === symVal ? "chip active" : "chip";
          btn.textContent = symVal;
          btn.addEventListener("click", function() {
            selectedSymbol = symVal;
            renderFilters();
            renderList();
          });
          symEl.appendChild(btn);
        })(symbols[i]);
      }

      var scEl = document.getElementById("scoreFilters");
      scEl.innerHTML = "";
      for (var j = 0; j < scores.length; j++) {
        (function(scVal) {
          var sBtn = document.createElement("button");
          sBtn.type = "button";
          sBtn.className = minScore === scVal ? "chip active" : "chip";
          sBtn.textContent = "القوة " + scVal + "/10+";
          sBtn.addEventListener("click", function() {
            minScore = scVal;
            renderFilters();
            renderList();
          });
          scEl.appendChild(sBtn);
        })(scores[j]);
      }
    }

    function filteredList() {
      var out = [];
      for (var i = 0; i < allSignals.length; i++) {
        var item = allSignals[i];
        var okSym = selectedSymbol === "الكل" || (item.symbol || "").toLowerCase() === selectedSymbol.toLowerCase();
        var okScore = Number(item.score || 0) >= minScore;
        if (okSym && okScore) {
          out.push(item);
        }
      }
      return out;
    }

    function copySignal(item) {
      if (!item) return;
      var txt = (item.symbol || "") + " (" + (item.side || "") + ") | Entry: " + item.entry + " | SL: " + item.sl + " | TP1: " + item.tp1 + " | TP2: " + item.tp2;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt);
      }
      alert("تم نسخ تفاصيل الصفقة");
    }

    function renderList() {
      var listEl = document.getElementById("list");
      listEl.innerHTML = "";
      var items = filteredList();
      if (!items.length) {
        var emptyDiv = document.createElement("div");
        emptyDiv.className = "status";
        emptyDiv.style.textAlign = "center";
        emptyDiv.style.padding = "30px";
        emptyDiv.textContent = 'لا توجد صفقات مطابقة حالياً (يمكنك الضغط على "تجربة" لعرض نموذج).';
        listEl.appendChild(emptyDiv);
        return;
      }

      for (var i = 0; i < items.length; i++) {
        (function(s) {
          var isBuy = (s.side || "").toUpperCase() === "BUY";
          var card = document.createElement("div");
          card.className = "card";

          var head = document.createElement("div");
          head.className = "card-head";
          var title = document.createElement("strong");
          title.textContent = (s.symbol || "") + " • " + (s.timeframe || "5min");
          var badge = document.createElement("span");
          badge.className = isBuy ? "badge-buy" : "badge-sell";
          badge.textContent = (isBuy ? "شراء (BUY)" : "بيع (SELL)") + " | " + s.score + "/10";
          head.appendChild(title);
          head.appendChild(badge);
          card.appendChild(head);

          var prices = document.createElement("div");
          prices.className = "prices";
          var boxes = [
            { label: "الدخول", val: s.entry, color: "" },
            { label: "الوقف (SL)", val: s.sl, color: "#ff5252" },
            { label: "هدف 1", val: s.tp1, color: "#00e676" },
            { label: "هدف 2", val: s.tp2, color: "#69f0ae" }
          ];
          for (var k = 0; k < boxes.length; k++) {
            var b = boxes[k];
            var box = document.createElement("div");
            box.className = "price-box";
            var sm = document.createElement("small");
            sm.textContent = b.label;
            var st = document.createElement("strong");
            st.textContent = b.val;
            if (b.color) st.style.color = b.color;
            box.appendChild(sm);
            box.appendChild(st);
            prices.appendChild(box);
          }
          card.appendChild(prices);

          if (s.reasons) {
            var reasonsDiv = document.createElement("div");
            reasonsDiv.className = "reasons";
            reasonsDiv.textContent = s.reasons;
            card.appendChild(reasonsDiv);
          }

          var foot = document.createElement("div");
          foot.className = "card-foot";
          var tsSpan = document.createElement("span");
          tsSpan.textContent = s.timestamp || "";
          var copyBtn = document.createElement("button");
          copyBtn.type = "button";
          copyBtn.className = "copy-btn";
          copyBtn.textContent = "نسخ";
          copyBtn.addEventListener("click", function() {
            copySignal(s);
          });
          foot.appendChild(tsSpan);
          foot.appendChild(copyBtn);
          card.appendChild(foot);

          listEl.appendChild(card);
        })(items[i]);
      }
    }

    function loadSignals(useTest) {
      var statusEl = document.getElementById("status");
      statusEl.textContent = "جاري التحديث...";
      fetch("/signals?test=" + Boolean(useTest))
        .then(function(res) { return res.json(); })
        .then(function(data) {
          allSignals = data.signals || [];
          statusEl.textContent = "متصل بالسيرفر • عدد الإشارات: " + allSignals.length;
          renderList();
        })
        .catch(function() {
          statusEl.textContent = "تعذر الاتصال بالسيرفر، أعد المحاولة.";
        });
    }

    document.getElementById("btnTest").addEventListener("click", function() { loadSignals(true); });
    document.getElementById("btnRefresh").addEventListener("click", function() { loadSignals(false); });

    renderFilters();
    loadSignals(false);
    setInterval(function() { loadSignals(false); }, 15000);
  </script>
</body>
</html>"""
