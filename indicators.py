
import pandas as pd
import pandas_ta as ta


def analyze_candles(df: pd.DataFrame, symbol: str, timeframe: str, min_score: int = 7) -> dict | None:
    """
    يستقبل DataFrame بالأعمدة: timestamp, open, high, low, close, volume
    ويعيد إشارة صفقة إذا بلغت نقاط الشراء أو البيع الحد المطلوب.
    """
    if df is None or len(df) < 210:
        return None

    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)

    if len(df) < 210:
        return None

    # 1. حساب المؤشرات
    df["ema_20"] = ta.ema(df["close"], length=20)
    df["ema_50"] = ta.ema(df["close"], length=50)
    df["ema_200"] = ta.ema(df["close"], length=200)
    df["rsi"] = ta.rsi(df["close"], length=14)
    df["atr"] = ta.atr(df["high"], df["low"], df["close"], length=14)

    macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
    if macd is not None and not macd.empty:
        df["macd"] = macd.iloc[:, 0]
        df["macd_hist"] = macd.iloc[:, 1]
        df["macd_signal"] = macd.iloc[:, 2]

    stoch = ta.stoch(df["high"], df["low"], df["close"], k=14, d=3, smooth_k=3)
    if stoch is not None and not stoch.empty:
        df["stoch_k"] = stoch.iloc[:, 0]
        df["stoch_d"] = stoch.iloc[:, 1]

    bb = ta.bbands(df["close"], length=20, std=2.0)
    if bb is not None and not bb.empty:
        df["bb_lower"] = bb.iloc[:, 0]
        df["bb_mid"] = bb.iloc[:, 1]
        df["bb_upper"] = bb.iloc[:, 2]

    st = ta.supertrend(df["high"], df["low"], df["close"], length=10, multiplier=3.0)
    if st is not None and not st.empty:
        # عمود الاتجاه في pandas_ta يكون عادة 1 للصعود و -1 للهبوط
        df["supertrend_dir"] = st.iloc[:, 1]

    last = df.iloc[-1]
    prev = df.iloc[-2]

    if pd.isna(last["ema_200"]) or pd.isna(last["atr"]) or last["atr"] <= 0:
        return None

    close_price = float(last["close"])
    atr_val = float(last["atr"])

    buy_score = 0
    sell_score = 0
    buy_reasons = []
    sell_reasons = []

    # --- تقييم الشراء (10 نقاط) ---
    if close_price > last["ema_200"]:
        buy_score += 2
        buy_reasons.append("فوق EMA 200")
    if last["ema_20"] > last["ema_50"]:
        buy_score += 1
        buy_reasons.append("EMA 20 > EMA 50")
    if not pd.isna(last.get("supertrend_dir")) and last["supertrend_dir"] == 1:
        buy_score += 2
        buy_reasons.append("SuperTrend صاعد")
    if not pd.isna(last["rsi"]) and 35 <= last["rsi"] <= 65 and last["rsi"] > prev["rsi"]:
        buy_score += 1
        buy_reasons.append(f"RSI ({last['rsi']:.1f}) صاعد")
    elif not pd.isna(last["rsi"]) and prev["rsi"] < 30 and last["rsi"] >= 30:
        buy_score += 2
        buy_reasons.append("خروج RSI من التشبع البيعي")
    if not pd.isna(last.get("macd")) and not pd.isna(last.get("macd_signal")):
        if last["macd"] > last["macd_signal"] and prev["macd"] <= prev["macd_signal"]:
            buy_score += 2
            buy_reasons.append("تقاطع MACD إيجابي")
        elif last["macd"] > last["macd_signal"]:
            buy_score += 1
            buy_reasons.append("MACD فوق Signal")
    if not pd.isna(last.get("stoch_k")) and not pd.isna(last.get("stoch_d")):
        if last["stoch_k"] > last["stoch_d"] and prev["stoch_k"] <= prev["stoch_d"] and last["stoch_k"] < 80:
            buy_score += 1
            buy_reasons.append("تقاطع Stochastic إيجابي")
    if not pd.isna(last.get("bb_lower")) and close_price <= last["bb_lower"] * 1.002:
        buy_score += 1
        buy_reasons.append("قرب Bollinger السفلي")

    # --- تقييم البيع (10 نقاط) ---
    if close_price < last["ema_200"]:
        sell_score += 2
        sell_reasons.append("تحت EMA 200")
    if last["ema_20"] < last["ema_50"]:
        sell_score += 1
        sell_reasons.append("EMA 20 < EMA 50")
    if not pd.isna(last.get("supertrend_dir")) and last["supertrend_dir"] == -1:
        sell_score += 2
        sell_reasons.append("SuperTrend هابط")
    if not pd.isna(last["rsi"]) and 35 <= last["rsi"] <= 65 and last["rsi"] < prev["rsi"]:
        sell_score += 1
        sell_reasons.append(f"RSI ({last['rsi']:.1f}) هابط")
    elif not pd.isna(last["rsi"]) and prev["rsi"] > 70 and last["rsi"] <= 70:
        sell_score += 2
        sell_reasons.append("خروج RSI من التشبع الشرائي")
    if not pd.isna(last.get("macd")) and not pd.isna(last.get("macd_signal")):
        if last["macd"] < last["macd_signal"] and prev["macd"] >= prev["macd_signal"]:
            sell_score += 2
            sell_reasons.append("تقاطع MACD سلبي")
        elif last["macd"] < last["macd_signal"]:
            sell_score += 1
            sell_reasons.append("MACD تحت Signal")
    if not pd.isna(last.get("stoch_k")) and not pd.isna(last.get("stoch_d")):
        if last["stoch_k"] < last["stoch_d"] and prev["stoch_k"] >= prev["stoch_d"] and last["stoch_k"] > 20:
            sell_score += 1
            sell_reasons.append("تقاطع Stochastic سلبي")
    if not pd.isna(last.get("bb_upper")) and close_price >= last["bb_upper"] * 0.998:
        sell_score += 1
        sell_reasons.append("قرب Bollinger العلوي")

    decimals = 2 if any(x in symbol.upper() for x in ["XAU", "BTC", "NDX", "QQQ"]) else 5

    if buy_score >= min_score and buy_score > sell_score:
        sl = close_price - (1.5 * atr_val)
        tp1 = close_price + (2.0 * atr_val)
        tp2 = close_price + (3.0 * atr_val)
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "side": "BUY",
            "score": min(buy_score, 10),
            "entry": round(close_price, decimals),
            "sl": round(sl, decimals),
            "tp1": round(tp1, decimals),
            "tp2": round(tp2, decimals),
            "reasons": " | ".join(buy_reasons),
        }

    if sell_score >= min_score and sell_score > buy_score:
        sl = close_price + (1.5 * atr_val)
        tp1 = close_price - (2.0 * atr_val)
        tp2 = close_price - (3.0 * atr_val)
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "side": "SELL",
            "score": min(sell_score, 10),
            "entry": round(close_price, decimals),
            "sl": round(sl, decimals),
            "tp1": round(tp1, decimals),
            "tp2": round(tp2, decimals),
            "reasons": " | ".join(sell_reasons),
        }

    return None