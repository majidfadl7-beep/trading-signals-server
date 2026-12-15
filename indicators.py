import numpy as np
import pandas as pd


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3) -> tuple[pd.Series, pd.Series]:
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0, np.nan)
    stoch_k = ((close - lowest_low) / denom) * 100.0
    stoch_k = stoch_k.fillna(50.0)
    stoch_d = stoch_k.rolling(window=d_period, min_periods=1).mean()
    return stoch_k, stoch_d


def _bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0) -> tuple[pd.Series, pd.Series]:
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std()
    lower = mid - (std_mult * std)
    upper = mid + (std_mult * std)
    return lower, upper


def _supertrend(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, multiplier: float = 3.0) -> pd.Series:
    """
    يعيد سلسلة بقيمة 1 للاتجاه الصاعد و -1 للاتجاه الهابط.
    """
    atr = _atr(high, low, close, period=period)
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + (multiplier * atr)
    lower_basic = hl2 - (multiplier * atr)

    n = len(close)
    final_upper = np.zeros(n, dtype=float)
    final_lower = np.zeros(n, dtype=float)
    direction = np.ones(n, dtype=int)

    for i in range(n):
        if i == 0 or np.isnan(upper_basic.iloc[i]) or np.isnan(lower_basic.iloc[i]):
            final_upper[i] = upper_basic.iloc[i] if not np.isnan(upper_basic.iloc[i]) else close.iloc[i]
            final_lower[i] = lower_basic.iloc[i] if not np.isnan(lower_basic.iloc[i]) else close.iloc[i]
            direction[i] = 1
            continue

        # الحد العلوي النهائي
        if upper_basic.iloc[i] < final_upper[i - 1] or close.iloc[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper_basic.iloc[i]
        else:
            final_upper[i] = final_upper[i - 1]

        # الحد السفلي النهائي
        if lower_basic.iloc[i] > final_lower[i - 1] or close.iloc[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower_basic.iloc[i]
        else:
            final_lower[i] = final_lower[i - 1]

        # تحديد الاتجاه
        if direction[i - 1] == -1 and close.iloc[i] > final_upper[i - 1]:
            direction[i] = 1
        elif direction[i - 1] == 1 and close.iloc[i] < final_lower[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    return pd.Series(direction, index=close.index)


def analyze_candles(df: pd.DataFrame, symbol: str, timeframe: str, min_score: int = 7) -> dict | None:
    """
    يستقبل DataFrame بالأعمدة: timestamp, open, high, low, close, volume
    ويعيد إشارة صفقة إذا بلغت نقاط الشراء أو البيع الحد المطلوب.
    """
    if df is None or len(df) < 210:
        return None

    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    if len(df) < 210:
        return None

    df["ema_20"] = _ema(df["close"], 20)
    df["ema_50"] = _ema(df["close"], 50)
    df["ema_200"] = _ema(df["close"], 200)
    df["rsi"] = _rsi(df["close"], 14)
    df["atr"] = _atr(df["high"], df["low"], df["close"], 14)
    df["macd"], df["macd_signal"] = _macd(df["close"], 12, 26, 9)
    df["stoch_k"], df["stoch_d"] = _stochastic(df["high"], df["low"], df["close"], 14, 3)
    df["bb_lower"], df["bb_upper"] = _bollinger_bands(df["close"], 20, 2.0)
    df["supertrend_dir"] = _supertrend(df["high"], df["low"], df["close"], 10, 3.0)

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
    if last["supertrend_dir"] == 1:
        buy_score += 2
        buy_reasons.append("SuperTrend صاعد")
    if prev["rsi"] < 30 and last["rsi"] >= 30:
        buy_score += 2
        buy_reasons.append("خروج RSI من التشبع البيعي")
    elif 35 <= last["rsi"] <= 65 and last["rsi"] > prev["rsi"]:
        buy_score += 1
        buy_reasons.append(f"RSI ({last['rsi']:.1f}) صاعد")
    if not pd.isna(last["macd"]) and not pd.isna(last["macd_signal"]):
        if last["macd"] > last["macd_signal"] and prev["macd"] <= prev["macd_signal"]:
            buy_score += 2
            buy_reasons.append("تقاطع MACD إيجابي")
        elif last["macd"] > last["macd_signal"]:
            buy_score += 1
            buy_reasons.append("MACD فوق Signal")
    if last["stoch_k"] > last["stoch_d"] and prev["stoch_k"] <= prev["stoch_d"] and last["stoch_k"] < 80:
        buy_score += 1
        buy_reasons.append("تقاطع Stochastic إيجابي")
    if not pd.isna(last["bb_lower"]) and close_price <= last["bb_lower"] * 1.002:
        buy_score += 1
        buy_reasons.append("قرب Bollinger السفلي")

    # --- تقييم البيع (10 نقاط) ---
    if close_price < last["ema_200"]:
        sell_score += 2
        sell_reasons.append("تحت EMA 200")
    if last["ema_20"] < last["ema_50"]:
        sell_score += 1
        sell_reasons.append("EMA 20 < EMA 50")
    if last["supertrend_dir"] == -1:
        sell_score += 2
        sell_reasons.append("SuperTrend هابط")
    if prev["rsi"] > 70 and last["rsi"] <= 70:
        sell_score += 2
        sell_reasons.append("خروج RSI من التشبع الشرائي")
    elif 35 <= last["rsi"] <= 65 and last["rsi"] < prev["rsi"]:
        sell_score += 1
        sell_reasons.append(f"RSI ({last['rsi']:.1f}) هابط")
    if not pd.isna(last["macd"]) and not pd.isna(last["macd_signal"]):
        if last["macd"] < last["macd_signal"] and prev["macd"] >= prev["macd_signal"]:
            sell_score += 2
            sell_reasons.append("تقاطع MACD سلبي")
        elif last["macd"] < last["macd_signal"]:
            sell_score += 1
            sell_reasons.append("MACD تحت Signal")
    if last["stoch_k"] < last["stoch_d"] and prev["stoch_k"] >= prev["stoch_d"] and last["stoch_k"] > 20:
        sell_score += 1
        sell_reasons.append("تقاطع Stochastic سلبي")
    if not pd.isna(last["bb_upper"]) and close_price >= last["bb_upper"] * 0.998:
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
