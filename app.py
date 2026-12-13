import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")

DEFAULT_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "BHARTIARTL", "SBIN",
    "ITC", "LT", "HINDUNILVR", "KOTAKBANK", "AXISBANK", "BAJFINANCE",
    "MARUTI", "SUNPHARMA", "TATAMOTORS", "NTPC", "POWERGRID", "ONGC",
    "TATASTEEL", "ADANIENT", "ADANIPORTS", "ASIANPAINT", "ULTRACEMCO",
    "TITAN", "WIPRO", "HCLTECH", "TECHM", "M&M", "BAJAJFINSV", "JSWSTEEL",
    "COALINDIA", "INDUSINDBK", "HINDALCO", "GRASIM", "CIPLA", "DRREDDY",
    "EICHERMOT", "HEROMOTOCO", "BPCL", "TATACONSUM", "APOLLOHOSP",
    "DIVISLAB", "BRITANNIA", "NESTLEIND", "SBILIFE", "HDFCLIFE", "BEL",
    "TRENT", "ETERNAL",
]

ATR_SL_MULT = 1.5
TARGET_R_MULT = 2.0


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    df = df.copy()
    df["ema20"] = ema(df["close"], 20)
    df["ema50"] = ema(df["close"], 50)
    df["rsi"] = rsi(df["close"])
    df["atr"] = atr(df)
    df["vol_avg"] = df["volume"].rolling(20).mean().shift(1)
    day = df["time"].dt.date
    tp = (df["high"] + df["low"] + df["close"]) / 3
    cum_v = df["volume"].groupby(day).cumsum().replace(0, np.nan)
    df["vwap"] = (tp * df["volume"]).groupby(day).cumsum() / cum_v
    return df


def score_setup(df, allow_short=True):
    if df is None or len(df) < 60:
        return None
    df = add_indicators(df)
    c = df.iloc[-1]
    if pd.isna(c["ema50"]) or pd.isna(c["vol_avg"]) or pd.isna(c["atr"]) or c["atr"] <= 0:
        return None

    prev = df.iloc[-21:-1]
    recent = df.iloc[-4:]
    rng = c["high"] - c["low"]
    body = abs(c["close"] - c["open"])
    strong = rng > 0 and body / rng >= 0.5
    vol_ratio = c["volume"] / c["vol_avg"] if c["vol_avg"] > 0 else 0
    entry = float(c["close"])
    risk = ATR_SL_MULT * float(c["atr"])
    vwap_ok = not pd.isna(c["vwap"])
    out = []

    s, why = 0, []
    if c["close"] > c["ema20"] > c["ema50"]:
        s += 2; why.append("Uptrend (price > EMA20 > EMA50)")
    if vwap_ok and c["close"] > c["vwap"]:
        s += 1; why.append("VWAP ke upar")
    if c["close"] > prev["high"].max():
        s += 3; why.append("20-candle high ka breakout")
    elif ((recent["low"] <= recent["ema20"] * 1.001).any()
          and c["close"] > c["ema20"] and c["close"] > c["open"]):
        s += 3; why.append("EMA20 se pullback + bounce")
    if vol_ratio >= 1.5:
        s += 2; why.append(f"Volume spike ({vol_ratio:.1f}x)")
    elif vol_ratio >= 1.2:
        s += 1; why.append(f"Volume thoda zyada ({vol_ratio:.1f}x)")
    if 55 <= c["rsi"] <= 75:
        s += 1; why.append(f"RSI {c['rsi']:.0f}")
    if strong and c["close"] > c["open"] and (c["high"] - c["close"]) <= 0.3 * rng:
        s += 1; why.append("Strong green candle")
    out.append(dict(side="BUY", score=s, why=why, entry=entry,
                    sl=entry - risk, target=entry + TARGET_R_MULT * risk))

    if allow_short:
        s, why = 0, []
        if c["close"] < c["ema20"] < c["ema50"]:
            s += 2; why.append("Downtrend (price < EMA20 < EMA50)")
        if vwap_ok and c["close"] < c["vwap"]:
            s += 1; why.append("VWAP ke neeche")
        if c["close"] < prev["low"].min():
            s += 3; why.append("20-candle low ka breakdown")
        elif ((recent["high"] >= recent["ema20"] * 0.999).any()
              and c["close"] < c["ema20"] and c["close"] < c["open"]):
            s += 3; why.append("EMA20 se reject")
        if vol_ratio >= 1.5:
            s += 2; why.append(f"Volume spike ({vol_ratio:.1f}x)")
        elif vol_ratio >= 1.2:
            s += 1; why.append(f"Volume thoda zyada ({vol_ratio:.1f}x)")
        if 25 <= c["rsi"] <= 45:
            s += 1; why.append(f"RSI {c['rsi']:.0f}")
        if strong and c["close"] < c["open"] and (c["close"] - c["low"]) <= 0.3 * rng:
            s += 1; why.append("Strong red candle")
        out.append(dict(side="SELL", score=s, why=why, entry=entry,
                        sl=entry + risk, target=entry - TARGET_R_MULT * risk))

    best = max(out, key=lambda r: r["score"])
    best["time"] = c["time"]
    best["rsi"] = float(c["rsi"])
    best["vol_ratio"] = float(vol_ratio)
    return best


def clean_frame(raw, interval_min):
    df = raw.dropna(subset=["Close"]).copy()
    if df.empty:
        return None
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df = pd.DataFrame({
        "time": idx.tz_convert(IST),
        "open": df["Open"].values, "high": df["High"].values,
        "low": df["Low"].values, "close": df["Close"].values,
        "volume": df["Volume"].values,
    }).reset_index(drop=True)
    now = datetime.now(IST)
    if df["time"].iloc[-1] + timedelta(minutes=interval_min) > now:
        df = df.iloc[:-1]
    return df


def fetch_yahoo(symbols, interval_min):
    import yfinance as yf
    tickers = [s + ".NS" for s in symbols]
    raw = yf.download(tickers, period="5d", interval=f"{interval_min}m",
                      group_by="ticker", progress=False, threads=True,
                      auto_adjust=False)
    frames, failed = {}, []
    for s, t in zip(symbols, tickers):
        try:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = clean_frame(sub, interval_min)
            if df is None or len(df) < 60:
                failed.append(s)
            else:
                frames[s] = df
        except Exception:
            failed.append(s)
    return frames, failed


def fetch_demo(symbols, interval_min):
    frames = {}
    n = 150
    end = datetime.now(IST).replace(second=0, microsecond=0) - timedelta(minutes=interval_min)
    times = pd.date_range(end=end, periods=n, freq=f"{interval_min}min")
    for sym in symbols:
        seed = sum(ord(ch) for ch in sym)
        r = np.random.default_rng(seed)
        price = 1000 + r.normal(0, 3, n).cumsum() + np.linspace(0, 15, n)
        vol = r.integers(8000, 12000, n).astype(float)
        if seed % 3 == 0:
            price[-1] = price[-30:-1].max() + 8
            price[-2] = price[-1] - 5
            vol[-1] *= 2.5
        elif seed % 3 == 1 and seed % 2 == 0:
            price = price[::-1].copy()
            price[-1] = price[-30:-1].min() - 8
            price[-2] = price[-1] + 5
            vol[-1] *= 2.5
        op = np.r_[price[0], price[:-1]]
        hi = np.maximum(op, price) + r.uniform(0, 1.0, n)
        lo = np.minimum(op, price) - r.uniform(0, 1.0, n)
        frames[sym] = pd.DataFrame({"time": times, "open": op, "high": hi,
                                    "low": lo, "close": price, "volume": vol})
    return frames, []


def scan(frames, allow_short):
    rows = []
    for sym, df in frames.items():
        r = score_setup(df, allow_short)
        if r:
            r["symbol"] = sym
            rows.append(r)
    return sorted(rows, key=lambda x: -x["score"])


def market_status():
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False, "Aaj market band hai (weekend)."
    t = (now.hour, now.minute)
    if (9, 15) <= t <= (15, 30):
        return True, ""
    return False, "Market abhi band hai. Neeche last session ka data dikh raha hai."


def main():
    import streamlit as st

    st.set_page_config(page_title="Stock Scanner", page_icon="📈", layout="centered")

    @st.cache_data(ttl=55, show_spinner=False)
    def load(symbols_tuple, interval_min, demo):
        fn = fetch_demo if demo else fetch_yahoo
        return fn(list(symbols_tuple), interval_min)

    st.title("📈 Stock Scanner")

    with st.sidebar:
        st.header("Settings")
        min_score = st.slider("Minimum score (10 me se)", 4, 10, 7)
        interval = st.selectbox("Candle", [5, 15], index=0, format_func=lambda x: f"{x} minute")
        allow_short = st.checkbox("SELL setups bhi dikhao", value=True)
        auto = st.checkbox("Har 1 minute me auto-refresh", value=True)
        demo = st.checkbox("Demo data (sirf test ke liye)", value=False)
        txt = st.text_area("Stocks (comma se alag)", ", ".join(DEFAULT_STOCKS), height=160)
        symbols = tuple(s.strip().upper() for s in txt.split(",") if s.strip())

    def body():
        is_open, msg = market_status()
        if msg and not demo:
            st.info(msg)
        with st.spinner("Stocks scan ho rahe hain..."):
            frames, failed = load(symbols, interval, demo)
        rows = scan(frames, allow_short)
        top = [r for r in rows if r["score"] >= min_score]

        st.caption(f"Scan time: {datetime.now(IST).strftime('%d %b %H:%M:%S')} IST | "
                   f"{len(frames)} stocks scanned | {len(top)} strong setup")

        if not top:
            st.warning(f"Abhi koi stock {min_score}/10 ya usse upar nahi hai. Intezaar karein.")
        for r in top:
            icon = "🟢 BUY" if r["side"] == "BUY" else "🔴 SELL"
            with st.container(border=True):
                st.subheader(f"{icon}  {r['symbol']}  ·  {r['score']}/10")
                c1, c2, c3 = st.columns(3)
                c1.metric("Entry", f"{r['entry']:.2f}")
                c2.metric("Stop-loss", f"{r['sl']:.2f}")
                c3.metric("Target", f"{r['target']:.2f}")
                st.write("\n".join(f"- {w}" for w in r["why"]))
                st.caption(f"Candle: {r['time'].strftime('%H:%M')}  ·  entry se pehle Groww par live price check karein")

        with st.expander("Saare stocks ka score"):
            table = pd.DataFrame([{
                "Stock": r["symbol"], "Side": r["side"], "Score": r["score"],
                "Price": round(r["entry"], 2), "RSI": round(r["rsi"]),
                "Vol x": round(r["vol_ratio"], 1),
            } for r in rows])
            st.dataframe(table, hide_index=True, use_container_width=True)
        if failed:
            st.caption("Data nahi mila: " + ", ".join(failed))
        st.caption("⚠️ Ye sirf signal hai, guarantee nahi. Hamesha stop-loss lagayein. "
                   "Free data delayed ho sakta hai.")

    if auto:
        st.fragment(run_every=60)(body)()
    else:
        body()
        if st.button("🔄 Refresh"):
            st.cache_data.clear()
            st.rerun()


if os.getenv("SCANNER_NO_UI") != "1":
    main()
