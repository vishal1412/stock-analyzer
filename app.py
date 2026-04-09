import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(
    page_title="NSE Stock Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: #1c1f26;
        border: 1px solid #2e3340;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-label { font-size: 12px; color: #8b95a6; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }
    .metric-value { font-size: 22px; font-weight: 600; color: #e8eaf0; }
    .metric-sub { font-size: 13px; margin-top: 2px; }
    .green { color: #2ecc71; }
    .red { color: #e74c3c; }
    .neutral { color: #8b95a6; }
    .section-title {
        font-size: 13px; font-weight: 600; color: #8b95a6;
        text-transform: uppercase; letter-spacing: 0.06em;
        margin-bottom: 12px; padding-bottom: 6px;
        border-bottom: 1px solid #2e3340;
    }
    .ema-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 8px 0; border-bottom: 1px solid #1c1f26; font-size: 14px;
    }
    .pill { padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; }
    .pill-bull { background: #1a2e1a; color: #2ecc71; }
    .pill-bear { background: #2e1a1a; color: #e74c3c; }
    .pill-neu { background: #1e2028; color: #8b95a6; }
    .summary-box {
        background: #1c1f26; border: 1px solid #2e3340; border-radius: 10px;
        padding: 16px 20px; font-size: 14px; color: #c0c8d6; line-height: 1.7;
    }
    .trend-badge {
        display: inline-block; padding: 6px 18px; border-radius: 20px;
        font-size: 13px; font-weight: 600;
    }
    div[data-testid="stHorizontalBlock"] { gap: 12px; }
</style>
""", unsafe_allow_html=True)


# ─── Calculations ────────────────────────────────────────────────────────────

def calc_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calc_macd(series, fast=12, slow=26, signal=9):
    ema_fast = calc_ema(series, fast)
    ema_slow = calc_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calc_bollinger(series, period=20, std=2):
    sma = series.rolling(period).mean()
    stddev = series.rolling(period).std()
    upper = sma + std * stddev
    lower = sma - std * stddev
    return upper, sma, lower

def calc_support_resistance(df, window=20):
    highs = df['High'].rolling(window, center=True).max()
    lows = df['Low'].rolling(window, center=True).min()
    resistance = df['High'][df['High'] == highs].dropna().tail(3).values
    support = df['Low'][df['Low'] == lows].dropna().tail(3).values
    return sorted(support), sorted(resistance, reverse=True)


# ─── Data Fetch ───────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def fetch_data(ticker_ns):
    try:
        stock = yf.Ticker(ticker_ns)
        df = stock.history(period="2y", auto_adjust=True)
        info = stock.info
        if df.empty:
            return None, None, "No data returned. Check the ticker symbol."
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df, info, None
    except Exception as e:
        return None, None, str(e)


# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📈 NSE Stock Analyzer")
    st.markdown("---")
    ticker_input = st.text_input(
        "Enter NSE Ticker",
        value="RELIANCE",
        placeholder="e.g. TCS, INFY, HDFCBANK",
        help="Enter the NSE ticker symbol without .NS suffix"
    ).upper().strip()

    exchange = st.radio("Exchange", ["NSE (.NS)", "BSE (.BO)"], horizontal=True)
    suffix = ".NS" if "NSE" in exchange else ".BO"

    period_map = {"6 Months": "6mo", "1 Year": "1y", "2 Years": "2y", "5 Years": "5y"}
    chart_period = st.selectbox("Chart Period", list(period_map.keys()), index=1)

    st.markdown("---")
    st.markdown("**EMA Periods**")
    ema_periods = st.multiselect(
        "Select EMAs to display",
        [5, 9, 13, 20, 21, 50, 100, 200],
        default=[9, 21, 50, 200]
    )

    analyze_btn = st.button("🔍 Analyze", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("**Popular Tickers**")
    quick = ["RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","WIPRO","SBIN","BAJFINANCE","ADANIENT","NIFTY50"]
    cols = st.columns(2)
    for i, t in enumerate(quick):
        if cols[i % 2].button(t, use_container_width=True, key=f"q_{t}"):
            ticker_input = t
            analyze_btn = True

    st.markdown("---")
    st.caption("Data via Yahoo Finance · Not investment advice")


# ─── Main ─────────────────────────────────────────────────────────────────────

if not ticker_input:
    st.info("Enter a ticker symbol in the sidebar and click Analyze.")
    st.stop()

ticker_ns = ticker_input + suffix

with st.spinner(f"Fetching data for {ticker_ns}..."):
    df_full, info, err = fetch_data(ticker_ns)

if err or df_full is None:
    st.error(f"Could not fetch data for **{ticker_ns}**. {err or 'Please check the symbol.'}")
    st.stop()

# Filter by selected period
period_days = {"6mo": 180, "1y": 365, "2y": 730, "5y": 1825}
cutoff = datetime.now() - timedelta(days=period_days[period_map[chart_period]])
df = df_full[df_full.index >= cutoff].copy()

if len(df) < 50:
    st.warning("Not enough data for full analysis. Showing what's available.")

# ─── Calculate indicators ────────────────────────────────────────────────────

close = df_full["Close"]  # use full history for accurate EMAs
for p in [5, 9, 13, 20, 21, 50, 100, 200]:
    df_full[f"EMA{p}"] = calc_ema(close, p)

df_full["RSI"] = calc_rsi(close)
df_full["MACD"], df_full["MACD_Signal"], df_full["MACD_Hist"] = calc_macd(close)
df_full["BB_upper"], df_full["BB_mid"], df_full["BB_lower"] = calc_bollinger(close)

df = df_full[df_full.index >= cutoff].copy()

price = df["Close"].iloc[-1]
prev_price = df["Close"].iloc[-2] if len(df) > 1 else price
day_change = price - prev_price
day_change_pct = (day_change / prev_price) * 100

high_52w = df_full["High"].tail(252).max()
low_52w = df_full["Low"].tail(252).min()
avg_vol = df_full["Volume"].tail(20).mean()
cur_vol = df["Volume"].iloc[-1]

rsi_val = df["RSI"].iloc[-1]
macd_val = df["MACD"].iloc[-1]
macd_sig = df["MACD_Signal"].iloc[-1]
macd_hist = df["MACD_Hist"].iloc[-1]

# EMA signals
ema_signals = {}
for p in [9, 21, 50, 100, 200]:
    if f"EMA{p}" in df.columns and not pd.isna(df[f"EMA{p}"].iloc[-1]):
        val = df[f"EMA{p}"].iloc[-1]
        ema_signals[p] = {"value": val, "above": price > val, "pct": (price - val) / val * 100}

bull_count = sum(1 for v in ema_signals.values() if v["above"])
bear_count = len(ema_signals) - bull_count
trend = "Strongly Bullish" if bull_count == len(ema_signals) else \
        "Bullish" if bull_count > bear_count else \
        "Strongly Bearish" if bear_count == len(ema_signals) else \
        "Bearish" if bear_count > bull_count else "Neutral"
trend_color = "#2ecc71" if "Bullish" in trend else "#e74c3c" if "Bearish" in trend else "#f39c12"
trend_bg = "#1a2e1a" if "Bullish" in trend else "#2e1a1a" if "Bearish" in trend else "#2e2a1a"

support_levels, resistance_levels = calc_support_resistance(df_full.tail(120))

# ─── Company Header ──────────────────────────────────────────────────────────

company_name = info.get("longName") or info.get("shortName") or ticker_input
sector = info.get("sector") or info.get("industry") or "—"
market_cap = info.get("marketCap")
if market_cap:
    if market_cap >= 1e12:
        mktcap_str = f"₹{market_cap/1e12:.2f}T"
    elif market_cap >= 1e9:
        mktcap_str = f"₹{market_cap/1e7:.0f} Cr"
    else:
        mktcap_str = f"₹{market_cap/1e5:.0f} L"
else:
    mktcap_str = "—"

col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(f"### {company_name}")
    st.caption(f"NSE: {ticker_input}  ·  {sector}  ·  Market Cap: {mktcap_str}  ·  Updated: {df.index[-1].strftime('%d %b %Y')}")
with col_h2:
    st.markdown(f"""
    <div style="text-align:right;padding-top:8px">
      <span style="background:{trend_bg};color:{trend_color};padding:7px 18px;
        border-radius:20px;font-size:13px;font-weight:600">{trend}</span>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─── Metric Cards ────────────────────────────────────────────────────────────

c1, c2, c3, c4, c5, c6 = st.columns(6)
chg_color = "green" if day_change >= 0 else "red"
chg_sym = "▲" if day_change >= 0 else "▼"
vol_color = "green" if cur_vol > avg_vol else "neutral"

for col, label, val, sub, sub_color in [
    (c1, "LTP", f"₹{price:,.2f}", f"{chg_sym} ₹{abs(day_change):.2f} ({abs(day_change_pct):.2f}%)", chg_color),
    (c2, "52W High", f"₹{high_52w:,.2f}", f"Current is {((price-high_52w)/high_52w*100):.1f}%", "red" if price < high_52w else "green"),
    (c3, "52W Low", f"₹{low_52w:,.2f}", f"Current is +{((price-low_52w)/low_52w*100):.1f}%", "green"),
    (c4, "Volume", f"{cur_vol/1e5:.1f}L", f"Avg {avg_vol/1e5:.1f}L", vol_color),
    (c5, "RSI (14)", f"{rsi_val:.1f}", "Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral", "red" if rsi_val > 70 else "green" if rsi_val < 30 else "neutral"),
    (c6, "P/E (TTM)", f"{info.get('trailingPE', '—'):.1f}×" if info.get('trailingPE') else "—", f"EPS ₹{info.get('trailingEps','—')}", "neutral"),
]:
    col.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{val}</div>
      <div class="metric-sub {sub_color}">{sub}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Main Price Chart ─────────────────────────────────────────────────────────

ema_colors = {5:"#9b59b6", 9:"#3498db", 13:"#1abc9c", 20:"#e67e22",
              21:"#2ecc71", 50:"#e74c3c", 100:"#f39c12", 200:"#e91e8c"}

fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    row_heights=[0.6, 0.2, 0.2],
    vertical_spacing=0.03,
    subplot_titles=("", "RSI (14)", "MACD (12, 26, 9)")
)

# Candlestick
fig.add_trace(go.Candlestick(
    x=df.index, open=df["Open"], high=df["High"],
    low=df["Low"], close=df["Close"],
    name="Price",
    increasing_line_color="#2ecc71", decreasing_line_color="#e74c3c",
    increasing_fillcolor="#1a2e1a", decreasing_fillcolor="#2e1a1a",
    line=dict(width=1)
), row=1, col=1)

# Volume bars on price chart
vol_colors = ["#1a2e1a" if c >= o else "#2e1a1a" for c, o in zip(df["Close"], df["Open"])]
vol_max = df["Volume"].max()
vol_scaled = df["Volume"] / vol_max * (df["Close"].max() - df["Close"].min()) * 0.15 + df["Close"].min()
fig.add_trace(go.Bar(
    x=df.index, y=df["Volume"],
    name="Volume", marker_color=vol_colors,
    opacity=0.4, yaxis="y2", showlegend=False
), row=1, col=1)

# EMAs
for p in ema_periods:
    col_key = f"EMA{p}"
    if col_key in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col_key],
            name=f"EMA {p}", line=dict(color=ema_colors.get(p, "#888"), width=1.5),
            opacity=0.9
        ), row=1, col=1)

# Bollinger bands
fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
    line=dict(color="#4a4a5a", width=1, dash="dot"), showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB Lower",
    line=dict(color="#4a4a5a", width=1, dash="dot"),
    fill="tonexty", fillcolor="rgba(74,74,90,0.05)", showlegend=False), row=1, col=1)

# RSI
fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
    line=dict(color="#3498db", width=1.5), showlegend=False), row=2, col=1)
fig.add_hline(y=70, line=dict(color="#e74c3c", width=1, dash="dash"), row=2, col=1)
fig.add_hline(y=30, line=dict(color="#2ecc71", width=1, dash="dash"), row=2, col=1)
fig.add_hrect(y0=30, y1=70, fillcolor="rgba(52,152,219,0.05)", line_width=0, row=2, col=1)

# MACD
hist_colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in df["MACD_Hist"]]
fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD Hist",
    marker_color=hist_colors, opacity=0.7, showlegend=False), row=3, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
    line=dict(color="#3498db", width=1.5), showlegend=False), row=3, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], name="Signal",
    line=dict(color="#e74c3c", width=1.5), showlegend=False), row=3, col=1)

fig.update_layout(
    height=680, paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
    font=dict(color="#c0c8d6", size=12),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    xaxis_rangeslider_visible=False,
    margin=dict(l=10, r=10, t=30, b=10),
    hovermode="x unified",
    yaxis=dict(gridcolor="#1c1f26", zeroline=False),
    yaxis2=dict(gridcolor="#1c1f26", zeroline=False),
    yaxis3=dict(gridcolor="#1c1f26", zeroline=False),
    xaxis3=dict(gridcolor="#1c1f26"),
)
fig.update_yaxes(gridcolor="#1c1f26")
fig.update_xaxes(gridcolor="#1c1f26", showgrid=False)

st.plotly_chart(fig, use_container_width=True)

# ─── EMA Table + Support/Resistance + MACD ───────────────────────────────────

col_ema, col_sr, col_macd = st.columns([2, 1.4, 1.4])

with col_ema:
    st.markdown('<div class="section-title">EMA Analysis</div>', unsafe_allow_html=True)
    for p, data in sorted(ema_signals.items()):
        pill = f'<span class="pill pill-{"bull" if data["above"] else "bear"}">' \
               f'{"Above" if data["above"] else "Below"} {abs(data["pct"]):.1f}%</span>'
        st.markdown(f"""
        <div class="ema-row">
          <span style="color:#8b95a6;min-width:70px">EMA ({p})</span>
          <span style="font-weight:600;min-width:100px">₹{data['value']:,.2f}</span>
          {pill}
        </div>""", unsafe_allow_html=True)

with col_sr:
    st.markdown('<div class="section-title">Support &amp; Resistance</div>', unsafe_allow_html=True)
    for r in resistance_levels[:2]:
        diff = ((r - price) / price * 100)
        st.markdown(f"""<div class="ema-row">
          <span style="color:#2ecc71;font-weight:600">R</span>
          <span style="font-weight:600">₹{r:,.2f}</span>
          <span style="color:#2ecc71;font-size:12px">+{diff:.1f}%</span>
        </div>""", unsafe_allow_html=True)
    st.markdown(f"""<div class="ema-row" style="background:#1c1f26;padding:8px 6px;border-radius:6px;margin:4px 0">
      <span style="color:#8b95a6">LTP</span>
      <span style="font-weight:700;color:#e8eaf0">₹{price:,.2f}</span>
      <span></span>
    </div>""", unsafe_allow_html=True)
    for s in reversed(support_levels[:2]):
        diff = ((price - s) / price * 100)
        st.markdown(f"""<div class="ema-row">
          <span style="color:#e74c3c;font-weight:600">S</span>
          <span style="font-weight:600">₹{s:,.2f}</span>
          <span style="color:#e74c3c;font-size:12px">-{diff:.1f}%</span>
        </div>""", unsafe_allow_html=True)

with col_macd:
    st.markdown('<div class="section-title">MACD &amp; Momentum</div>', unsafe_allow_html=True)
    macd_pill = f'<span class="pill pill-{"bull" if macd_hist > 0 else "bear"}">{"Bullish" if macd_hist > 0 else "Bearish"}</span>'
    rsi_pill = f'<span class="pill pill-{"bear" if rsi_val > 70 else "bull" if rsi_val < 30 else "neu"}">{"Overbought" if rsi_val > 70 else "Oversold" if rsi_val < 30 else "Neutral"}</span>'
    for label, val, extra in [
        ("MACD Line", f"{macd_val:.2f}", macd_pill),
        ("Signal", f"{macd_sig:.2f}", ""),
        ("Histogram", f"{macd_hist:.2f}", ""),
        ("RSI (14)", f"{rsi_val:.1f}", rsi_pill),
    ]:
        st.markdown(f"""<div class="ema-row">
          <span style="color:#8b95a6">{label}</span>
          <span style="font-weight:600">{val}</span>
          {extra}
        </div>""", unsafe_allow_html=True)

# ─── Summary ─────────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-title">Technical Summary</div>', unsafe_allow_html=True)

ema_list = ", ".join([f"EMA{p}" for p in sorted(ema_signals.keys()) if ema_signals[p]["above"]])
ema_list_below = ", ".join([f"EMA{p}" for p in sorted(ema_signals.keys()) if not ema_signals[p]["above"]])
rsi_comment = "overbought territory — potential pullback watch" if rsi_val > 70 else \
              "oversold territory — potential bounce zone" if rsi_val < 30 else \
              f"neutral zone at {rsi_val:.1f}"
macd_comment = "bullish crossover momentum" if macd_hist > 0 else "bearish divergence, selling momentum"

pct_from_high = (price - high_52w) / high_52w * 100
pct_from_low = (price - low_52w) / low_52w * 100

summary = f"""
**{company_name} ({ticker_input})** is trading at **₹{price:,.2f}**, 
{"up" if day_change > 0 else "down"} **{abs(day_change_pct):.2f}%** today.
{"Price is above " + ema_list + "." if ema_list else ""} 
{"Price is below " + ema_list_below + ", indicating downward pressure." if ema_list_below else ""}
RSI at **{rsi_val:.1f}** — {rsi_comment}.
MACD shows **{macd_comment}**.
The stock is **{abs(pct_from_high):.1f}%** below its 52-week high of ₹{high_52w:,.2f} 
and **{pct_from_low:.1f}%** above its 52-week low of ₹{low_52w:,.2f}.
Overall trend: **{trend}** ({bull_count}/{len(ema_signals)} EMAs bullish).
"""
st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)
st.caption("⚠️ This tool is for informational purposes only. Not investment advice.")
