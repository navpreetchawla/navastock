import datetime
import json
import os
import time
import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf

# ==========================================
# V10-FINAL LIVE & REPLAY CONFIGURATION
# ==========================================
TEST_MODE_REPLAY_TODAY = False  # True = replay most recent trading day; False = live paper mode
COMPOUND_CAPITAL = False  # True = scale notional with realized P&L; False = fixed ₹9L/pair

# Strategy 1 Config (V10 Z-Score Mean Reversion Pairs)
Z_ENTRY = 2.4
Z_EXIT_TARGET = 0.2
BASE_HARD_SL_INR = -3750.0
BASE_TARGET_EARLY = 950.0  # Target gross before 14:15 IST
BASE_TARGET_LATE = 600.0  # Step-down target gross from 14:15 to 15:10 IST
LATE_TARGET_TIME = datetime.time(14, 15)
SL_COOLDOWN_DAYS = 3

# Strategy 2 Config (Parallel 1h Leader-Laggard 1.8% Divergence Spread)
ENABLE_SECOND_TRADE = True
SECOND_TRADE_SPREAD_THRESH = 0.018  # 1.8% 1-hour (4-bar) return spread
SECOND_TRADE_NOTIONAL = 900000.0  # ₹9L total notional (₹4.5L Long Leader + ₹4.5L Short Laggard)
SECOND_TRADE_TARGET_INR = 2200.0  # Gross target profit before charges
SECOND_TRADE_SL_INR = -3750.0  # Hard gross stop-loss
SECOND_TRADE_ENTRY_END = datetime.time(13, 0)

# Strategy 3 Config (NSE Intraday ETF-to-Index Spread Reversion)
ENABLE_THIRD_TRADE = True
THIRD_ETF_SYMBOL = "NIFTYBEES.NS"  # Alternative: "BANKBEES.NS"
THIRD_INDEX_SYMBOL = "^NSEI"  # Match to ETF: "^NSEBANK" for BANKBEES.NS
THIRD_ROLL_WINDOW = 20  # Rolling bars for spread mean & std
THIRD_ENTRY_Z = 2.0  # Enter when |z| >= THIRD_ENTRY_Z
THIRD_EXIT_Z = 0.25  # Exit when |z| reverts within THIRD_EXIT_Z
THIRD_STOP_Z = 3.5  # Bail out if spread blows past THIRD_STOP_Z
THIRD_NOTIONAL = 450000.0  # ₹4.5L ETF leg notional
THIRD_TARGET_INR = 900.0  # Gross target before charges
THIRD_SL_INR = -1800.0  # Hard gross stop-loss
THIRD_ENTRY_START = datetime.time(9, 30)  # Skip 09:15 open spike
THIRD_ENTRY_END = datetime.time(14, 15)

# Strategy 4 Config (Nifty ^NSEI 5m Direct ORB + 100-EMA + FVG 2.5R)
ENABLE_FOURTH_TRADE = True
S4_SYMBOL = "^NSEI"
S4_TIMEFRAME = "5m"
S4_EMA_PERIOD = 100
S4_ORB_END = datetime.time(9, 20)
S4_ENTRY_START = datetime.time(9, 20)
S4_ENTRY_END = datetime.time(11, 0)  # Use datetime.time(13, 0) for wider window
S4_EXIT_TIME = datetime.time(15, 15)
S4_RR_TARGET = 2.5
S4_MAX_STOP_PTS = 40.0  # None for uncapped; 40.0 pts caps 1-lot risk at ₹3,000
S4_REQUIRE_LONG_ABOVE_PREV_CLOSE = True
S4_LOT_SIZE = 75
S4_COST_PER_TRADE = 60.0

# Strategy 5 Config (2_40PT_CAP_PLUS_3LOSS_CB: Nifty 5m FVG 2.5R + <=40pt Cap + 3-Loss CB)
ENABLE_FIFTH_TRADE = True
S5_SYMBOL = "^NSEI"
S5_TIMEFRAME = "5m"
S5_EMA_PERIOD = 100
S5_ORB_END = datetime.time(9, 20)
S5_ENTRY_START = datetime.time(9, 20)
S5_ENTRY_END = datetime.time(13, 0)
S5_EXIT_TIME = datetime.time(15, 15)
S5_RR_TARGET = 2.5
S5_MAX_STOP_PTS = 40.0
S5_REQUIRE_LONG_ABOVE_PREV_CLOSE = True
S5_CB_LOSS_THRESHOLD = 3
S5_CB_REDUCED_FACTOR = 0.5  # 0.5x lot units once streak >= 3 (resets on WIN)
S5_LOT_SIZE = 75
S5_COST_PER_LOT = 60.0

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TG_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
STATE_FILE = "v10_state.json"

INITIAL_CAPITAL = 600000.0
LEVERAGE = 5
MAX_CONCURRENT_PAIRS = 5  # Total active slots across Strategies 1–5
MAX_PAIRS_PER_DAY = 4  # Max Strategy 1 pair entries per day
MAX_PAIRS_PER_SECTOR = 1
BASE_NOTIONAL_PER_PAIR = 900000.0  # ₹9,00,000 notional per pair (₹4,50,000 per leg)
COST_PER_PAIR = 415.0  # Round-trip MIS charges estimate for ₹9L spread
COST_PER_SINGLE_LEG = 210.0  # Round-trip MIS charges estimate for single ETF leg

ENTRY_START = datetime.time(10, 30)
ENTRY_END = datetime.time(13, 15)
EXIT_TIME_LIMIT = datetime.time(15, 10)
LOOKBACK = 20
TIMEFRAME = "15m"
IST = pytz.timezone("Asia/Kolkata")

# 12 Validated Pure-Play Operational Pairs (10 V9-Core + 2 V10 Winners)
PAIRS_WATCHLIST = [
    ("BAJAJ-AUTO.NS", "EICHERMOT.NS", "Core", "Auto"),
    ("ICICIBANK.NS", "AXISBANK.NS", "Core", "Banking-Pvt"),
    ("HDFCBANK.NS", "KOTAKBANK.NS", "Core", "Banking-Pvt"),
    ("TVSMOTOR.NS", "HEROMOTOCO.NS", "Core", "TwoWheeler"),
    ("SBILIFE.NS", "HDFCLIFE.NS", "Core", "Insurance"),
    ("BPCL.NS", "IOC.NS", "Core", "Oil-OMCs"),
    ("M&M.NS", "MARUTI.NS", "Core", "Auto-PV"),
    ("NTPC.NS", "POWERGRID.NS", "Core", "Power-Util"),
    ("HINDALCO.NS", "VEDL.NS", "Core", "Metals"),
    ("BEL.NS", "HAL.NS", "Core", "Defense"),
    ("WIPRO.NS", "LTM.NS", "Core", "IT"),
    ("PNB.NS", "CANBK.NS", "Core", "Banking-PSU"),
]


def send_telegram(text):
  if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
    return
  try:
    resp = requests.post(
        f"{TG_BASE}/sendMessage",
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "Markdown",
        },
        timeout=10,
    )
    if not resp.ok:
      requests.post(
          f"{TG_BASE}/sendMessage",
          json={
              "chat_id": TELEGRAM_CHAT_ID,
              "text": text.replace("*", "").replace("`", ""),
          },
          timeout=10,
      )
  except Exception as e:
    print(f"Telegram send failed: {e}")


def load_state():
  if os.path.exists(STATE_FILE):
    try:
      with open(STATE_FILE, "r") as f:
        data = json.load(f)
        if isinstance(data, dict):
          data.setdefault("equity", INITIAL_CAPITAL)
          data.setdefault("cooldowns", {})
          data.setdefault("s5_loss_streak", 0)
          return data
    except Exception:
      pass
  return {"equity": INITIAL_CAPITAL, "cooldowns": {}, "s5_loss_streak": 0}


def save_state(state):
  try:
    with open(STATE_FILE, "w") as f:
      json.dump(state, f, indent=2)
  except Exception as e:
    print(f"Failed to save state: {e}")


def is_in_cooldown(pname, trade_date_str, trading_days, cooldowns):
  sl_date_str = cooldowns.get(pname)
  if not sl_date_str:
    return False
  elapsed = sum(1 for d in trading_days if sl_date_str < d <= trade_date_str)
  return elapsed < SL_COOLDOWN_DAYS


def fetch_prices(drop_incomplete_bar=False):
  tickers = sorted(
      {sym for sa, sb, _, _ in PAIRS_WATCHLIST for sym in (sa, sb)}
      | ({THIRD_ETF_SYMBOL, THIRD_INDEX_SYMBOL} if ENABLE_THIRD_TRADE else set())
  )
  raw = yf.download(
      tickers,
      period="7d",
      interval=TIMEFRAME,
      auto_adjust=True,
      progress=False,
  )
  if raw is None or raw.empty:
    return pd.DataFrame()

  data = raw.get("Close") if isinstance(raw.columns, pd.MultiIndex) else raw
  data = (
      data.dropna(axis=1, how="all").dropna(how="all").ffill(limit=2).dropna()
  )
  if data.empty:
    return pd.DataFrame()

  data.index = (
      data.index.tz_localize("UTC").tz_convert(IST)
      if data.index.tz is None
      else data.index.tz_convert(IST)
  )
  if drop_incomplete_bar and not data.empty:
    now = datetime.datetime.now(IST)
    current_bar_open = now.replace(
        minute=(now.minute // 15) * 15, second=0, microsecond=0
    )
    data = data.loc[data.index < current_bar_open]
  return data


def fetch_prices_5m(period="10d", drop_incomplete_bar=False):
  raw = yf.download(
      S4_SYMBOL,
      period=period,
      interval=S4_TIMEFRAME,
      auto_adjust=True,
      progress=False,
  )
  if raw is None or raw.empty:
    return pd.DataFrame()
  if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)
  df = (
      raw[["Open", "High", "Low", "Close"]]
      .rename(
          columns={"Open": "open", "High": "high", "Low": "low", "Close": "close"}
      )
      .dropna()
  )
  if df.empty:
    return pd.DataFrame()
  df.index = (
      df.index.tz_localize("UTC").tz_convert(IST)
      if df.index.tz is None
      else df.index.tz_convert(IST)
  )
  if drop_incomplete_bar and not df.empty:
    now = datetime.datetime.now(IST)
    current_bar_open = now.replace(
        minute=(now.minute // 5) * 5, second=0, microsecond=0
    )
    df = df.loc[df.index < current_bar_open]
  df["ema100"] = df["close"].ewm(span=S4_EMA_PERIOD, adjust=False).mean()
  return df


def is_three_candle_fvg(c1, c2, c3, direction):
  if direction == "LONG":
    return (float(c2["close"]) > float(c2["open"])) and (
        float(c3["low"]) > float(c1["high"])
    )
  elif direction == "SHORT":
    return (float(c2["close"]) < float(c2["open"])) and (
        float(c3["high"]) < float(c1["low"])
    )
  return False


def get_prev_close_map(df_5m):
  sess_bars = df_5m.between_time("09:15", "15:30")
  if sess_bars.empty:
    return {}
  daily_closes = sess_bars.groupby(sess_bars.index.date)["close"].last()
  return daily_closes.shift(1).to_dict()


def get_z_series(df_slice, sa, sb, lookback=LOOKBACK):
  if sa not in df_slice.columns or sb not in df_slice.columns:
    return None
  pair_df = df_slice[[sa, sb]].dropna().tail(lookback + 5)
  if len(pair_df) < lookback + 2:
    return None

  s_a = pair_df[sa]
  s_b = pair_df[sb]
  ratio = s_a / s_b
  mean = ratio.rolling(lookback).mean()
  std = ratio.rolling(lookback).std()
  z_ser = (ratio - mean) / std.replace(0, np.nan)

  if np.isnan(z_ser.iloc[-1]) or np.isnan(z_ser.iloc[-2]):
    return None

  return {
      "pa": float(s_a.iloc[-1]),
      "pb": float(s_b.iloc[-1]),
      "z_now": float(z_ser.iloc[-1]),
      "z_prev": float(z_ser.iloc[-2]),
  }


def total_active_slots(active, second_ctx, third_ctx, fourth_ctx=None, fifth_ctx=None):
  s2 = 1 if second_ctx.get("pos") is not None else 0
  s3 = 1 if third_ctx.get("pos") is not None else 0
  s4 = 1 if (fourth_ctx and fourth_ctx.get("pos") is not None) else 0
  s5 = 1 if (fifth_ctx and fifth_ctx.get("pos") is not None) else 0
  return len(active) + s2 + s3 + s4 + s5


def process_step(
    df_slice,
    eval_dt,
    trading_days,
    active,
    closed,
    used,
    traded_today,
    sec_cnt,
    state,
    params,
    second_ctx,
    third_ctx,
    fourth_ctx=None,
    fifth_ctx=None,
    df_5m_slice=None,
    prev_close_map=None,
):
  if fourth_ctx is None:
    fourth_ctx = {"pos": None, "traded_today": False}
  if fifth_ctx is None:
    fifth_ctx = {"pos": None, "traded_today": False}

  t = eval_dt.time()
  hhmm = eval_dt.strftime("%H:%M")
  trade_date_str = eval_dt.strftime("%Y-%m-%d")
  cooldowns = state["cooldowns"]

  # ==========================================
  # 1. STRATEGY 1 EXITS (V10 Z-Score Pairs)
  # ==========================================
  for pname in list(active.keys()):
    tr = active[pname]
    m = get_z_series(df_slice, tr["sa"], tr["sb"], LOOKBACK)
    if not m:
      continue

    if tr["dir"] == "SHORT":
      gross = (tr["ea"] - m["pa"]) * tr["qa"] + (m["pb"] - tr["eb"]) * tr["qb"]
    else:
      gross = (m["pa"] - tr["ea"]) * tr["qa"] + (tr["eb"] - m["pb"]) * tr["qb"]

    hit_tgt = (tr["dir"] == "SHORT" and m["z_now"] <= Z_EXIT_TARGET) or (
        tr["dir"] == "LONG" and m["z_now"] >= -Z_EXIT_TARGET
    )
    req_gross = params["tgt_late"] if t >= LATE_TARGET_TIME else params["tgt_early"]

    reason = None
    if t >= EXIT_TIME_LIMIT:
      reason = "Time Exit (15:10)"
    elif gross <= params["hard_sl"]:
      reason = "Hard Rupee SL"
      cooldowns[pname] = trade_date_str
      save_state(state)
    elif hit_tgt and gross >= req_gross:
      reason = "Target (Late)" if t >= LATE_TARGET_TIME else "Target Reached"

    if reason:
      net = gross - COST_PER_PAIR
      margin_used = params["notional_pair"] / LEVERAGE
      roi = (net / margin_used) * 100
      tr.update({
          "exit_time": hhmm,
          "exit_a": round(m["pa"], 2),
          "exit_b": round(m["pb"], 2),
          "exit_z": round(m["z_now"], 2),
          "reason": reason,
          "gross_pnl": round(gross, 2),
          "costs": COST_PER_PAIR,
          "net_pnl": round(net, 2),
          "roi_pct": round(roi, 2),
      })
      closed.append(tr)
      used.discard(tr["sa"])
      used.discard(tr["sb"])
      sec_cnt[tr["sector"]] = max(0, sec_cnt.get(tr["sector"], 1) - 1)
      del active[pname]

      print(
          f"[STRATEGY 1 EXIT] {hhmm} | {pname} | {reason} | Net: ₹{net:+8.2f}"
          f" ({roi:+.2f}%)"
      )
      icon = "✅" if net >= 0 else "🛑"
      send_telegram(
          f"{icon} *[STRATEGY 1] EXIT: {pname}* ({tr['sector']})\n"
          f"• Time: `{hhmm}` | Reason: *{reason}*\n"
          f"• Exit Prices: `{m['pa']:.2f}` / `{m['pb']:.2f}`"
          f" (`Z: {m['z_now']:+.2f}σ`)\n"
          f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` margin ROI)"
      )

  # ==========================================
  # 2. STRATEGY 2 EXITS (Leader-Laggard Spread)
  # ==========================================
  st_pos = second_ctx.get("pos")
  if st_pos is not None:
    if st_pos["long"] in df_slice.columns and st_pos["short"] in df_slice.columns:
      s_long = df_slice[st_pos["long"]].dropna()
      s_short = df_slice[st_pos["short"]].dropna()
      if not s_long.empty and not s_short.empty:
        pa = float(s_long.iloc[-1])
        pb = float(s_short.iloc[-1])
        gross = (pa - st_pos["ea"]) * st_pos["qa"] + (
            st_pos["eb"] - pb
        ) * st_pos["qb"]

        st_reason = None
        if t >= EXIT_TIME_LIMIT:
          st_reason = "Time Exit (15:10)"
        elif gross <= SECOND_TRADE_SL_INR:
          st_reason = "Strategy 2 Hard SL"
        elif gross >= SECOND_TRADE_TARGET_INR:
          st_reason = "Strategy 2 Target"

        if st_reason:
          net = gross - COST_PER_PAIR
          roi = (net / (SECOND_TRADE_NOTIONAL / LEVERAGE)) * 100
          pname = f"LL:{st_pos['long'][:-3]}/{st_pos['short'][:-3]}"
          closed.append({
              "date": trade_date_str,
              "trade_type": "STRATEGY_2_LEADER_LAGGARD",
              "pair": pname,
              "pool": "LeaderLaggard",
              "sector": "Cross-Sectional",
              "sa": st_pos["long"],
              "sb": st_pos["short"],
              "dir": "SPREAD",
              "entry_time": st_pos["entry_time"],
              "exit_time": hhmm,
              "entry_z": round(st_pos["spread"] * 100, 2),
              "prev_z": 0.0,
              "exit_z": 0.0,
              "ea": round(st_pos["ea"], 2),
              "eb": round(st_pos["eb"], 2),
              "exit_a": round(pa, 2),
              "exit_b": round(pb, 2),
              "qa": st_pos["qa"],
              "qb": st_pos["qb"],
              "reason": st_reason,
              "gross_pnl": round(gross, 2),
              "costs": COST_PER_PAIR,
              "net_pnl": round(net, 2),
              "roi_pct": round(roi, 2),
          })
          used.discard(st_pos["long"])
          used.discard(st_pos["short"])
          second_ctx["pos"] = None

          print(
              f"[STRATEGY 2 EXIT] {hhmm} | {pname} | {st_reason} | Net:"
              f" ₹{net:+8.2f}"
          )
          icon = "✅" if net >= 0 else "🛑"
          send_telegram(
              f"{icon} *[STRATEGY 2] EXIT (Leader-Laggard): {pname}*\n"
              f"• Time: `{hhmm}` | Reason: *{st_reason}*\n"
              f"• Exit Prices: `{pa:.2f}` / `{pb:.2f}`\n"
              f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` margin ROI)"
          )

  # ==========================================
  # 3. STRATEGY 3 EXITS (ETF-to-Index Spread)
  # ==========================================
  t3_pos = third_ctx.get("pos")
  if t3_pos is not None:
    m3 = get_z_series(
        df_slice, THIRD_ETF_SYMBOL, THIRD_INDEX_SYMBOL, THIRD_ROLL_WINDOW
    )
    if m3 is not None:
      etf_now = m3["pa"]
      idx_now = m3["pb"]
      z3_now = m3["z_now"]

      if t3_pos["dir"] == "SHORT_ETF":
        gross = (t3_pos["entry_etf"] - etf_now) * t3_pos["qty"]
        target_hit = z3_now <= THIRD_EXIT_Z
        stop_z_hit = z3_now >= THIRD_STOP_Z
      else:
        gross = (etf_now - t3_pos["entry_etf"]) * t3_pos["qty"]
        target_hit = z3_now >= -THIRD_EXIT_Z
        stop_z_hit = z3_now <= -THIRD_STOP_Z

      t3_reason = None
      if t >= EXIT_TIME_LIMIT:
        t3_reason = "Time Exit (15:10)"
      elif gross <= THIRD_SL_INR:
        t3_reason = "Strategy 3 Hard SL"
      elif stop_z_hit:
        t3_reason = "Strategy 3 Spread Blowout Stop"
      elif target_hit and gross >= THIRD_TARGET_INR:
        t3_reason = "Strategy 3 Spread Reverted Target"

      if t3_reason:
        net = gross - COST_PER_SINGLE_LEG
        roi = (net / (THIRD_NOTIONAL / LEVERAGE)) * 100
        pname = f"ETF-IDX:{THIRD_ETF_SYMBOL[:-3]}/{THIRD_INDEX_SYMBOL}"
        closed.append({
            "date": trade_date_str,
            "trade_type": "STRATEGY_3_ETF_INDEX_SPREAD",
            "pair": pname,
            "pool": "ETF-Index",
            "sector": "Index-ETF",
            "sa": THIRD_ETF_SYMBOL,
            "sb": THIRD_INDEX_SYMBOL,
            "dir": t3_pos["dir"],
            "entry_time": t3_pos["entry_time"],
            "exit_time": hhmm,
            "entry_z": round(t3_pos["entry_z"], 2),
            "prev_z": round(t3_pos["prev_z"], 2),
            "exit_z": round(z3_now, 2),
            "ea": round(t3_pos["entry_etf"], 2),
            "eb": round(t3_pos["entry_idx"], 2),
            "exit_a": round(etf_now, 2),
            "exit_b": round(idx_now, 2),
            "qa": t3_pos["qty"],
            "qb": 0,
            "reason": t3_reason,
            "gross_pnl": round(gross, 2),
            "costs": COST_PER_SINGLE_LEG,
            "net_pnl": round(net, 2),
            "roi_pct": round(roi, 2),
        })
        used.discard(THIRD_ETF_SYMBOL)
        third_ctx["pos"] = None

        print(
            f"[STRATEGY 3 EXIT] {hhmm} | {pname} | {t3_reason} | Net:"
            f" ₹{net:+8.2f}"
        )
        icon = "✅" if net >= 0 else "🛑"
        send_telegram(
            f"{icon} *[STRATEGY 3] EXIT (ETF-to-Index): {pname}*\n"
            f"• Time: `{hhmm}` | Reason: *{t3_reason}*\n"
            f"• ETF `{etf_now:.2f}` | Index `{idx_now:.2f}`"
            f" (`Z: {z3_now:+.2f}σ`)\n"
            f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` margin ROI)"
        )

  # ==========================================
  # 4. STRATEGY 4 EXITS (Nifty 5m Direct FVG 2.5R)
  # ==========================================
  t4_pos = fourth_ctx.get("pos")
  if t4_pos is not None and df_5m_slice is not None and not df_5m_slice.empty:
    day_5m = df_5m_slice[df_5m_slice.index.date == eval_dt.date()]
    if not day_5m.empty:
      last_bar = day_5m.iloc[-1]
      hi_px = float(last_bar["high"])
      lo_px = float(last_bar["low"])
      cl_px = float(last_bar["close"])
      op_px = float(last_bar["open"])

      t4_reason = None
      exit_px = cl_px

      if t >= S4_EXIT_TIME:
        t4_reason = "EOD Square-Off (15:15)"
        exit_px = op_px
      elif t4_pos["dir"] == "LONG":
        if lo_px <= t4_pos["stop_px"]:
          t4_reason = "Strategy 4 Stop Loss"
          exit_px = t4_pos["stop_px"]
        elif hi_px >= t4_pos["target_px"]:
          t4_reason = "Strategy 4 Target (2.5R)"
          exit_px = t4_pos["target_px"]
      else:
        if hi_px >= t4_pos["stop_px"]:
          t4_reason = "Strategy 4 Stop Loss"
          exit_px = t4_pos["stop_px"]
        elif lo_px <= t4_pos["target_px"]:
          t4_reason = "Strategy 4 Target (2.5R)"
          exit_px = t4_pos["target_px"]

      if t4_reason:
        pts_pnl = (
            (exit_px - t4_pos["entry_px"])
            if t4_pos["dir"] == "LONG"
            else (t4_pos["entry_px"] - exit_px)
        )
        gross = pts_pnl * t4_pos["qty"]
        net = gross - S4_COST_PER_TRADE
        roi = (net / 100000.0) * 100.0
        pname = f"FVG5M:{S4_SYMBOL}"
        closed.append({
            "date": trade_date_str,
            "trade_type": "STRATEGY_4_NIFTY_5M_FVG",
            "pair": pname,
            "pool": "Index-5m-FVG",
            "sector": "Index-Nifty",
            "sa": S4_SYMBOL,
            "sb": "",
            "dir": t4_pos["dir"],
            "entry_time": t4_pos["entry_time"],
            "exit_time": hhmm,
            "entry_z": round(t4_pos["stop_pts"], 2),
            "prev_z": 0.0,
            "exit_z": 0.0,
            "ea": round(t4_pos["entry_px"], 2),
            "eb": round(t4_pos["stop_px"], 2),
            "exit_a": round(exit_px, 2),
            "exit_b": round(t4_pos["target_px"], 2),
            "qa": t4_pos["qty"],
            "qb": 0,
            "reason": t4_reason,
            "gross_pnl": round(gross, 2),
            "costs": S4_COST_PER_TRADE,
            "net_pnl": round(net, 2),
            "roi_pct": round(roi, 2),
        })
        fourth_ctx["pos"] = None

        print(
            f"[STRATEGY 4 EXIT] {hhmm} | {pname} | {t4_reason} | Net:"
            f" ₹{net:+8.2f}"
        )
        icon = "✅" if net >= 0 else "🛑"
        send_telegram(
            f"{icon} *[STRATEGY 4] EXIT (Nifty 5m FVG): {pname}*\n"
            f"• Time: `{hhmm}` | Reason: *{t4_reason}*\n"
            f"• Exit Price: `{exit_px:.2f}` (Target `{t4_pos['target_px']:.2f}`)\n"
            f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` on ₹1L sleeve)"
        )

  # ==========================================
  # 5. STRATEGY 5 EXITS (2_40PT_CAP_PLUS_3LOSS_CB)
  # ==========================================
  t5_pos = fifth_ctx.get("pos")
  if t5_pos is not None and df_5m_slice is not None and not df_5m_slice.empty:
    day_5m = df_5m_slice[df_5m_slice.index.date == eval_dt.date()]
    if not day_5m.empty:
      last_bar = day_5m.iloc[-1]
      hi_px = float(last_bar["high"])
      lo_px = float(last_bar["low"])
      cl_px = float(last_bar["close"])
      op_px = float(last_bar["open"])

      t5_reason = None
      t5_outcome = "EOD_EXIT"
      exit_px = cl_px

      if t >= S5_EXIT_TIME:
        t5_reason = "EOD Square-Off (15:15)"
        exit_px = op_px
      elif t5_pos["dir"] == "LONG":
        if lo_px <= t5_pos["stop_px"]:
          t5_reason = "Strategy 5 Stop Loss"
          t5_outcome = "LOSS"
          exit_px = t5_pos["stop_px"]
        elif hi_px >= t5_pos["target_px"]:
          t5_reason = "Strategy 5 Target (2.5R)"
          t5_outcome = "WIN"
          exit_px = t5_pos["target_px"]
      else:
        if hi_px >= t5_pos["stop_px"]:
          t5_reason = "Strategy 5 Stop Loss"
          t5_outcome = "LOSS"
          exit_px = t5_pos["stop_px"]
        elif lo_px <= t5_pos["target_px"]:
          t5_reason = "Strategy 5 Target (2.5R)"
          t5_outcome = "WIN"
          exit_px = t5_pos["target_px"]

      if t5_reason:
        pts_pnl = (
            (exit_px - t5_pos["entry_px"])
            if t5_pos["dir"] == "LONG"
            else (t5_pos["entry_px"] - exit_px)
        )
        gross = pts_pnl * t5_pos["units"]
        fee = S5_COST_PER_LOT * t5_pos["lots_eq"]
        net = gross - fee
        roi = (net / 100000.0) * 100.0
        pname = f"FVG5M-CB40:{S5_SYMBOL}"

        if t5_outcome == "LOSS":
          state["s5_loss_streak"] = int(state.get("s5_loss_streak", 0)) + 1
          save_state(state)
        elif t5_outcome == "WIN":
          state["s5_loss_streak"] = 0
          save_state(state)

        closed.append({
            "date": trade_date_str,
            "trade_type": "STRATEGY_5_NIFTY_5M_FVG_40PT_CB",
            "pair": pname,
            "pool": "Index-5m-FVG-CB",
            "sector": "Index-Nifty",
            "sa": S5_SYMBOL,
            "sb": "",
            "dir": t5_pos["dir"],
            "entry_time": t5_pos["entry_time"],
            "exit_time": hhmm,
            "entry_z": round(t5_pos["stop_pts"], 2),
            "prev_z": float(t5_pos["streak_in"]),
            "exit_z": float(state.get("s5_loss_streak", 0)),
            "ea": round(t5_pos["entry_px"], 2),
            "eb": round(t5_pos["stop_px"], 2),
            "exit_a": round(exit_px, 2),
            "exit_b": round(t5_pos["target_px"], 2),
            "qa": t5_pos["units"],
            "qb": 0,
            "reason": f"{t5_reason} [{t5_outcome}]",
            "gross_pnl": round(gross, 2),
            "costs": round(fee, 2),
            "net_pnl": round(net, 2),
            "roi_pct": round(roi, 2),
        })
        fifth_ctx["pos"] = None

        print(
            f"[STRATEGY 5 EXIT] {hhmm} | {pname} | {t5_reason} ({t5_outcome}) | Net:"
            f" ₹{net:+8.2f}"
        )
        icon = "✅" if net >= 0 else "🛑"
        send_telegram(
            f"{icon} *[STRATEGY 5] EXIT (2_40PT_CAP_PLUS_3LOSS_CB): {pname}*\n"
            f"• Time: `{hhmm}` | Reason: *{t5_reason}* (`{t5_outcome}`)\n"
            f"• Exit Price: `{exit_px:.2f}` | Loss Streak Now: `{state.get('s5_loss_streak', 0)}`\n"
            f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` on ₹1L sleeve)"
        )

  # ==========================================
  # 6. STRATEGY 1 ENTRIES (V10 Z-Score Pairs)
  # ==========================================
  if ENTRY_START <= t <= ENTRY_END:
    v10_count_today = len(active) + sum(
        1 for tr in closed if tr.get("trade_type") == "V10_PAIR"
    )
    cands = []
    for sa, sb, pool, sec in PAIRS_WATCHLIST:
      pname = f"{sa[:-3]}/{sb[:-3]}"
      if is_in_cooldown(pname, trade_date_str, trading_days, cooldowns):
        continue
      if pname in active or pname in traded_today or sa in used or sb in used:
        continue
      if sec_cnt.get(sec, 0) >= MAX_PAIRS_PER_SECTOR:
        continue

      m = get_z_series(df_slice, sa, sb, LOOKBACK)
      if not m:
        continue

      if abs(m["z_now"]) >= Z_ENTRY and abs(m["z_now"]) < abs(m["z_prev"]):
        cands.append((abs(m["z_now"]), sa, sb, pool, sec, m))

    cands.sort(reverse=True)
    for _, sa, sb, pool, sec, m in cands:
      if (
          total_active_slots(active, second_ctx, third_ctx, fourth_ctx, fifth_ctx)
          >= MAX_CONCURRENT_PAIRS
      ):
        break
      if v10_count_today >= MAX_PAIRS_PER_DAY:
        break
      if sa in used or sb in used or sec_cnt.get(sec, 0) >= MAX_PAIRS_PER_SECTOR:
        continue

      pname = f"{sa[:-3]}/{sb[:-3]}"
      direction = "SHORT" if m["z_now"] > 0 else "LONG"
      qa = max(1, int(round(params["notional_leg"] / m["pa"])))
      qb = max(1, int(round(params["notional_leg"] / m["pb"])))

      active[pname] = {
          "date": trade_date_str,
          "trade_type": "V10_PAIR",
          "pair": pname,
          "pool": pool,
          "sector": sec,
          "sa": sa,
          "sb": sb,
          "dir": direction,
          "entry_time": hhmm,
          "entry_z": round(m["z_now"], 2),
          "prev_z": round(m["z_prev"], 2),
          "ea": round(m["pa"], 2),
          "eb": round(m["pb"], 2),
          "qa": qa,
          "qb": qb,
      }
      used.update([sa, sb])
      traded_today.add(pname)
      sec_cnt[sec] = sec_cnt.get(sec, 0) + 1
      v10_count_today += 1

      act = (
          f"SELL {qa} {sa[:-3]} / BUY {qb} {sb[:-3]}"
          if direction == "SHORT"
          else f"BUY {qa} {sa[:-3]} / SELL {qb} {sb[:-3]}"
      )
      notional_lakhs = params["notional_pair"] / 100000.0
      print(
          f"[STRATEGY 1 ENTRY] {hhmm} | {pname} ({sec}) | Z:{m['z_now']:+5.2f}"
          f" | {act}"
      )
      send_telegram(
          f"🚀 *[STRATEGY 1] ENTRY: {pname}* [{sec}]\n"
          f"• Time: `{hhmm}` | Z-Hook: `{m['z_prev']:+.2f}σ` →"
          f" `{m['z_now']:+.2f}σ`\n"
          f"• Action: *{act}*\n"
          f"• Prices: `{m['pa']:.2f}` / `{m['pb']:.2f}`"
          f" (₹{notional_lakhs:.1f}L Notional)"
      )

  # ==========================================
  # 7. STRATEGY 2 ENTRIES (Leader-Laggard)
  # ==========================================
  if (
      ENABLE_SECOND_TRADE
      and ENTRY_START <= t <= min(ENTRY_END, SECOND_TRADE_ENTRY_END)
      and second_ctx.get("pos") is None
      and not second_ctx.get("traded_today")
      and total_active_slots(active, second_ctx, third_ctx, fourth_ctx, fifth_ctx)
      < MAX_CONCURRENT_PAIRS
  ):
    ret4_df = df_slice.pct_change(4, fill_method=None)
    if not ret4_df.empty:
      ret4 = ret4_df.iloc[-1].dropna()
      avail_syms = [s for s in ret4.index if s not in used]
      if len(avail_syms) >= 6:
        sub_ret = ret4[avail_syms]
        best_sym = sub_ret.idxmax()
        worst_sym = sub_ret.idxmin()
        spread = float(sub_ret[best_sym] - sub_ret[worst_sym])

        if spread >= SECOND_TRADE_SPREAD_THRESH:
          ea = float(df_slice[best_sym].dropna().iloc[-1])
          eb = float(df_slice[worst_sym].dropna().iloc[-1])
          leg_notional = SECOND_TRADE_NOTIONAL / 2.0
          qa = max(1, int(round(leg_notional / ea)))
          qb = max(1, int(round(leg_notional / eb)))

          second_ctx["pos"] = {
              "long": best_sym,
              "short": worst_sym,
              "ea": ea,
              "eb": eb,
              "qa": qa,
              "qb": qb,
              "spread": spread,
              "entry_time": hhmm,
          }
          second_ctx["traded_today"] = True
          used.update([best_sym, worst_sym])

          act_2nd = f"BUY {qa} {best_sym[:-3]} / SELL {qb} {worst_sym[:-3]}"
          print(
              f"[STRATEGY 2 ENTRY] {hhmm} | L:{best_sym[:-3]} /"
              f" S:{worst_sym[:-3]} | Spread:{spread*100:.2f}% | {act_2nd}"
          )
          send_telegram(
              f"⚡ *[STRATEGY 2] ENTRY (Leader-Laggard)*\n"
              f"• Time: `{hhmm}` | 1h Spread: `+{spread*100:.2f}%`\n"
              f"• Action: *{act_2nd}*\n"
              f"• Prices: `{ea:.2f}` / `{eb:.2f}`"
              f" (₹{SECOND_TRADE_NOTIONAL/100000:.1f}L Notional)"
          )

  # ==========================================
  # 8. STRATEGY 3 ENTRIES (ETF-to-Index)
  # ==========================================
  if (
      ENABLE_THIRD_TRADE
      and THIRD_ENTRY_START <= t <= THIRD_ENTRY_END
      and third_ctx.get("pos") is None
      and not third_ctx.get("traded_today")
      and THIRD_ETF_SYMBOL not in used
      and total_active_slots(active, second_ctx, third_ctx, fourth_ctx, fifth_ctx)
      < MAX_CONCURRENT_PAIRS
  ):
    m3 = get_z_series(
        df_slice, THIRD_ETF_SYMBOL, THIRD_INDEX_SYMBOL, THIRD_ROLL_WINDOW
    )
    if m3 is not None:
      z3_now = m3["z_now"]
      z3_prev = m3["z_prev"]
      etf_price = m3["pa"]
      idx_price = m3["pb"]

      t3_dir = None
      if z3_now >= THIRD_ENTRY_Z and abs(z3_now) < abs(z3_prev):
        t3_dir = "SHORT_ETF"
      elif z3_now <= -THIRD_ENTRY_Z and abs(z3_now) < abs(z3_prev):
        t3_dir = "LONG_ETF"

      if t3_dir is not None:
        qty = max(1, int(round(THIRD_NOTIONAL / etf_price)))
        third_ctx["pos"] = {
            "dir": t3_dir,
            "entry_etf": etf_price,
            "entry_idx": idx_price,
            "qty": qty,
            "entry_z": z3_now,
            "prev_z": z3_prev,
            "entry_time": hhmm,
        }
        third_ctx["traded_today"] = True
        used.add(THIRD_ETF_SYMBOL)

        act_3rd = (
            f"SELL {qty} {THIRD_ETF_SYMBOL[:-3]} (ref {THIRD_INDEX_SYMBOL})"
            if t3_dir == "SHORT_ETF"
            else f"BUY {qty} {THIRD_ETF_SYMBOL[:-3]} (ref {THIRD_INDEX_SYMBOL})"
        )
        print(
            f"[STRATEGY 3 ENTRY] {hhmm} | {THIRD_ETF_SYMBOL[:-3]} vs"
            f" {THIRD_INDEX_SYMBOL} | Z:{z3_now:+.2f} | {act_3rd}"
        )
        send_telegram(
            f"📈 *[STRATEGY 3] ENTRY (ETF-to-Index Spread)*\n"
            f"• Time: `{hhmm}` | Z-Hook: `{z3_prev:+.2f}σ` →"
            f" `{z3_now:+.2f}σ`\n"
            f"• Action: *{act_3rd}*\n"
            f"• ETF `{etf_price:.2f}` | Index `{idx_price:.2f}`"
            f" (₹{THIRD_NOTIONAL/100000:.1f}L Leg)"
        )

  # ==========================================
  # 9. STRATEGY 4 ENTRIES (Nifty 5m Direct FVG)
  # ==========================================
  if (
      ENABLE_FOURTH_TRADE
      and S4_ENTRY_START <= t <= S4_ENTRY_END
      and fourth_ctx.get("pos") is None
      and not fourth_ctx.get("traded_today")
      and total_active_slots(active, second_ctx, third_ctx, fourth_ctx, fifth_ctx)
      < MAX_CONCURRENT_PAIRS
      and df_5m_slice is not None
      and not df_5m_slice.empty
  ):
    day_5m = df_5m_slice[df_5m_slice.index.date == eval_dt.date()].between_time(
        "09:15", S4_EXIT_TIME.strftime("%H:%M")
    )
    orb_5m = day_5m.between_time(
        "09:15", S4_ORB_END.strftime("%H:%M"), inclusive="left"
    )
    if len(orb_5m) >= 1 and len(day_5m) >= 4:
      orb_high = float(orb_5m["high"].max())
      orb_low = float(orb_5m["low"].min())
      prev_close = (
          prev_close_map.get(eval_dt.date(), np.nan)
          if prev_close_map is not None
          else np.nan
      )
      items_5m = list(day_5m.iterrows())
      if len(items_5m) >= 3:
        c1, c2, c3 = items_5m[-3][1], items_5m[-2][1], items_5m[-1][1]
        ema_val = float(c3["ema100"])
        entry_px = float(c3["close"])

        if orb_high > orb_low and not pd.isna(ema_val):
          s4_dir = None
          stop_px = None

          if (
              entry_px > orb_high
              and entry_px > ema_val
              and is_three_candle_fvg(c1, c2, c3, "LONG")
          ):
            prev_ok = (
                not S4_REQUIRE_LONG_ABOVE_PREV_CLOSE
                or (not pd.isna(prev_close) and entry_px > float(prev_close))
            )
            cand_stop = float(min(c2["low"], c3["low"]))
            stop_pts = entry_px - cand_stop
            if (
                prev_ok
                and stop_pts > 0
                and (S4_MAX_STOP_PTS is None or stop_pts <= S4_MAX_STOP_PTS)
            ):
              s4_dir, stop_px = "LONG", cand_stop

          elif (
              entry_px < orb_low
              and entry_px < ema_val
              and is_three_candle_fvg(c1, c2, c3, "SHORT")
          ):
            cand_stop = float(max(c2["high"], c3["high"]))
            stop_pts = cand_stop - entry_px
            if stop_pts > 0 and (
                S4_MAX_STOP_PTS is None or stop_pts <= S4_MAX_STOP_PTS
            ):
              s4_dir, stop_px = "SHORT", cand_stop

          if s4_dir is not None:
            risk_pts = (
                (entry_px - stop_px) if s4_dir == "LONG" else (stop_px - entry_px)
            )
            target_px = (
                (entry_px + S4_RR_TARGET * risk_pts)
                if s4_dir == "LONG"
                else (entry_px - S4_RR_TARGET * risk_pts)
            )
            fourth_ctx["pos"] = {
                "dir": s4_dir,
                "entry_px": entry_px,
                "stop_px": stop_px,
                "target_px": target_px,
                "stop_pts": risk_pts,
                "qty": S4_LOT_SIZE,
                "entry_time": hhmm,
            }
            fourth_ctx["traded_today"] = True

            act_4th = (
                f"BUY {S4_LOT_SIZE} {S4_SYMBOL} @ {entry_px:.2f} (SL {stop_px:.2f} / Tgt {target_px:.2f})"
                if s4_dir == "LONG"
                else f"SELL {S4_LOT_SIZE} {S4_SYMBOL} @ {entry_px:.2f} (SL {stop_px:.2f} / Tgt {target_px:.2f})"
            )
            print(
                f"[STRATEGY 4 ENTRY] {hhmm} | {S4_SYMBOL} 5m FVG | Stop:{risk_pts:.1f}pt | {act_4th}"
            )
            send_telegram(
                f"🎯 *[STRATEGY 4] ENTRY (Nifty 5m Direct FVG)*\n"
                f"• Time: `{hhmm}` | Stop Width: `{risk_pts:.1f} pts` (`₹{risk_pts*S4_LOT_SIZE:,.0f}` risk)\n"
                f"• Action: *{act_4th}*"
            )

  # ==========================================
  # 10. STRATEGY 5 ENTRIES (2_40PT_CAP_PLUS_3LOSS_CB)
  # ==========================================
  if (
      ENABLE_FIFTH_TRADE
      and S5_ENTRY_START <= t <= S5_ENTRY_END
      and fifth_ctx.get("pos") is None
      and not fifth_ctx.get("traded_today")
      and total_active_slots(active, second_ctx, third_ctx, fourth_ctx, fifth_ctx)
      < MAX_CONCURRENT_PAIRS
      and df_5m_slice is not None
      and not df_5m_slice.empty
  ):
    day_5m = df_5m_slice[df_5m_slice.index.date == eval_dt.date()].between_time(
        "09:15", S5_EXIT_TIME.strftime("%H:%M")
    )
    orb_5m = day_5m.between_time(
        "09:15", S5_ORB_END.strftime("%H:%M"), inclusive="left"
    )
    if len(orb_5m) >= 1 and len(day_5m) >= 4:
      orb_high = float(orb_5m["high"].max())
      orb_low = float(orb_5m["low"].min())
      prev_close = (
          prev_close_map.get(eval_dt.date(), np.nan)
          if prev_close_map is not None
          else np.nan
      )
      items_5m = list(day_5m.iterrows())
      if len(items_5m) >= 3:
        c1, c2, c3 = items_5m[-3][1], items_5m[-2][1], items_5m[-1][1]
        ema_val = float(c3["ema100"])
        entry_px = float(c3["close"])

        if orb_high > orb_low and not pd.isna(ema_val):
          s5_dir = None
          stop_px = None

          if (
              entry_px > orb_high
              and entry_px > ema_val
              and is_three_candle_fvg(c1, c2, c3, "LONG")
          ):
            prev_ok = (
                not S5_REQUIRE_LONG_ABOVE_PREV_CLOSE
                or (not pd.isna(prev_close) and entry_px > float(prev_close))
            )
            cand_stop = float(min(c2["low"], c3["low"]))
            stop_pts = entry_px - cand_stop
            if (
                prev_ok
                and stop_pts > 0
                and (S5_MAX_STOP_PTS is None or stop_pts <= S5_MAX_STOP_PTS)
            ):
              s5_dir, stop_px = "LONG", cand_stop

          elif (
              entry_px < orb_low
              and entry_px < ema_val
              and is_three_candle_fvg(c1, c2, c3, "SHORT")
          ):
            cand_stop = float(max(c2["high"], c3["high"]))
            stop_pts = cand_stop - entry_px
            if stop_pts > 0 and (
                S5_MAX_STOP_PTS is None or stop_pts <= S5_MAX_STOP_PTS
            ):
              s5_dir, stop_px = "SHORT", cand_stop

          if s5_dir is not None:
            risk_pts = (
                (entry_px - stop_px) if s5_dir == "LONG" else (stop_px - entry_px)
            )
            target_px = (
                (entry_px + S5_RR_TARGET * risk_pts)
                if s5_dir == "LONG"
                else (entry_px - S5_RR_TARGET * risk_pts)
            )
            streak_in = int(state.get("s5_loss_streak", 0))
            cb_active = streak_in >= S5_CB_LOSS_THRESHOLD
            lots_eq = S5_CB_REDUCED_FACTOR if cb_active else 1.0
            units = S5_LOT_SIZE * lots_eq

            fifth_ctx["pos"] = {
                "dir": s5_dir,
                "entry_px": entry_px,
                "stop_px": stop_px,
                "target_px": target_px,
                "stop_pts": risk_pts,
                "streak_in": streak_in,
                "lots_eq": lots_eq,
                "units": units,
                "entry_time": hhmm,
            }
            fifth_ctx["traded_today"] = True

            cb_tag = " [CB-ACTIVE 0.5x]" if cb_active else ""
            act_5th = (
                f"BUY {lots_eq:g}L ({units:g}u) {S5_SYMBOL} @ {entry_px:.2f} (SL {stop_px:.2f} / Tgt {target_px:.2f})"
                if s5_dir == "LONG"
                else f"SELL {lots_eq:g}L ({units:g}u) {S5_SYMBOL} @ {entry_px:.2f} (SL {stop_px:.2f} / Tgt {target_px:.2f})"
            )
            print(
                f"[STRATEGY 5 ENTRY] {hhmm} | 2_40PT_CAP_PLUS_3LOSS_CB{cb_tag} | Stop:{risk_pts:.1f}pt | {act_5th}"
            )
            send_telegram(
                f"🛡️ *[STRATEGY 5] ENTRY (2_40PT_CAP_PLUS_3LOSS_CB)*{cb_tag}\n"
                f"• Time: `{hhmm}` | Stop: `{risk_pts:.1f} pts` (`₹{risk_pts*units:,.0f}` risk) | Streak: `{streak_in}`\n"
                f"• Action: *{act_5th}*"
            )


def main():
  active, closed, used, traded_today, sec_cnt = {}, [], set(), set(), {}
  second_ctx = {"pos": None, "traded_today": False}
  third_ctx = {"pos": None, "traded_today": False}
  fourth_ctx = {"pos": None, "traded_today": False}
  fifth_ctx = {"pos": None, "traded_today": False}
  state = load_state()

  scale = (state["equity"] / INITIAL_CAPITAL) if COMPOUND_CAPITAL else 1.0
  params = {
      "notional_pair": BASE_NOTIONAL_PER_PAIR * scale,
      "notional_leg": (BASE_NOTIONAL_PER_PAIR * scale) / 2.0,
      "hard_sl": BASE_HARD_SL_INR * scale,
      "tgt_early": BASE_TARGET_EARLY * scale,
      "tgt_late": BASE_TARGET_LATE * scale,
  }

  mode_lbl = "REPLAY MODE" if TEST_MODE_REPLAY_TODAY else "LIVE PAPER MODE"
  s2_lbl = "ON" if ENABLE_SECOND_TRADE else "OFF"
  s3_lbl = (
      f"ON ({THIRD_ETF_SYMBOL[:-3]}/{THIRD_INDEX_SYMBOL})"
      if ENABLE_THIRD_TRADE
      else "OFF"
  )
  s4_lbl = (
      f"ON ({S4_SYMBOL} 5m {S4_RR_TARGET}R)"
      if ENABLE_FOURTH_TRADE
      else "OFF"
  )
  s5_lbl = (
      f"ON (2_40PT_CAP_PLUS_3LOSS_CB, streak={state.get('s5_loss_streak', 0)})"
      if ENABLE_FIFTH_TRADE
      else "OFF"
  )
  banner = (
      f"🤖 *NSE 5-Strategy Bot V10-Final Started* [{mode_lbl}]\n"
      f"• Strategy 1 (V10 Pairs): `₹{params['notional_pair']:,.0f}`"
      f" (`±{Z_ENTRY}σ Hook`)\n"
      f"• Strategy 2: `{s2_lbl}` | Strategy 3: `{s3_lbl}`\n"
      f"• Strategy 4: `{s4_lbl}` | Strategy 5: `{s5_lbl}`"
  )
  print(banner.replace("*", "").replace("`", ""))
  send_telegram(banner)

  if TEST_MODE_REPLAY_TODAY:
    df = fetch_prices(drop_incomplete_bar=False)
    df_5m = (
        fetch_prices_5m(period="60d", drop_incomplete_bar=False)
        if (ENABLE_FOURTH_TRADE or ENABLE_FIFTH_TRADE)
        else pd.DataFrame()
    )
    prev_close_map = get_prev_close_map(df_5m) if not df_5m.empty else {}
    if not df.empty:
      trading_days = sorted({d.strftime("%Y-%m-%d") for d in df.index.date})
      last_day = df.index[-1].date()
      day_bars = df.loc[df.index.date == last_day].index
      for ts in day_bars:
        df_5m_sub = df_5m.loc[:ts] if not df_5m.empty else pd.DataFrame()
        process_step(
            df.loc[:ts],
            ts,
            trading_days,
            active,
            closed,
            used,
            traded_today,
            sec_cnt,
            state,
            params,
            second_ctx,
            third_ctx,
            fourth_ctx=fourth_ctx,
            fifth_ctx=fifth_ctx,
            df_5m_slice=df_5m_sub,
            prev_close_map=prev_close_map,
        )
  else:
    last_processed_bar = None
    forced_1510_done = False

    while True:
      now = datetime.datetime.now(IST)
      if now.time() < datetime.time(9, 15):
        time.sleep(30)
        continue
      if now.time() >= datetime.time(15, 20):
        break

      has_open = (
          bool(active)
          or (second_ctx.get("pos") is not None)
          or (third_ctx.get("pos") is not None)
          or (fourth_ctx.get("pos") is not None)
          or (fifth_ctx.get("pos") is not None)
      )
      is_1510_exit = (
          now.time() >= EXIT_TIME_LIMIT and not forced_1510_done and has_open
      )
      is_bar_boundary = (now.minute % 5 == 0) and (now.second >= 12)

      if is_1510_exit or is_bar_boundary:
        try:
          df = fetch_prices(drop_incomplete_bar=not is_1510_exit)
          df_5m = (
              fetch_prices_5m(period="10d", drop_incomplete_bar=not is_1510_exit)
              if (ENABLE_FOURTH_TRADE or ENABLE_FIFTH_TRADE)
              else pd.DataFrame()
          )
          prev_close_map = get_prev_close_map(df_5m) if not df_5m.empty else {}
          latest_5m = df_5m.index[-1] if not df_5m.empty else None
          latest_15m = df.index[-1] if not df.empty else None
          latest_sig = (latest_15m, latest_5m)

          if not df.empty and (is_1510_exit or latest_sig != last_processed_bar):
            trading_days = sorted(
                {d.strftime("%Y-%m-%d") for d in df.index.date}
            )
            process_step(
                df,
                now,
                trading_days,
                active,
                closed,
                used,
                traded_today,
                sec_cnt,
                state,
                params,
                second_ctx,
                third_ctx,
                fourth_ctx=fourth_ctx,
                fifth_ctx=fifth_ctx,
                df_5m_slice=df_5m,
                prev_close_map=prev_close_map,
            )
            last_processed_bar = latest_sig
            if is_1510_exit:
              forced_1510_done = True
        except Exception as e:
          print(f"[{now.strftime('%H:%M')}] Error: {e}")
        time.sleep(20)
      else:
        time.sleep(5)

  if closed:
    out = pd.DataFrame(closed).drop(columns=["sa", "sb"], errors="ignore")
    trade_date = str(out["date"].iloc[0])
    fname = f"paper_trades_v10_{trade_date}.csv"
    out.to_csv(fname, index=False)
    net_sum = out["net_pnl"].sum()
    if not TEST_MODE_REPLAY_TODAY:
      state["equity"] = round(state["equity"] + net_sum, 2)
      save_state(state)
    roi_tot = (net_sum / INITIAL_CAPITAL) * 100

    by_strat = out.groupby("trade_type")["net_pnl"].agg(["count", "sum"])
    strat_lines = "\n".join(
        f"  - `{k}`: `{int(r['count'])}` trades | *₹{r['sum']:+,.2f}*"
        for k, r in by_strat.iterrows()
    )

    summary = (
        f"📊 *V10-Final Daily Summary ({trade_date})*\n"
        f"• Total Trades Completed: `{len(out)}`\n"
        f"{strat_lines}\n"
        f"• Total Net P&L: *₹{net_sum:+,.2f}*\n"
        f"• Capital ROI: `{roi_tot:+.2f}%` | Saved: `{fname}`"
    )
    print(summary.replace("*", "").replace("`", ""))
    send_telegram(summary)
  else:
    msg = "ℹ️ *V10-Final Daily Summary:* No trades triggered today."
    print(msg.replace("*", "").replace("`", ""))
    send_telegram(msg)


if __name__ == "__main__":
  main()
