import os
import json
import time
import datetime
import pytz
import requests
import pandas as pd
import numpy as np
import yfinance as yf

# ==========================================
# V10-FINAL LIVE & REPLAY CONFIGURATION
# ==========================================
TEST_MODE_REPLAY_TODAY = False       # True = replay most recent trading day; False = live paper mode
COMPOUND_CAPITAL = False            # True = scale notional with realized P&L; False = fixed ₹9L/pair
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TG_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
STATE_FILE = "v10_state.json"

INITIAL_CAPITAL = 600000.0
LEVERAGE = 5
MAX_CONCURRENT_PAIRS = 3            # Never exceed 3 x ₹9L = ₹27L (90% of ₹30L buying power)
MAX_PAIRS_PER_DAY = 4               # Allows 1 recycled slot if a morning trade closes before 13:15
MAX_PAIRS_PER_SECTOR = 1
BASE_NOTIONAL_PER_PAIR = 900000.0   # ₹9,00,000 notional per pair (₹4,50,000 per leg)
COST_PER_PAIR = 415.0               # Actual NSE MIS STT (0.025% sell) + brokerage + charges for ₹9L

Z_ENTRY = 2.4
Z_EXIT_TARGET = 0.2
BASE_HARD_SL_INR = -3750.0
BASE_TARGET_EARLY = 950.0           # Target gross before 14:15 IST (nets ₹535+ after ₹415 fees)
BASE_TARGET_LATE = 600.0            # Step-down target gross from 14:15 to 15:10 IST
LATE_TARGET_TIME = datetime.time(14, 15)
SL_COOLDOWN_DAYS = 3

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
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
        if not resp.ok:
            print("Telegram API error:", resp.text)
    except Exception as e:
        print(f"Telegram send failed: {e}")


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"equity": INITIAL_CAPITAL, "cooldowns": {}}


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
    tickers = sorted({sym for sa, sb, _, _ in PAIRS_WATCHLIST for sym in (sa, sb)})
    raw = yf.download(tickers, period="7d", interval=TIMEFRAME, auto_adjust=True, progress=False)
    data = raw.get("Close") if isinstance(raw.columns, pd.MultiIndex) else raw
    data = data.dropna(axis=1, how="all").dropna(how="all").ffill()
    data.index = (
        data.index.tz_localize("UTC").tz_convert(IST)
        if data.index.tz is None
        else data.index.tz_convert(IST)
    )
    if drop_incomplete_bar and not data.empty:
        now = datetime.datetime.now(IST)
        current_bar_open = now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)
        data = data.loc[data.index < current_bar_open]
    return data


def get_z_series(df_slice, sa, sb):
    if sa not in df_slice.columns or sb not in df_slice.columns:
        return None
    pair_df = df_slice[[sa, sb]].dropna().tail(LOOKBACK + 5)
    if len(pair_df) < LOOKBACK + 2:
        return None

    s_a = pair_df[sa]
    s_b = pair_df[sb]
    ratio = s_a / s_b
    mean = ratio.rolling(LOOKBACK).mean()
    std = ratio.rolling(LOOKBACK).std()
    z_ser = (ratio - mean) / std

    if np.isnan(z_ser.iloc[-1]) or np.isnan(z_ser.iloc[-2]):
        return None

    return {
        "pa": float(s_a.iloc[-1]),
        "pb": float(s_b.iloc[-1]),
        "z_now": float(z_ser.iloc[-1]),
        "z_prev": float(z_ser.iloc[-2]),
    }


def process_step(
    df_slice, eval_dt, trading_days, active, closed, used, traded_today, sec_cnt, state, params
):
    t = eval_dt.time()
    trade_date_str = eval_dt.strftime("%Y-%m-%d")
    cooldowns = state["cooldowns"]

    # 1. Evaluate Exits
    for pname in list(active.keys()):
        tr = active[pname]
        m = get_z_series(df_slice, tr["sa"], tr["sb"])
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
                "exit_time": eval_dt.strftime("%H:%M"),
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

            print(f"[EXIT] {eval_dt.strftime('%H:%M')} | {pname} | {reason} | Net: ₹{net:+8.2f} ({roi:+.2f}%)")
            icon = "✅" if net >= 0 else "🛑"
            send_telegram(
                f"{icon} *EXIT: {pname}* ({tr['sector']})\n"
                f"• Time: `{eval_dt.strftime('%H:%M')}` | Reason: *{reason}*\n"
                f"• Exit Prices: `{m['pa']:.2f}` / `{m['pb']:.2f}` (`Z: {m['z_now']:+.2f}σ`)\n"
                f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` margin ROI)"
            )

    # 2. Evaluate Entries (Reversal Hook: |z_now| >= 2.4 and |z_now| < |z_prev|)
    if ENTRY_START <= t <= ENTRY_END:
        cands = []
        for sa, sb, pool, sec in PAIRS_WATCHLIST:
            pname = f"{sa[:-3]}/{sb[:-3]}"
            if is_in_cooldown(pname, trade_date_str, trading_days, cooldowns):
                continue
            if pname in active or pname in traded_today or sa in used or sb in used:
                continue
            if sec_cnt.get(sec, 0) >= MAX_PAIRS_PER_SECTOR:
                continue

            m = get_z_series(df_slice, sa, sb)
            if not m:
                continue

            if abs(m["z_now"]) >= Z_ENTRY and abs(m["z_now"]) < abs(m["z_prev"]):
                cands.append((abs(m["z_now"]), sa, sb, pool, sec, m))

        cands.sort(reverse=True)
        for _, sa, sb, pool, sec, m in cands:
            if len(active) >= MAX_CONCURRENT_PAIRS:
                break
            if len(active) + len(closed) >= MAX_PAIRS_PER_DAY:
                break
            if sa in used or sb in used or sec_cnt.get(sec, 0) >= MAX_PAIRS_PER_SECTOR:
                continue

            pname = f"{sa[:-3]}/{sb[:-3]}"
            direction = "SHORT" if m["z_now"] > 0 else "LONG"
            qa = int(round(params["notional_leg"] / m["pa"]))
            qb = int(round(params["notional_leg"] / m["pb"]))

            active[pname] = {
                "date": trade_date_str,
                "pair": pname,
                "pool": pool,
                "sector": sec,
                "sa": sa,
                "sb": sb,
                "dir": direction,
                "entry_time": eval_dt.strftime("%H:%M"),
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

            act = (
                f"SELL {qa} {sa[:-3]} / BUY {qb} {sb[:-3]}"
                if direction == "SHORT"
                else f"BUY {qa} {sa[:-3]} / SELL {qb} {sb[:-3]}"
            )
            notional_lakhs = params["notional_pair"] / 100000.0
            print(f"[ENTRY] {eval_dt.strftime('%H:%M')} | {pname} ({sec}) | Z:{m['z_now']:+5.2f} | {act}")
            send_telegram(
                f"🚀 *ENTRY: {pname}* [{sec}]\n"
                f"• Time: `{eval_dt.strftime('%H:%M')}` | Z-Hook: `{m['z_prev']:+.2f}σ` → `{m['z_now']:+.2f}σ`\n"
                f"• Action: *{act}*\n"
                f"• Prices: `{m['pa']:.2f}` / `{m['pb']:.2f}` (₹{notional_lakhs:.1f}L Notional)"
            )


def main():
    active, closed, used, traded_today, sec_cnt = {}, [], set(), set(), {}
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
    banner = (
        f"🤖 *NSE 12-Pair Bot V10-Final Started* [{mode_lbl}]\n"
        f"• Notional/Pair: `₹{params['notional_pair']:,.0f}` | Entry: `±{Z_ENTRY}σ Hook` | Hard SL: `₹{params['hard_sl']:,.0f}`"
    )
    print(banner.replace("*", "").replace("`", ""))
    send_telegram(banner)

    if TEST_MODE_REPLAY_TODAY:
        df = fetch_prices(drop_incomplete_bar=False)
        trading_days = sorted({d.strftime("%Y-%m-%d") for d in df.index.date})
        last_day = df.index[-1].date()
        day_bars = df.loc[df.index.date == last_day].index
        for ts in day_bars:
            process_step(
                df.loc[:ts], ts, trading_days, active, closed, used, traded_today, sec_cnt, state, params
            )
    else:
        last_processed_bar = None
        forced_1510_done = False

        while True:
            now = datetime.datetime.now(IST)
            if now.time() < datetime.time(9, 15):
                time.sleep(30)
                continue
            if now.time() >= datetime.time(15, 15):
                break

            is_1510_exit = now.time() >= EXIT_TIME_LIMIT and not forced_1510_done and bool(active)
            is_bar_boundary = (now.minute % 15 == 0) and (now.second >= 12)

            if is_1510_exit or is_bar_boundary:
                try:
                    df = fetch_prices(drop_incomplete_bar=not is_1510_exit)
                    if not df.empty:
                        latest_bar = df.index[-1]
                        if is_1510_exit or latest_bar != last_processed_bar:
                            trading_days = sorted({d.strftime("%Y-%m-%d") for d in df.index.date})
                            process_step(
                                df, now, trading_days, active, closed, used, traded_today, sec_cnt, state, params
                            )
                            last_processed_bar = latest_bar
                            if is_1510_exit:
                                forced_1510_done = True
                except Exception as e:
                    print(f"[{now.strftime('%H:%M')}] Error: {e}")
                time.sleep(20)
            else:
                time.sleep(5)

    if closed:
        out = pd.DataFrame(closed).drop(columns=["sa", "sb"])
        trade_date = str(out["date"].iloc[0])
        fname = f"paper_trades_v10_{trade_date}.csv"
        out.to_csv(fname, index=False)
        net_sum = out["net_pnl"].sum()
        if not TEST_MODE_REPLAY_TODAY:
            state["equity"] = round(state["equity"] + net_sum, 2)
            save_state(state)
        roi_tot = (net_sum / INITIAL_CAPITAL) * 100
        summary = (
            f"📊 *V10-Final Daily Summary ({trade_date})*\n"
            f"• Trades Completed: `{len(out)} / {MAX_PAIRS_PER_DAY}`\n"
            f"• Net P&L: *₹{net_sum:+,.2f}*\n"
            f"• Capital ROI: `{roi_tot:+.2f}%` | Saved: `{fname}`"
        )
        print(summary.replace("*", "").replace("`", ""))
        send_telegram(summary)
    else:
        msg = f"ℹ️ *V10-Final Daily Summary:* No pairs triggered the `±{Z_ENTRY}σ` reversal hook today."
        print(msg.replace("*", "").replace("`", ""))
        send_telegram(msg)


if __name__ == "__main__":
    main()
