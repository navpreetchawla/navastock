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
TEST_MODE_REPLAY_TODAY = False          # True = replay most recent trading day; False = live paper mode
COMPOUND_CAPITAL = False                # True = scale notional with realized P&L; False = fixed ₹9L/pair

# Parallel 2nd Trade Config (Leader-Laggard 1.8% 1h Divergence Spread)
ENABLE_SECOND_TRADE = True              # True = run 2nd trade slot in parallel with V10 pairs
SECOND_TRADE_SPREAD_THRESH = 0.018      # 1.8% 1-hour (4-bar) return spread
SECOND_TRADE_NOTIONAL = 900000.0        # ₹9L total notional (₹4.5L Long Leader + ₹4.5L Short Laggard)
SECOND_TRADE_TARGET_INR = 2200.0        # Gross target profit before ₹415 charges
SECOND_TRADE_SL_INR = -3750.0           # Hard gross stop-loss
SECOND_TRADE_ENTRY_END = datetime.time(13, 0)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TG_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
STATE_FILE = "v10_state.json"

INITIAL_CAPITAL = 600000.0
LEVERAGE = 5
MAX_CONCURRENT_PAIRS = 3                # Combined V10 pairs + active 2nd trade cap (3 x ₹9L = ₹27L)
MAX_PAIRS_PER_DAY = 4                   # Allows recycled V10 slots if morning trades close before 13:15
MAX_PAIRS_PER_SECTOR = 1
BASE_NOTIONAL_PER_PAIR = 900000.0       # ₹9,00,000 notional per pair (₹4,50,000 per leg)
COST_PER_PAIR = 415.0                   # Actual NSE MIS STT (0.025% sell) + brokerage + charges for ₹9L

Z_ENTRY = 2.4
Z_EXIT_TARGET = 0.2
BASE_HARD_SL_INR = -3750.0
BASE_TARGET_EARLY = 950.0               # Target gross before 14:15 IST (nets ₹535+ after ₹415 fees)
BASE_TARGET_LATE = 600.0                # Step-down target gross from 14:15 to 15:10 IST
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


def total_active_slots(active, second_trade):
    return len(active) + (1 if second_trade is not None else 0)


def process_step(
    df_slice, eval_dt, trading_days, active, closed, used, traded_today, sec_cnt, state, params, second_ctx
):
    t = eval_dt.time()
    trade_date_str = eval_dt.strftime("%Y-%m-%d")
    cooldowns = state["cooldowns"]

    # 1. Evaluate Exits for Active V10 Pairs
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

    # 2. Evaluate Exit for Active Parallel 2nd Trade (Leader-Laggard Spread)
    st_pos = second_ctx.get("pos")
    if st_pos is not None:
        if st_pos["long"] in df_slice.columns and st_pos["short"] in df_slice.columns:
            pa = float(df_slice[st_pos["long"]].dropna().iloc[-1])
            pb = float(df_slice[st_pos["short"]].dropna().iloc[-1])
            gross = (pa - st_pos["ea"]) * st_pos["qa"] + (st_pos["eb"] - pb) * st_pos["qb"]

            st_reason = None
            if t >= EXIT_TIME_LIMIT:
                st_reason = "Time Exit (15:10)"
            elif gross <= SECOND_TRADE_SL_INR:
                st_reason = "2nd Trade Hard SL"
            elif gross >= SECOND_TRADE_TARGET_INR:
                st_reason = "2nd Trade Target"

            if st_reason:
                net = gross - COST_PER_PAIR
                roi = (net / (SECOND_TRADE_NOTIONAL / LEVERAGE)) * 100
                pname = f"LL:{st_pos['long'][:-3]}/{st_pos['short'][:-3]}"
                closed.append({
                    "date": trade_date_str,
                    "trade_type": "2ND_LEADER_LAGGARD",
                    "pair": pname,
                    "pool": "LeaderLaggard",
                    "sector": "Cross-Sectional",
                    "sa": st_pos["long"],
                    "sb": st_pos["short"],
                    "dir": "SPREAD",
                    "entry_time": st_pos["entry_time"],
                    "exit_time": eval_dt.strftime("%H:%M"),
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

                print(f"[2ND-EXIT] {eval_dt.strftime('%H:%M')} | {pname} | {st_reason} | Net: ₹{net:+8.2f}")
                icon = "✅" if net >= 0 else "🛑"
                send_telegram(
                    f"{icon} *2ND-TRADE EXIT: {pname}*\n"
                    f"• Time: `{eval_dt.strftime('%H:%M')}` | Reason: *{st_reason}*\n"
                    f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` margin ROI)"
                )

    # 3 & 4. Parallel Entry Evaluation (V10 Pairs + 2nd Trade Leader-Laggard Spread)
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
            if total_active_slots(active, second_ctx.get("pos")) >= MAX_CONCURRENT_PAIRS:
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
                "trade_type": "V10_PAIR",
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

        # Parallel 2nd Trade Entry (Leader-Laggard Spread)
        if (
            ENABLE_SECOND_TRADE
            and second_ctx.get("pos") is None
            and not second_ctx.get("traded_today")
            and t <= SECOND_TRADE_ENTRY_END
            and total_active_slots(active, None) < MAX_CONCURRENT_PAIRS
        ):
            ret4 = df_slice.pct_change(4, fill_method=None).iloc[-1].dropna()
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
                    qa = int(round(leg_notional / ea))
                    qb = int(round(leg_notional / eb))

                    second_ctx["pos"] = {
                        "long": best_sym,
                        "short": worst_sym,
                        "ea": ea,
                        "eb": eb,
                        "qa": qa,
                        "qb": qb,
                        "spread": spread,
                        "entry_time": eval_dt.strftime("%H:%M"),
                    }
                    second_ctx["traded_today"] = True
                    used.update([best_sym, worst_sym])

                    act_2nd = f"BUY {qa} {best_sym[:-3]} / SELL {qb} {worst_sym[:-3]}"
                    print(
                        f"[2ND-ENTRY] {eval_dt.strftime('%H:%M')} | L:{best_sym[:-3]} / S:{worst_sym[:-3]} "
                        f"| Spread:{spread*100:.2f}% | {act_2nd}"
                    )
                    send_telegram(
                        f"⚡ *2ND-TRADE ENTRY (Leader-Laggard)*\n"
                        f"• Time: `{eval_dt.strftime('%H:%M')}` | 1h Spread: `+{spread*100:.2f}%`\n"
                        f"• Action: *{act_2nd}*\n"
                        f"• Prices: `{ea:.2f}` / `{eb:.2f}` (₹{SECOND_TRADE_NOTIONAL/100000:.1f}L Notional)"
                    )


def main():
    active, closed, used, traded_today, sec_cnt = {}, [], set(), set(), {}
    second_ctx = {"pos": None, "traded_today": False}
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
    sec_status = "PARALLEL ON (1.8% Spread)" if ENABLE_SECOND_TRADE else "OFF"
    banner = (
        f"🤖 *NSE 12-Pair Bot V10-Final Started* [{mode_lbl}]\n"
        f"• Notional/Pair: `₹{params['notional_pair']:,.0f}` | Entry: `±{Z_ENTRY}σ Hook` | 2nd Trade: `{sec_status}`"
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
                df.loc[:ts], ts, trading_days, active, closed, used, traded_today, sec_cnt, state, params, second_ctx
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

            has_open = bool(active) or (second_ctx.get("pos") is not None)
            is_1510_exit = now.time() >= EXIT_TIME_LIMIT and not forced_1510_done and has_open
            is_bar_boundary = (now.minute % 15 == 0) and (now.second >= 12)

            if is_1510_exit or is_bar_boundary:
                try:
                    df = fetch_prices(drop_incomplete_bar=not is_1510_exit)
                    if not df.empty:
                        latest_bar = df.index[-1]
                        if is_1510_exit or latest_bar != last_processed_bar:
                            trading_days = sorted({d.strftime("%Y-%m-%d") for d in df.index.date})
                            process_step(
                                df, now, trading_days, active, closed, used, traded_today, sec_cnt, state, params, second_ctx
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
        out = pd.DataFrame(closed).drop(columns=["sa", "sb"], errors="ignore")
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
            f"• Trades Completed: `{len(out)}`\n"
            f"• Net P&L: *₹{net_sum:+,.2f}*\n"
            f"• Capital ROI: `{roi_tot:+.2f}%` | Saved: `{fname}`"
        )
        print(summary.replace("*", "").replace("`", ""))
        send_telegram(summary)
    else:
        msg = f"ℹ️ *V10-Final Daily Summary:* No trades triggered today."
        print(msg.replace("*", "").replace("`", ""))
        send_telegram(msg)


if __name__ == "__main__":
    main()
