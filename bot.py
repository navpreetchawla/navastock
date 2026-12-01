import os
import time
import datetime
import pytz
import requests
import pandas as pd
import numpy as np
import yfinance as yf

TEST_MODE_REPLAY_TODAY = False
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TG_BASE = "".join(["https://", "api.", "telegram.", "org", "/bot"]) + TELEGRAM_BOT_TOKEN

CAPITAL = 600000
LEVERAGE = 5
MAX_PAIRS_PER_DAY = 6
MAX_PAIRS_PER_SECTOR = 2
NOTIONAL_PER_PAIR = (CAPITAL * LEVERAGE) / MAX_PAIRS_PER_DAY
NOTIONAL_PER_LEG = NOTIONAL_PER_PAIR / 2
COST_PER_PAIR = 250.0

Z_ENTRY = 2.0
Z_EXIT_TARGET = 0.0
Z_STOP_LOSS = 3.2
MIN_TARGET_GROSS_PNL = 400.0
ENTRY_START = datetime.time(10, 15)
ENTRY_END = datetime.time(13, 30)
EXIT_TIME_LIMIT = datetime.time(15, 10)
LOOKBACK = 20
TIMEFRAME = "15m"
IST = pytz.timezone("Asia/Kolkata")

PAIRS_WATCHLIST = [
    ("ICICIBANK.NS", "AXISBANK.NS", "Fixed", "Banking"),
    ("SBIN.NS", "BANKBARODA.NS", "Fixed", "Banking"),
    ("INFY.NS", "TCS.NS", "Fixed", "IT"),
    ("HCLTECH.NS", "TECHM.NS", "Fixed", "IT"),
    ("TATASTEEL.NS", "JSWSTEEL.NS", "Fixed", "Metals"),
    ("HINDALCO.NS", "VEDL.NS", "Fixed", "Metals"),
    ("PNB.NS", "CANBK.NS", "Buffer", "Banking"),
    ("HDFCBANK.NS", "KOTAKBANK.NS", "Buffer", "Banking"),
    ("WIPRO.NS", "LTM.NS", "Buffer", "IT"),
    ("BPCL.NS", "IOC.NS", "Buffer", "Oil & Gas"),
    ("M&M.NS", "MARUTI.NS", "Buffer", "Auto"),
    ("BAJAJ-AUTO.NS", "EICHERMOT.NS", "Buffer", "Auto"),
    ("SUNPHARMA.NS", "CIPLA.NS", "Buffer", "Pharma"),
    ("HINDUNILVR.NS", "BRITANNIA.NS", "Buffer", "FMCG"),
    ("BEL.NS", "HAL.NS", "Buffer", "Defense"),
]

def send_telegram(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            TG_BASE + "/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as e:
        print(f"Telegram send failed: {e}")

def fetch_all_prices():
    tickers = sorted({sym for sa, sb, _, _ in PAIRS_WATCHLIST for sym in (sa, sb)})
    raw = yf.download(tickers, period="7d", interval=TIMEFRAME, auto_adjust=True, progress=False)
    data = raw.get("Close") if isinstance(raw.columns, pd.MultiIndex) else raw
    data = data.dropna(axis=1, how="all").ffill().dropna()
    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC").tz_convert(IST)
    else:
        data.index = data.index.tz_convert(IST)
    return data

def get_metrics(df_slice, sym_a, sym_b):
    if sym_a not in df_slice.columns or sym_b not in df_slice.columns:
        return None
    sa = df_slice.get(sym_a).tail(LOOKBACK + 5)
    sb = df_slice.get(sym_b).tail(LOOKBACK + 5)
    if len(sa) < LOOKBACK:
        return None
    ratio = sa / sb
    mean = ratio.rolling(LOOKBACK).mean().iloc[-1]
    std = ratio.rolling(LOOKBACK).std().iloc[-1]
    if std == 0 or np.isnan(std):
        return None
    z = (ratio.iloc[-1] - mean) / std
    cov_xy = float(sa.tail(LOOKBACK).cov(sb.tail(LOOKBACK)))
    var_y = float(sb.tail(LOOKBACK).var())
    gamma = cov_xy / var_y if var_y != 0 else 1.0
    return {"pa": float(sa.iloc[-1]), "pb": float(sb.iloc[-1]), "z": float(z), "gamma": round(gamma, 3)}

def process_bar(df_slice, ts, active, closed, used, traded_today, sec_counts):
    t = ts.time()
    for pname in list(active.keys()):
        tr = active.get(pname)
        m = get_metrics(df_slice, tr.get("sa"), tr.get("sb"))
        if not m:
            continue
        if tr.get("dir") == "SHORT":
            gross = (tr.get("ea") - m.get("pa")) * tr.get("qa") + (m.get("pb") - tr.get("eb")) * tr.get("qb")
        else:
            gross = (m.get("pa") - tr.get("ea")) * tr.get("qa") + (tr.get("eb") - m.get("pb")) * tr.get("qb")

        reason = None
        hit_zero = (tr.get("dir") == "SHORT" and m.get("z") <= Z_EXIT_TARGET) or (
            tr.get("dir") == "LONG" and m.get("z") >= Z_EXIT_TARGET
        )
        if t >= EXIT_TIME_LIMIT:
            reason = "Time Exit (15:10)"
        elif hit_zero and gross >= MIN_TARGET_GROSS_PNL:
            reason = "Target (0.0σ)"
        elif abs(m.get("z")) >= Z_STOP_LOSS:
            reason = f"Stop-Loss ({m.get('z'):+.2f}σ)"

        if reason:
            net = gross - COST_PER_PAIR
            roi = (net / (NOTIONAL_PER_PAIR / LEVERAGE)) * 100
            tr.update({
                "exit_time": ts.strftime("%H:%M"),
                "exit_a": round(m.get("pa"), 2),
                "exit_b": round(m.get("pb"), 2),
                "exit_z": round(m.get("z"), 2),
                "reason": reason,
                "gross_pnl": round(gross, 2),
                "costs": COST_PER_PAIR,
                "net_pnl": round(net, 2),
                "roi_pct": round(roi, 2),
            })
            closed.append(tr)
            used.discard(tr.get("sa"))
            used.discard(tr.get("sb"))
            del active[pname]
            print(f"[EXIT] {ts.strftime('%H:%M')} | {pname} | {reason} | Net: ₹{net:+8.2f} ({roi:+.2f}%)")
            icon = "✅" if net >= 0 else "🛑"
            send_telegram(
                f"{icon} *EXIT: {pname}* ({tr.get('sector')})\n"
                f"• Time: `{ts.strftime('%H:%M')}` | Reason: *{reason}*\n"
                f"• Exit Prices: `{m.get('pa'):.2f}` / `{m.get('pb'):.2f}`\n"
                f"• Net P&L: *₹{net:+,.2f}* (`{roi:+.2f}%` margin ROI)"
            )

    if ENTRY_START <= t <= ENTRY_END:
        cands = []
        for sa, sb, pool, sec in PAIRS_WATCHLIST:
            pname = f"{sa[:-3]}/{sb[:-3]}"
            if pname in active or pname in traded_today:
                continue
            if sa in used or sb in used:
                continue
            if sec_counts.get(sec, 0) >= MAX_PAIRS_PER_SECTOR:
                continue
            m = get_metrics(df_slice, sa, sb)
            if m and Z_ENTRY <= abs(m.get("z")) < Z_STOP_LOSS:
                cands.append((abs(m.get("z")), 1 if pool == "Fixed" else 0, sa, sb, pool, sec, m))
        cands.sort(reverse=True)
        for _, _, sa, sb, pool, sec, m in cands:
            if len(active) + len(closed) >= MAX_PAIRS_PER_DAY:
                break
            if sa in used or sb in used or sec_counts.get(sec, 0) >= MAX_PAIRS_PER_SECTOR:
                continue
            pname = f"{sa[:-3]}/{sb[:-3]}"
            direction = "SHORT" if m.get("z") >= Z_ENTRY else "LONG"
            qa = int(round(NOTIONAL_PER_LEG / m.get("pa")))
            qb = int(round(NOTIONAL_PER_LEG / m.get("pb")))
            active[pname] = {
                "date": ts.strftime("%Y-%m-%d"),
                "pair": pname,
                "pool": pool,
                "sector": sec,
                "sa": sa,
                "sb": sb,
                "dir": direction,
                "entry_time": ts.strftime("%H:%M"),
                "entry_z": round(m.get("z"), 2),
                "gamma": m.get("gamma"),
                "ea": round(m.get("pa"), 2),
                "eb": round(m.get("pb"), 2),
                "qa": qa,
                "qb": qb,
            }
            used.add(sa)
            used.add(sb)
            traded_today.add(pname)
            sec_counts[sec] = sec_counts.get(sec, 0) + 1
            act = f"SELL {qa} {sa[:-3]} / BUY {qb} {sb[:-3]}" if direction == "SHORT" else f"BUY {qa} {sa[:-3]} / SELL {qb} {sb[:-3]}"
            print(f"[ENTRY] {ts.strftime('%H:%M')} | {pname} ({sec}) | Z:{m.get('z'):+5.2f} | {act}")
            send_telegram(
                f"🚀 *ENTRY: {pname}* [{pool} | {sec}]\n"
                f"• Time: `{ts.strftime('%H:%M')}` | Z-Score: `{m.get('z'):+.2f}σ`\n"
                f"• Action: *{act}*\n"
                f"• Prices: `{m.get('pa'):.2f}` / `{m.get('pb'):.2f}` (₹5L Notional)"
            )

def main():
    active, closed, used, traded_today, sec_counts = {}, [], set(), set(), {}
    mode_lbl = "REPLAY MODE" if TEST_MODE_REPLAY_TODAY else "LIVE PAPER MODE"
    banner = f"🤖 *NSE 15-Pair Paper Bot Started* [{mode_lbl}]\nCapital: `₹{CAPITAL:,.0f}` (5x MIS) | Max 6 Pairs"
    print(banner.replace("*", "").replace("`", ""))
    send_telegram(banner)

    if TEST_MODE_REPLAY_TODAY:
        df = fetch_all_prices()
        last_day = df.index[-1].date()
        day_bars = df.loc[df.index.date == last_day].index
        for ts in day_bars:
            process_bar(df.loc[:ts], ts, active, closed, used, traded_today, sec_counts)
    else:
        while True:
            now = datetime.datetime.now(IST)
            if now.time() < datetime.time(9, 15):
                time.sleep(60)
                continue
            if now.time() >= datetime.time(15, 15):
                break
            try:
                df = fetch_all_prices()
                process_bar(df, now, active, closed, used, traded_today, sec_counts)
            except Exception as e:
                print(f"[{now.strftime('%H:%M')}] Error: {e}")
            time.sleep(300)

    if closed:
        out = pd.DataFrame(closed).drop(columns=["sa", "sb"])
        trade_date = str(out.get("date").values.item(0))
        fname = f"paper_trades_v2_{trade_date}.csv"
        out.to_csv(fname, index=False)
        net_sum = out["net_pnl"].sum()
        roi_tot = (net_sum / CAPITAL) * 100
        summary = (
            f"📊 *Daily Summary ({trade_date})*\n"
            f"• Trades Completed: `{len(out)} / {MAX_PAIRS_PER_DAY}`\n"
            f"• Net P&L: *₹{net_sum:+,.2f}*\n"
            f"• Capital ROI: `{roi_tot:+.2f}%` | Saved: `{fname}`"
        )
        print(summary.replace("*", "").replace("`", ""))
        send_telegram(summary)
    else:
        msg = "ℹ️ *Daily Summary:* No pairs crossed ±2.0σ during today's window."
        print(msg.replace("*", ""))
        send_telegram(msg)

if __name__ == "__main__":
    main()
