"""ตรวจสัญญาณล่าสุดตามกติกาใน strategy.py (ไม่ส่งคำสั่งซื้อขาย แค่แจ้งให้คุณตัดสินใจเอง)

ตัวอย่าง:
  python live_signal.py                       # ตรวจครั้งเดียว
  python live_signal.py --loop 5              # ตรวจซ้ำทุก 5 นาที
  python live_signal.py --loop 5 --telegram   # แจ้งเตือนเข้า Telegram เมื่อมีสัญญาณใหม่

Telegram: ตั้ง environment variable TELEGRAM_BOT_TOKEN และ TELEGRAM_CHAT_ID ก่อน (ดู README)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from data import load_prices
from strategy import Params, add_indicators, generate_signals, position_size_oz

STATE_FILE = Path(__file__).parent / "output" / "last_signal.json"
BAR_LENGTH = {"H1": pd.Timedelta(hours=1), "H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1)}
SIDE_NAME = {1: "BUY", -1: "SELL", 0: "ไม่มีสัญญาณ"}
TREND_NAME = {1: "ขาขึ้น", -1: "ขาลง", 0: "ไม่ชัดเจน"}


def closed_bars(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """ตัดแท่งสุดท้ายทิ้งถ้ายังไม่ปิด สัญญาณต้องมาจากแท่งที่ปิดแล้วเท่านั้น (เหมือนใน backtest)"""
    if pd.Timestamp.now(tz="UTC") < df.index[-1] + BAR_LENGTH[timeframe]:
        return df.iloc[:-1]
    return df


def check(a: argparse.Namespace, p: Params) -> dict:
    df = closed_bars(load_prices(a.source, a.timeframe, a.csv, a.symbol), a.timeframe)
    d = add_indicators(df, p)
    sig = generate_signals(d, p)
    last = d.iloc[-1]
    side = int(sig.iloc[-1])
    info = {"bar_time": d.index[-1], "close": float(last["close"]), "trend": int(last["trend"]),
            "rsi": float(last["rsi"]), "atr": float(last["atr"]), "side": side,
            "recent": [(t, int(s)) for t, s in sig[sig != 0].tail(5).items()]}
    if side != 0:
        stop_dist = p.sl_atr * info["atr"]
        size = position_size_oz(a.equity, a.risk, stop_dist, a.spread, info["close"], 20.0)
        info.update({"sl": info["close"] - side * stop_dist,
                     "tp": info["close"] + side * p.tp_atr * info["atr"],
                     "lots": size / 100, "risk_usd": (stop_dist + a.spread) * size})
    return info


def format_message(info: dict, a: argparse.Namespace) -> str:
    bkk = info["bar_time"].tz_convert("Asia/Bangkok")
    lines = [
        f"ทอง {a.timeframe} | แท่งปิดล่าสุด {bkk:%Y-%m-%d %H:%M} (เวลาไทย)",
        f"ราคาปิด {info['close']:,.2f} | เทรนด์ {TREND_NAME[info['trend']]} | RSI {info['rsi']:.1f} | ATR {info['atr']:.2f}",
        f"สัญญาณ: {SIDE_NAME[info['side']]}",
    ]
    if info["side"] != 0:
        lines += [
            f"  ราคาอ้างอิง  {info['close']:,.2f} (backtest เข้าที่ราคาเปิดแท่งถัดไป)",
            f"  Stop loss    {info['sl']:,.2f}",
            f"  Take profit  {info['tp']:,.2f}",
            f"  ขนาดไม้      {info['lots']:.2f} lot (พอร์ต {a.equity:,.0f} USD เสี่ยง {a.risk:g}% = ราว {info['risk_usd']:,.0f} USD)",
            "  หมายเหตุ: เป็นผลจากกติกาอัตโนมัติ ไม่ใช่คำแนะนำการลงทุน",
        ]
    return "\n".join(lines)


def send_telegram(text: str) -> None:
    token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("(ข้าม Telegram: ยังไม่ได้ตั้ง TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
        return
    body = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    try:
        urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=body, timeout=15)
    except Exception as e:  # แจ้งเตือนล้มเหลวไม่ควรทำให้ลูปหยุด
        print(f"ส่ง Telegram ไม่สำเร็จ: {type(e).__name__}")


def is_new_signal(info: dict, timeframe: str) -> bool:
    """กันแจ้งซ้ำ: จำเวลาแท่งของสัญญาณล่าสุดที่แจ้งไปแล้ว"""
    key = f"{timeframe}:{info['bar_time'].isoformat()}:{info['side']}"
    last = json.loads(STATE_FILE.read_text())["key"] if STATE_FILE.exists() else None
    if key == last:
        return False
    STATE_FILE.parent.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps({"key": key}))
    return True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="ตรวจสัญญาณ XAUUSD ล่าสุด")
    ap.add_argument("--source", choices=["yahoo", "mt5", "csv"], default="yahoo")
    ap.add_argument("--timeframe", choices=["H1", "H4", "D1"], default="H1")
    ap.add_argument("--csv")
    ap.add_argument("--symbol")
    ap.add_argument("--equity", type=float, default=10_000.0, help="ขนาดพอร์ต (USD) ใช้คำนวณขนาดไม้")
    ap.add_argument("--risk", type=float, default=1.0, help="%% ของพอร์ตที่เสี่ยงต่อไม้")
    ap.add_argument("--spread", type=float, default=0.30)
    ap.add_argument("--ema-fast", type=int, default=Params.ema_fast)
    ap.add_argument("--ema-slow", type=int, default=Params.ema_slow)
    ap.add_argument("--ema-trend", type=int, default=Params.ema_trend)
    ap.add_argument("--rsi-level", type=float, default=Params.rsi_level)
    ap.add_argument("--sl-atr", type=float, default=Params.sl_atr)
    ap.add_argument("--tp-atr", type=float, default=Params.tp_atr)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--loop", type=float, default=0, metavar="MINUTES", help="ตรวจซ้ำทุกกี่นาที (0 = ครั้งเดียว)")
    ap.add_argument("--telegram", action="store_true", help="ส่งแจ้งเตือนเมื่อมีสัญญาณใหม่")
    a = ap.parse_args()
    p = Params(ema_fast=a.ema_fast, ema_slow=a.ema_slow, ema_trend=a.ema_trend, rsi_level=a.rsi_level,
               sl_atr=a.sl_atr, tp_atr=a.tp_atr, long_only=a.long_only)

    while True:
        try:
            info = check(a, p)
            msg = format_message(info, a)
            print(msg)
            if info["recent"] and not a.loop:
                print("สัญญาณ 5 ครั้งล่าสุด: " + ", ".join(
                    f"{t.tz_convert('Asia/Bangkok'):%m-%d %H:%M} {SIDE_NAME[s]}" for t, s in info["recent"]))
            if info["side"] != 0 and a.telegram and is_new_signal(info, a.timeframe):
                send_telegram(msg)
        except Exception as e:
            if not a.loop:
                raise
            print(f"ตรวจรอบนี้ไม่สำเร็จ: {e}")
        if not a.loop:
            break
        print(f"--- รอ {a.loop:g} นาที (กด Ctrl+C เพื่อหยุด) ---", flush=True)
        time.sleep(a.loop * 60)


if __name__ == "__main__":
    main()
