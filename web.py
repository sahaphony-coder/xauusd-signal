"""เว็บแดชบอร์ดทอง: แนวโน้ม สัญญาณซื้อ/ขาย และจุดเข้า/ออกของทุกรอบ

รัน:
  python web.py                 แล้วเปิด http://127.0.0.1:8000
  python web.py --telegram      ส่งแจ้งเตือนเข้า Telegram ด้วย (ตั้ง TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID ก่อน)

เว็บนี้ใช้กติกาและตัวจำลองชุดเดียวกับ backtest.py ทุกอย่างที่เห็นบนกราฟจึงตรงกับผล backtest
ไม่มีการส่งคำสั่งซื้อขาย เซิร์ฟเวอร์เปิดให้เข้าได้จากเครื่องนี้เท่านั้น (127.0.0.1)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from backtest import BTConfig, compute_metrics, run_backtest
from data import TIMEFRAMES as RESAMPLE_RULE, load_prices, merge_history, resample
from live_signal import BAR_LENGTH, send_telegram
from strategy import Params, add_indicators

WEB_DIR = Path(__file__).parent / "web"
STATE_FILE = Path(__file__).parent / "output" / "web_alert_state.json"
TIMEFRAMES = ["H1", "H4", "D1"]
CACHE_SECONDS = 60
REASON_TH = {"stop": "ชน stop loss", "target": "ถึงเป้ากำไร", "stop_gap": "ราคาเปิดกระโดดข้าม stop loss",
             "target_gap": "ราคาเปิดกระโดดข้ามเป้ากำไร", "time": "ครบเวลาถือ", "end_of_data": "ยังเปิดอยู่"}
SIDE_TH = {"BUY": "ซื้อ", "SELL": "ขาย"}


class App:
    def __init__(self, a: argparse.Namespace):
        self.args = a
        self.params = Params(long_only=a.long_only)
        self.cfg = BTConfig(initial_equity=a.equity, risk_pct=a.risk, spread=a.spread)
        self._cache: dict[str, tuple[float, dict]] = {}
        self.history: pd.DataFrame | None = None  # ประวัติแท่งรายชั่วโมงที่ต้องยึดไว้ (build_static.py ตั้งให้)
        self._hourly: pd.DataFrame | None = None
        self._lock = threading.Lock()  # yfinance ไม่ปลอดภัยเมื่อเรียกพร้อมกันหลายเธรด

    def analysis(self, tf: str) -> dict:
        with self._lock:
            hit = self._cache.get(tf)
            if hit and time.time() - hit[0] < CACHE_SECONDS:
                return hit[1]
            result = self._build(tf)
            self._cache[tf] = (time.time(), result)
            return result

    def full(self, tf: str) -> dict:
        """ข้อมูลของกรอบเวลา tf พร้อมสรุปแนวโน้มของทุกกรอบเวลา (สิ่งที่หน้าเว็บใช้ต่อการโหลดหนึ่งครั้ง)"""
        data = dict(self.analysis(tf))
        overview = []
        for other in TIMEFRAMES:
            try:
                overview.append(self.analysis(other)["trend"])
            except Exception as e:
                overview.append({"timeframe": other, "error": str(e)})
        data["overview"] = overview
        return data

    def _load(self, tf: str) -> pd.DataFrame:
        a = self.args
        if self.history is None or a.source != "yahoo" or tf == "D1":
            return load_prices(a.source, tf, a.csv, a.symbol)
        # ดึงรายชั่วโมงครั้งเดียวแล้วใช้ทั้ง H1 และ H4 ทั้งสองกรอบจึงมาจากแท่งชุดเดียวกัน
        if self._hourly is None:
            self._hourly = merge_history(self.history, load_prices("yahoo", "H1", symbol=a.symbol))
        return self._hourly if tf == "H1" else resample(self._hourly, RESAMPLE_RULE[tf])

    def _build(self, tf: str) -> dict:
        a, p, cfg = self.args, self.params, self.cfg
        df = self._load(tf)
        forming = bool(pd.Timestamp.now(tz="UTC") < df.index[-1] + BAR_LENGTH[tf])
        d = add_indicators(df, p)
        # รันตัวจำลองบนข้อมูลทั้งหมด รวมแท่งที่ยังไม่ปิด: การเข้าไม้ใช้สัญญาณของแท่งที่ปิดแล้วเสมอ
        # ส่วนการชน SL/TP ในแท่งปัจจุบันเป็นเรื่องที่เกิดขึ้นจริงแล้ว จึงไม่มีสัญญาณที่เปลี่ยนใจภายหลัง
        trades, equity = run_backtest(df, p, cfg)
        m = compute_metrics(trades, equity, df, cfg)
        closed = d.iloc[:-1] if forming else d

        rows = []
        for n, t in enumerate(trades.itertuples(index=False), start=1):
            is_open = t.reason == "end_of_data"
            rows.append({
                "n": n, "side": t.side, "open": is_open,
                "entry_t": _ts(t.entry_time), "exit_t": None if is_open else _ts(t.exit_time),
                "entry": _r(t.entry), "exit": _r(t.exit), "sl": _r(t.sl), "tp": _r(t.tp),
                "lots": _r(t.lots), "pnl": _r(t.pnl), "r": _r(t.r_multiple, 2),
                "reason": t.reason, "reason_th": REASON_TH.get(t.reason, t.reason), "bars": int(t.bars_held),
            })
        state, alert = self._state(tf, d, df, rows, forming)

        return {
            "timeframe": tf,
            "label": a.symbol or ("XAUUSD" if a.source == "mt5" else "Gold Futures GC=F" if a.source == "yahoo" else Path(a.csv).stem),
            "source": a.source, "updated": int(time.time()), "forming": forming,
            "live_price": _r(df["close"].iloc[-1]),
            "params": {"ema_fast": p.ema_fast, "ema_slow": p.ema_slow, "ema_trend": p.ema_trend,
                       "rsi_period": p.rsi_period, "rsi_level": p.rsi_level, "sl_atr": p.sl_atr,
                       "tp_atr": p.tp_atr, "long_only": p.long_only},
            "config": {"equity": cfg.initial_equity, "risk_pct": cfg.risk_pct, "spread": cfg.spread},
            "bars": {"t": [int(x) for x in d.index.as_unit("s").asi8],
                     "o": _col(d["open"]), "h": _col(d["high"]), "l": _col(d["low"]), "c": _col(d["close"]),
                     "e1": _col(d["ema_fast"]), "e2": _col(d["ema_slow"]), "e3": _col(d["ema_trend"]),
                     "rsi": _col(d["rsi"], 1)},
            "trades": rows, "state": state, "alert": alert, "trend": _trend_summary(closed, tf),
            "metrics": {"years": _r(m["years"], 1), "trades": int(m["trades"]), "win_rate": _r(m["win_rate"], 4),
                        "profit_factor": _r(m["profit_factor"]), "total_return": _r(m["total_return"], 4),
                        "buy_hold_return": _r(m["buy_hold_return"], 4), "max_drawdown": _r(m["max_drawdown"], 4),
                        "final_equity": _r(m["final_equity"])},
        }

    def _state(self, tf: str, d: pd.DataFrame, df: pd.DataFrame, rows: list, forming: bool) -> tuple[dict, dict]:
        """สถานะตอนนี้ตามกติกา + ข้อความแจ้งเตือน (key เปลี่ยนเมื่อมีเหตุการณ์ใหม่: เปิดรอบ ปิดรอบ หรือสัญญาณรอเข้า)"""
        from strategy import generate_signals, position_size_oz
        p, cfg = self.params, self.cfg
        last = rows[-1] if rows else None
        name = f"ทอง {tf}"
        if last and last["open"]:
            kind = "new" if last["entry_t"] == _ts(df.index[-1]) else "holding"
            side = SIDE_TH[last["side"]]
            return ({"kind": kind, "side": last["side"], "trade": last["n"]},
                    {"key": f"{tf}:open:{last['entry_t']}", "title": f"{name}: สัญญาณ{side}",
                     "body": f"เข้า {last['entry']:,.2f} | Stop loss {last['sl']:,.2f} | "
                             f"Take profit {last['tp']:,.2f} | {last['lots']:.2f} lot"})
        sig = int(generate_signals(d, p).iloc[-1])
        if not forming and sig != 0:  # แท่งล่าสุดปิดแล้วและมีสัญญาณ จะเข้าเมื่อเปิดแท่งถัดไป
            close, atr = float(d["close"].iloc[-1]), float(d["atr"].iloc[-1])
            equity = cfg.initial_equity + sum(r["pnl"] for r in rows)
            stop = p.sl_atr * atr
            lots = position_size_oz(equity, cfg.risk_pct, stop, cfg.spread, close, cfg.max_leverage) / 100
            side_en = "BUY" if sig == 1 else "SELL"
            st = {"kind": "pending", "side": side_en, "ref": _r(close), "sl": _r(close - sig * stop),
                  "tp": _r(close + sig * p.tp_atr * atr), "lots": _r(lots)}
            return st, {"key": f"{tf}:pending:{_ts(d.index[-1])}", "title": f"{name}: สัญญาณ{SIDE_TH[side_en]}",
                        "body": f"เข้าเมื่อเปิดแท่งถัดไป ราคาอ้างอิง {close:,.2f} | Stop loss {st['sl']:,.2f} | "
                                f"Take profit {st['tp']:,.2f} | {lots:.2f} lot"}
        if last:
            return ({"kind": "wait"},
                    {"key": f"{tf}:closed:{last['exit_t']}", "title": f"{name}: ปิดรอบ{SIDE_TH[last['side']]}",
                     "body": f"ออกที่ {last['exit']:,.2f} ({last['reason_th']}) "
                             f"{last['pnl']:+,.2f} USD ({last['r']:+.2f}R)"})
        return {"kind": "wait"}, {"key": f"{tf}:none", "title": name, "body": "ยังไม่มีรอบเทรด"}


def _trend_summary(closed: pd.DataFrame, tf: str) -> dict:
    last = closed.iloc[-1]
    tr = closed["trend"].to_numpy()
    start = len(tr) - 1
    while start > 0 and tr[start - 1] == tr[-1]:
        start -= 1
    ref = closed["ema_trend"].iloc[-21] if len(closed) > 21 else np.nan
    return {
        "timeframe": tf, "trend": int(last["trend"]), "bar_t": _ts(closed.index[-1]),
        "since_t": _ts(closed.index[start]), "bars_in_state": int(len(tr) - start),
        "close": _r(last["close"]), "ema_fast": _r(last["ema_fast"]), "ema_slow": _r(last["ema_slow"]),
        "ema_trend": _r(last["ema_trend"]),
        "vs_ema_trend_pct": _r((last["close"] / last["ema_trend"] - 1) * 100),
        "ema_trend_rising": None if pd.isna(ref) else bool(last["ema_trend"] > ref),
        "rsi": _r(last["rsi"], 1), "rsi_prev": _r(closed["rsi"].iloc[-2], 1), "atr": _r(last["atr"]),
    }


def _ts(t) -> int:
    return int(pd.Timestamp(t).timestamp())


def _r(x, nd: int = 2):
    return None if x is None or pd.isna(x) or np.isinf(x) else round(float(x), nd)


def _col(s: pd.Series, nd: int = 2) -> list:
    return [None if np.isnan(v) else round(float(v), nd) for v in s.to_numpy(dtype=float)]


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            # หน้าเว็บขอ data/<กรอบเวลา>.json เสมอ: ที่นี่คำนวณสดให้ ส่วนเว็บนิ่ง (build_static.py) เป็นไฟล์จริงชื่อเดียวกัน
            tf = None
            if url.path.startswith("/data/") and url.path.endswith(".json"):
                tf = url.path[len("/data/"):-len(".json")].upper()
            elif url.path == "/api/analysis":
                tf = parse_qs(url.query).get("timeframe", ["H1"])[0].upper()
            if tf is not None:
                if tf not in TIMEFRAMES:
                    return self._json(400, {"error": f"timeframe ต้องเป็น {', '.join(TIMEFRAMES)}"})
                try:
                    return self._json(200, app.full(tf))
                except Exception as e:
                    return self._json(500, {"error": str(e)})
            self._json(404, {"error": "ไม่พบหน้านี้"})

        def _json(self, code: int, obj: dict):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):  # ไม่พิมพ์ log ทุก request
            pass

    return Handler


def telegram_loop(app: App, timeframes: list[str]) -> None:
    """ส่ง Telegram เมื่อ alert key เปลี่ยน (เปิดรอบใหม่ / ปิดรอบ) รอบแรกหลังติดตั้งจะจำสถานะไว้เฉยๆ ไม่ส่งย้อนหลัง"""
    seen = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}
    while True:
        for tf in timeframes:
            try:
                alert = app.analysis(tf)["alert"]
            except Exception as e:
                print(f"[telegram] ตรวจ {tf} ไม่สำเร็จ: {e}", flush=True)
                continue
            if seen.get(tf) != alert["key"]:
                if tf in seen:
                    send_telegram(f"{alert['title']}\n{alert['body']}\n(ผลจากกติกาอัตโนมัติ ไม่ใช่คำแนะนำการลงทุน)")
                    print(f"[telegram] {alert['title']}", flush=True)
                seen[tf] = alert["key"]
                STATE_FILE.parent.mkdir(exist_ok=True)
                STATE_FILE.write_text(json.dumps(seen), encoding="utf-8")
        time.sleep(CACHE_SECONDS)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="เว็บแดชบอร์ดสัญญาณทอง")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--source", choices=["yahoo", "mt5", "csv"], default="yahoo")
    ap.add_argument("--csv")
    ap.add_argument("--symbol")
    ap.add_argument("--equity", type=float, default=BTConfig.initial_equity, help="เงินเริ่มต้นของพอร์ตจำลอง (USD)")
    ap.add_argument("--risk", type=float, default=BTConfig.risk_pct, help="%% ของพอร์ตที่เสี่ยงต่อไม้")
    ap.add_argument("--spread", type=float, default=BTConfig.spread)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--telegram", action="store_true", help="ส่งแจ้งเตือนเข้า Telegram เมื่อเปิด/ปิดรอบ")
    ap.add_argument("--telegram-timeframes", default="H1", help="กรอบเวลาที่จะแจ้ง Telegram เช่น H1,H4")
    a = ap.parse_args()

    app = App(a)
    if a.telegram:
        tfs = [t.strip().upper() for t in a.telegram_timeframes.split(",") if t.strip().upper() in TIMEFRAMES]
        threading.Thread(target=telegram_loop, args=(app, tfs), daemon=True).start()
        print(f"แจ้งเตือน Telegram เปิดอยู่สำหรับ {', '.join(tfs)}")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app))
    print(f"เปิดเว็บที่ http://127.0.0.1:{a.port}  (กด Ctrl+C เพื่อหยุด)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
