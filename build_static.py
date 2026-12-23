"""สร้างเว็บนิ่ง (ไฟล์ HTML + JSON) สำหรับวางบน GitHub Pages หรือโฮสต์ไฟล์ทั่วไป

รัน:
  python build_static.py              ได้โฟลเดอร์ site/ ที่เปิดได้ด้วยเว็บเซิร์ฟเวอร์ไฟล์ใดก็ได้
  python -m http.server 8001 --directory site     ลองเปิดดูในเครื่องที่ http://127.0.0.1:8001

หน้าเว็บและตัวเลขเหมือน web.py ทุกอย่าง ต่างกันที่ข้อมูลเป็นภาพ ณ เวลาที่สร้าง
บน GitHub งานใน .github/workflows/pages.yml จะรันไฟล์นี้ซ้ำเป็นรอบแล้วเผยแพร่ให้เอง
ถ้าดึงราคาไม่ได้แม้แต่กรอบเวลาเดียว จะจบด้วยรหัสผิดพลาดและไม่เขียนทับเว็บเดิม

--history-url <ลิงก์ data/H1.json ของเว็บที่เผยแพร่อยู่>
  Yahoo ส่งราคารายชั่วโมงย้อนหลังไม่เหมือนกันทุกครั้ง ตัวเลือกนี้ให้ยึดแท่งที่เว็บเคยแสดงไปแล้วไว้ตามเดิม
  และต่อเฉพาะแท่งใหม่ รอบเทรดย้อนหลังบนเว็บจึงไม่เปลี่ยนไปมาระหว่างรอบอัปเดต
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from backtest import BTConfig
from web import TIMEFRAMES, WEB_DIR, App

REFRESH_MINUTES = 30  # ต้องตรงกับ cron ใน .github/workflows/pages.yml
ATTEMPTS = 3


def fetch_history(url: str) -> pd.DataFrame | None:
    """แท่งรายชั่วโมงที่เว็บเผยแพร่ไว้รอบก่อน คืน None เมื่อยังไม่เคยเผยแพร่ (404)
    ถ้าอ่านไม่ได้ด้วยเหตุอื่นจะหยุดสร้าง เพราะการสร้างต่อโดยไม่มีประวัติจะทำให้รอบเทรดย้อนหลังเปลี่ยน"""
    sep = "&" if "?" in url else "?"
    req = urllib.request.Request(f"{url}{sep}t={int(time.time())}", headers={"Cache-Control": "no-cache"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as res:
                old = json.loads(res.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print("ยังไม่มีเว็บรอบก่อน เริ่มเก็บประวัติจากรอบนี้", flush=True)
                return None
            err = e
        except Exception as e:
            err = e
        print(f"อ่านประวัติจากเว็บเดิมไม่สำเร็จ (ครั้งที่ {attempt}/{ATTEMPTS}): {err}", flush=True)
        if attempt == ATTEMPTS:
            raise SystemExit("สร้างเว็บไม่สำเร็จ: อ่านประวัติราคาจากเว็บเดิมไม่ได้")
        time.sleep(10 * attempt)
    if old.get("timeframe") != "H1" or old.get("source") != "yahoo":
        print("เว็บเดิมไม่ใช่ข้อมูลรายชั่วโมงจาก Yahoo ไม่ใช้เป็นประวัติ", flush=True)
        return None
    b = old["bars"]
    df = pd.DataFrame({"open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"], "volume": 0.0},
                      index=pd.DatetimeIndex(pd.to_datetime(b["t"], unit="s", utc=True), name="time"), dtype=float)
    print(f"ประวัติจากเว็บเดิม: {len(df):,} แท่ง ถึง {df.index.max():%Y-%m-%d %H:%M} UTC", flush=True)
    return df


def build(app: App, out: Path) -> None:
    pages = {}
    for tf in TIMEFRAMES:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                app.analysis(tf)
                break
            except Exception as e:
                print(f"ดึงข้อมูล {tf} ไม่สำเร็จ (ครั้งที่ {attempt}/{ATTEMPTS}): {e}", flush=True)
                if attempt == ATTEMPTS:
                    raise SystemExit(f"สร้างเว็บไม่สำเร็จ: ไม่มีข้อมูล {tf}")
                time.sleep(20 * attempt)
    for tf in TIMEFRAMES:
        data = app.full(tf)
        data["static"] = True
        data["refresh_minutes"] = REFRESH_MINUTES
        pages[tf] = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    # เขียนลงโฟลเดอร์ชั่วคราวให้ครบก่อน แล้วค่อยย้ายเข้าที่ เว็บเดิมจึงไม่ค้างครึ่งๆ กลางๆ ถ้าล้มระหว่างทาง
    tmp = Path(tempfile.mkdtemp(prefix="site-", dir=out.parent))
    try:
        (tmp / "data").mkdir()
        shutil.copyfile(WEB_DIR / "index.html", tmp / "index.html")
        (tmp / ".nojekyll").write_text("", encoding="utf-8")
        for tf, text in pages.items():
            (tmp / "data" / f"{tf}.json").write_text(text, encoding="utf-8", newline="\n")
        if out.exists():
            shutil.rmtree(out)
        tmp.replace(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    for tf, text in pages.items():
        d = json.loads(text)
        print(f"{tf}: {len(d['bars']['t']):,} แท่ง, {len(d['trades'])} รอบ, สถานะ {d['state']['kind']}, "
              f"{len(text.encode('utf-8')) / 1024:,.0f} KB")
    print(f"เว็บนิ่งอยู่ที่ {out}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="สร้างเว็บนิ่งของแดชบอร์ดสัญญาณทอง")
    ap.add_argument("--out", default=str(Path(__file__).parent / "site"), help="โฟลเดอร์ปลายทาง (จะถูกแทนที่ทั้งโฟลเดอร์)")
    ap.add_argument("--source", choices=["yahoo", "mt5", "csv"], default="yahoo")
    ap.add_argument("--csv")
    ap.add_argument("--symbol")
    ap.add_argument("--equity", type=float, default=BTConfig.initial_equity)
    ap.add_argument("--risk", type=float, default=BTConfig.risk_pct)
    ap.add_argument("--spread", type=float, default=BTConfig.spread)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--history-url", help="ลิงก์ data/H1.json ของเว็บที่เผยแพร่อยู่ ใช้ยึดแท่งรายชั่วโมงเก่าไว้ตามเดิม")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    app = App(a)
    if a.history_url and a.source == "yahoo":
        app.history = fetch_history(a.history_url)
    build(app, out)


if __name__ == "__main__":
    main()
