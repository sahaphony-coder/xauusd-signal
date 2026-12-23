"""โหลดราคาทองเป็น DataFrame มาตรฐาน: index = เวลา UTC, คอลัมน์ open/high/low/close/volume

แหล่งข้อมูล:
  yahoo : Gold Futures (GC=F) จาก Yahoo Finance ใช้แทน XAUUSD spot ได้ใกล้เคียง
          (H1 ย้อนหลังได้ราว 730 วัน, D1 ย้อนหลังได้ถึงปี 2000)
  mt5   : ราคา XAUUSD จริงจากโบรกเกอร์ ต้องเปิดโปรแกรม MetaTrader 5 ไว้
  csv   : ไฟล์ CSV ของคุณเอง (รวมถึงไฟล์ที่ export จาก MT5)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TIMEFRAMES = {"H1": "1h", "H4": "4h", "D1": "1D"}
COLUMNS = ["open", "high", "low", "close", "volume"]


def load_prices(source: str = "yahoo", timeframe: str = "H1", csv_path: str | None = None,
                symbol: str | None = None, bars: int = 20000) -> pd.DataFrame:
    timeframe = timeframe.upper()
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"timeframe ต้องเป็นหนึ่งใน {list(TIMEFRAMES)}")
    if source == "yahoo":
        df = _from_yahoo(symbol or "GC=F", timeframe)
    elif source == "mt5":
        df = _from_mt5(symbol or "XAUUSD", timeframe, bars)
    elif source == "csv":
        if not csv_path:
            raise ValueError("source=csv ต้องระบุ --csv <ไฟล์>")
        df = _from_csv(csv_path)
    else:
        raise ValueError(f"ไม่รู้จัก source: {source}")

    df = df[COLUMNS].astype(float).dropna(subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 300:
        raise RuntimeError(f"ได้ข้อมูลมาแค่ {len(df)} แท่ง น้อยเกินไปสำหรับ EMA200")
    return df


def merge_history(history: pd.DataFrame, fresh: pd.DataFrame, refresh: str = "2D") -> pd.DataFrame:
    """ต่อราคาที่ดึงใหม่เข้ากับประวัติที่เก็บไว้ โดยไม่แก้แท่งเก่า

    Yahoo ส่งราคารายชั่วโมงย้อนหลังไม่เหมือนกันทุกครั้ง (แท่งหายบ้าง ค่าต่างบ้าง) ถ้าใช้ข้อมูลที่ดึงใหม่ทั้งชุด
    รอบเทรดย้อนหลังจะเปลี่ยนไปมา จึงยึดแท่งในประวัติไว้ตามเดิม และรับจากข้อมูลใหม่เฉพาะช่วง `refresh`
    สุดท้ายของประวัติเป็นต้นไป (แท่งที่ตอนเก็บยังไม่ปิด และแท่งที่เกิดขึ้นใหม่)"""
    cutoff = history.index.max() - pd.Timedelta(refresh)
    merged = pd.concat([history[COLUMNS], fresh.loc[fresh.index >= cutoff, COLUMNS]])
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    return _resample(df[COLUMNS], rule)


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df.resample(rule).agg(agg).dropna(subset=["close"])


def _from_yahoo(symbol: str, timeframe: str) -> pd.DataFrame:
    import yfinance as yf

    if timeframe == "D1":
        raw = yf.download(symbol, period="max", interval="1d", progress=False, auto_adjust=False)
    else:  # Yahoo ให้ข้อมูลรายชั่วโมงย้อนหลังได้สูงสุด 730 วัน
        raw = yf.download(symbol, period="730d", interval="1h", progress=False, auto_adjust=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"ดึงข้อมูล {symbol} จาก Yahoo ไม่ได้ (ลองใหม่ภายหลัง หรือใช้ --source csv)")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.rename(columns=str.lower)
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index.name = "time"
    if timeframe == "H4":
        df = _resample(df[COLUMNS], "4h")
    return df


def _from_mt5(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
    try:
        import MetaTrader5 as mt5
    except ImportError as e:
        raise RuntimeError("ยังไม่ได้ติดตั้งแพ็กเกจ MetaTrader5: pip install MetaTrader5") from e

    tf = {"H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1}[timeframe]
    if not mt5.initialize():
        raise RuntimeError(f"เชื่อมต่อ MetaTrader 5 ไม่ได้: {mt5.last_error()} (เปิดโปรแกรม MT5 และล็อกอินก่อน)")
    try:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"ไม่พบสัญลักษณ์ {symbol} (บางโบรกใช้ชื่ออื่น เช่น XAUUSDm, GOLD ให้ระบุด้วย --symbol)")
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
    finally:
        mt5.shutdown()
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"MT5 ไม่ส่งข้อมูล {symbol} กลับมา")
    df = pd.DataFrame(rates)
    df.index = pd.to_datetime(df["time"], unit="s", utc=True)  # เวลาเซิร์ฟเวอร์โบรก ถือเป็น UTC โดยประมาณ
    df.index.name = "time"
    return df.rename(columns={"tick_volume": "volume"})


def _from_csv(path: str) -> pd.DataFrame:
    """รองรับ CSV ที่มีคอลัมน์ time,open,high,low,close[,volume]
    และไฟล์ export จาก MT5 (<DATE> <TIME> <OPEN> ... คั่นด้วย tab)"""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip().strip("<>").lower() for c in df.columns]
    if "date" in df.columns and "time" in df.columns:
        ts = df["date"].astype(str) + " " + df["time"].astype(str)
    else:
        col = next((c for c in ("time", "datetime", "date", "timestamp") if c in df.columns), None)
        if col is None:
            raise ValueError("CSV ต้องมีคอลัมน์เวลา (time / datetime / date)")
        ts = df[col]
    df.index = pd.DatetimeIndex(pd.to_datetime(ts, utc=True), name="time")
    if "volume" not in df.columns:
        df["volume"] = df["tickvol"] if "tickvol" in df.columns else 0.0
    return df


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path
