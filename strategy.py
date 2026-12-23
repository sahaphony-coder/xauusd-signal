"""กลยุทธ์: เทรดตามเทรนด์ เข้าตอนย่อ (trend-following pullback)

กติกา (คำนวณจากแท่งที่ปิดแล้วเท่านั้น):
  BUY  : EMA เร็ว > EMA ช้า, ราคาปิด > EMA เทรนด์ และ RSI ตัดขึ้นผ่านระดับ rsi_level
  SELL : กลับด้านกัน (RSI ตัดลงผ่าน 100 - rsi_level)
  Stop loss  = sl_atr x ATR จากราคาเข้า
  Take profit = tp_atr x ATR จากราคาเข้า

ทั้ง backtest.py และ live_signal.py ใช้ฟังก์ชันชุดเดียวกันนี้ ผลทดสอบกับสัญญาณจริงจึงมาจากกติกาเดียวกัน
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Params:
    ema_fast: int = 20
    ema_slow: int = 50
    ema_trend: int = 200
    rsi_period: int = 14
    rsi_level: float = 50.0
    atr_period: int = 14
    sl_atr: float = 2.0
    tp_atr: float = 3.0
    long_only: bool = False


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_indicators(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    d = df.copy()
    d["ema_fast"] = ema(d["close"], p.ema_fast)
    d["ema_slow"] = ema(d["close"], p.ema_slow)
    d["ema_trend"] = ema(d["close"], p.ema_trend)
    d["rsi"] = rsi(d["close"], p.rsi_period)
    d["atr"] = atr(d, p.atr_period)
    d["trend"] = 0
    d.loc[(d["ema_fast"] > d["ema_slow"]) & (d["close"] > d["ema_trend"]), "trend"] = 1
    d.loc[(d["ema_fast"] < d["ema_slow"]) & (d["close"] < d["ema_trend"]), "trend"] = -1
    return d


def generate_signals(d: pd.DataFrame, p: Params) -> pd.Series:
    """คืน Series: +1 = BUY, -1 = SELL, 0 = ไม่มีสัญญาณ (ค่าที่แท่ง t ใช้ข้อมูลถึงราคาปิดของแท่ง t เท่านั้น)"""
    rsi_prev = d["rsi"].shift(1)
    long = (d["trend"] == 1) & (rsi_prev < p.rsi_level) & (d["rsi"] >= p.rsi_level)
    short_level = 100 - p.rsi_level
    short = (d["trend"] == -1) & (rsi_prev > short_level) & (d["rsi"] <= short_level)
    sig = pd.Series(0, index=d.index, dtype=int)
    sig[long] = 1
    if not p.long_only:
        sig[short] = -1
    sig[d["atr"].isna() | d["ema_trend"].isna()] = 0
    return sig


def position_size_oz(equity: float, risk_pct: float, stop_dist: float, spread: float,
                     price: float, max_leverage: float, step_oz: float = 1.0) -> float:
    """ขนาดไม้ (ออนซ์) ที่ทำให้ถ้าโดน stop จะเสียประมาณ risk_pct% ของพอร์ต
    1 lot มาตรฐาน = 100 oz ดังนั้น step 1 oz = 0.01 lot"""
    if stop_dist <= 0 or price <= 0:
        return 0.0
    by_risk = equity * risk_pct / 100 / (stop_dist + spread)
    by_leverage = equity * max_leverage / price
    return float(np.floor(min(by_risk, by_leverage) / step_oz) * step_oz)
