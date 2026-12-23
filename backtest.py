"""Backtest กลยุทธ์ใน strategy.py กับราคาย้อนหลัง

ตัวอย่าง:
  python backtest.py                         # H1 จาก Yahoo (ราว 2 ปี)
  python backtest.py --timeframe D1          # รายวัน ย้อนหลังถึงปี 2000
  python backtest.py --sweep                 # ลองพารามิเตอร์หลายชุด ดูว่าผลทนทานแค่ไหน
  python backtest.py --source mt5            # ใช้ราคา XAUUSD จริงจาก MetaTrader 5

สมมติฐานของตัวจำลอง (ตั้งใจให้ออกมาทางแย่กว่าจริงเล็กน้อย):
  - สัญญาณเกิดตอนแท่งปิด เข้าออร์เดอร์ที่ราคาเปิดของแท่งถัดไป (ไม่แอบดูอนาคต)
  - ถ้าแท่งเดียวกันแตะทั้ง SL และ TP ให้ถือว่าโดน SL ก่อน
  - ถ้าราคาเปิดกระโดดข้าม SL ให้ออกที่ราคาเปิด (เสียมากกว่าที่ตั้งไว้)
  - หักค่า spread ทุกไม้ และถือได้ครั้งละ 1 ไม้
"""
from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_prices, save_csv
from strategy import Params, add_indicators, generate_signals, position_size_oz

OUT_DIR = Path(__file__).parent / "output"
DATA_DIR = Path(__file__).parent / "data"


@dataclass
class BTConfig:
    initial_equity: float = 10_000.0   # เงินเริ่มต้น (USD)
    risk_pct: float = 1.0              # ยอมเสียต่อไม้ กี่ % ของพอร์ต
    spread: float = 0.30               # ค่า spread ต่อรอบซื้อขาย (USD ต่อออนซ์) 0.30 = 30 จุด
    commission_per_lot: float = 0.0    # ค่าคอมมิชชันต่อ lot (100 oz) ต่อรอบ
    max_leverage: float = 20.0         # มูลค่าไม้สูงสุด = พอร์ต x ค่านี้
    max_hold_bars: int = 0             # ถือได้สูงสุดกี่แท่ง (0 = ไม่จำกัด)


def run_backtest(df: pd.DataFrame, p: Params, cfg: BTConfig) -> tuple[pd.DataFrame, pd.Series]:
    """คืน (ตารางรายการเทรด, เส้น equity รายแท่งแบบ mark-to-market)"""
    d = add_indicators(df, p)
    sig = generate_signals(d, p).to_numpy()
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy()
    times = d.index
    n = len(d)

    equity = cfg.initial_equity
    curve = np.empty(n)
    pos = None
    trades = []

    for i in range(n):
        # 1) สัญญาณจากแท่งก่อนหน้า -> เข้าที่ราคาเปิดของแท่งนี้
        if pos is None and i > 0 and sig[i - 1] != 0:
            side = int(sig[i - 1])
            stop_dist = p.sl_atr * atr[i - 1]
            size = position_size_oz(equity, cfg.risk_pct, stop_dist, cfg.spread, o[i], cfg.max_leverage)
            if size > 0:
                pos = {"side": side, "entry": o[i], "size": size, "i0": i,
                       "sl": o[i] - side * stop_dist,
                       "tp": o[i] + side * p.tp_atr * atr[i - 1],
                       "risk": (stop_dist + cfg.spread) * size}

        # 2) ดูแลไม้ที่ถืออยู่
        if pos is not None:
            side, sl, tp = pos["side"], pos["sl"], pos["tp"]
            adverse, favorable = (l[i], h[i]) if side == 1 else (h[i], l[i])
            exit_price, reason = None, ""
            if i > pos["i0"] and side * (o[i] - sl) <= 0:
                exit_price, reason = o[i], "stop_gap"
            elif side * (adverse - sl) <= 0:
                exit_price, reason = sl, "stop"
            elif i > pos["i0"] and side * (o[i] - tp) >= 0:
                exit_price, reason = o[i], "target_gap"
            elif side * (favorable - tp) >= 0:
                exit_price, reason = tp, "target"
            elif cfg.max_hold_bars and i - pos["i0"] + 1 >= cfg.max_hold_bars:
                exit_price, reason = c[i], "time"
            elif i == n - 1:
                exit_price, reason = c[i], "end_of_data"

            cost = (cfg.spread + cfg.commission_per_lot / 100) * pos["size"]
            if exit_price is not None:
                pnl = side * (exit_price - pos["entry"]) * pos["size"] - cost
                equity += pnl
                trades.append({
                    "entry_time": times[pos["i0"]], "exit_time": times[i],
                    "side": "BUY" if side == 1 else "SELL",
                    "entry": pos["entry"], "exit": exit_price, "sl": sl, "tp": tp,
                    "size_oz": pos["size"], "lots": pos["size"] / 100,
                    "pnl": pnl, "r_multiple": pnl / pos["risk"], "reason": reason,
                    "bars_held": i - pos["i0"] + 1, "equity_after": equity,
                })
                pos = None
                curve[i] = equity
            else:
                curve[i] = equity + side * (c[i] - pos["entry"]) * pos["size"] - cost
        else:
            curve[i] = equity

    return pd.DataFrame(trades), pd.Series(curve, index=times, name="equity")


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0, "win_rate": np.nan, "profit_factor": np.nan, "net_pnl": 0.0,
                "avg_r": np.nan, "max_losing_streak": 0}
    pnl = trades["pnl"]
    gross_win, gross_loss = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    streak = longest = 0
    for x in pnl:
        streak = streak + 1 if x <= 0 else 0
        longest = max(longest, streak)
    return {"trades": len(trades), "win_rate": (pnl > 0).mean(),
            "profit_factor": gross_win / gross_loss if gross_loss > 0 else np.inf,
            "net_pnl": pnl.sum(), "avg_r": trades["r_multiple"].mean(), "max_losing_streak": longest}


def compute_metrics(trades: pd.DataFrame, equity: pd.Series, df: pd.DataFrame, cfg: BTConfig) -> dict:
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    final = equity.iloc[-1]
    growth = final / cfg.initial_equity
    daily = equity.resample("1D").last().dropna().pct_change().dropna()
    m = trade_stats(trades)
    m.update({
        "start": equity.index[0], "end": equity.index[-1], "years": years,
        "final_equity": final, "total_return": growth - 1,
        "cagr": growth ** (1 / years) - 1 if growth > 0 else -1.0,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
        "sharpe": daily.mean() / daily.std() * np.sqrt(252) if len(daily) > 2 and daily.std() > 0 else np.nan,
        "buy_hold_return": df["close"].iloc[-1] / df["close"].iloc[0] - 1,
        "exposure": trades["bars_held"].sum() / len(equity) if not trades.empty else 0.0,
    })
    return m


def print_report(m: dict, trades: pd.DataFrame, p: Params, cfg: BTConfig, label: str) -> None:
    pct = lambda x: "-" if pd.isna(x) else f"{x * 100:,.2f}%"
    num = lambda x: "-" if pd.isna(x) else f"{x:,.2f}"
    print(f"\n=== ผล backtest: {label} ===")
    print(f"ช่วงข้อมูล        : {m['start']:%Y-%m-%d} ถึง {m['end']:%Y-%m-%d} ({m['years']:.1f} ปี)")
    print(f"กลยุทธ์           : EMA {p.ema_fast}/{p.ema_slow}/{p.ema_trend}, RSI{p.rsi_period} ตัด {p.rsi_level:g}, "
          f"SL {p.sl_atr:g}xATR, TP {p.tp_atr:g}xATR{', long only' if p.long_only else ''}")
    print(f"เงินเริ่มต้น       : {cfg.initial_equity:,.0f} USD, เสี่ยง {cfg.risk_pct:g}% ต่อไม้, spread {cfg.spread:g} USD/oz")
    print(f"เงินปลายงวด       : {m['final_equity']:,.2f} USD")
    print(f"ผลตอบแทนรวม      : {pct(m['total_return'])}  (เฉลี่ยต่อปี {pct(m['cagr'])})")
    print(f"ถือทองเฉยๆ ช่วงเดียวกัน: {pct(m['buy_hold_return'])}  (ไม่ใช้ leverage)")
    print(f"Max drawdown      : {pct(m['max_drawdown'])}")
    print(f"Sharpe ratio      : {num(m['sharpe'])}")
    print(f"จำนวนไม้          : {m['trades']}  (อยู่ในตลาด {pct(m['exposure'])} ของเวลา)")
    print(f"Win rate          : {pct(m['win_rate'])}")
    print(f"Profit factor     : {num(m['profit_factor'])}")
    print(f"กำไรเฉลี่ยต่อไม้    : {num(m['avg_r'])} R  (1R = เงินที่ยอมเสียต่อไม้)")
    print(f"แพ้ติดกันมากสุด    : {m['max_losing_streak']} ไม้")

    if len(trades) >= 10:
        # แบ่งช่วงเวลา 70/30 ตามเวลาเข้าไม้ เพื่อดูว่าผลสม่ำเสมอหรือดีแค่ช่วงเดียว
        cut = m["start"] + (m["end"] - m["start"]) * 0.7
        print(f"\nแบ่งช่วงเวลา (ตัดที่ {cut:%Y-%m-%d}):")
        for name, part in (("70% แรก ", trades[trades["entry_time"] < cut]),
                           ("30% หลัง", trades[trades["entry_time"] >= cut])):
            s = trade_stats(part)
            print(f"  {name}: {s['trades']:>4} ไม้, win {pct(s['win_rate'])}, "
                  f"PF {num(s['profit_factor'])}, กำไรสุทธิ {s['net_pnl']:,.0f} USD")
        by_side = trades.groupby("side")["pnl"].agg(["count", "sum"])
        print("แยกฝั่ง: " + ", ".join(f"{k} {int(v['count'])} ไม้ = {v['sum']:,.0f} USD" for k, v in by_side.iterrows()))


def save_chart(equity: pd.Series, df: pd.DataFrame, cfg: BTConfig, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    blue, orange = "#257de0", "#f47230"
    hold = cfg.initial_equity * df["close"] / df["close"].iloc[0]
    dd = (equity / equity.cummax() - 1) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    fig.patch.set_facecolor("white")
    ax1.plot(equity.index, equity.values, color=blue, lw=2, label="Strategy")
    ax1.plot(hold.index, hold.values, color=orange, lw=2, label="Buy & hold gold (no leverage)")
    for series, name in ((equity, "Strategy"), (hold, "Buy & hold")):
        ax1.annotate(f" {name}  ${series.iloc[-1]:,.0f}", (series.index[-1], series.iloc[-1]),
                     color=ink, fontsize=9, va="center")
    ax1.set_title(title, loc="left", color=ink, fontsize=12, fontweight="bold")
    ax1.set_ylabel("Account value (USD)", color=ink2)
    ax1.legend(loc="upper left", frameon=False, labelcolor=ink2)

    ax2.fill_between(dd.index, dd.values, 0, color=blue, alpha=0.25, lw=0)
    ax2.plot(dd.index, dd.values, color=blue, lw=1)
    ax2.set_ylabel("Strategy drawdown (%)", color=ink2)

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.grid(True, axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=ink2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax1.margins(x=0.0)
    span = equity.index[-1] - equity.index[0]
    ax1.set_xlim(equity.index[0], equity.index[-1] + span * 0.17)  # เว้นที่ให้ป้ายปลายเส้น

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def run_sweep(df: pd.DataFrame, base: Params, cfg: BTConfig) -> pd.DataFrame:
    rows = []
    grid = itertools.product([(10, 30), (20, 50), (50, 100)], [1.5, 2.0, 2.5, 3.0], [2.0, 3.0, 4.0])
    for (fast, slow), sl, tp in grid:
        p = replace(base, ema_fast=fast, ema_slow=slow, sl_atr=sl, tp_atr=tp)
        trades, equity = run_backtest(df, p, cfg)
        m = compute_metrics(trades, equity, df, cfg)
        rows.append({"ema": f"{fast}/{slow}", "sl_atr": sl, "tp_atr": tp, "trades": m["trades"],
                     "return_%": m["total_return"] * 100, "max_dd_%": m["max_drawdown"] * 100,
                     "win_%": m["win_rate"] * 100, "pf": m["profit_factor"]})
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Backtest กลยุทธ์ XAUUSD")
    ap.add_argument("--source", choices=["yahoo", "mt5", "csv"], default="yahoo")
    ap.add_argument("--timeframe", choices=["H1", "H4", "D1"], default="H1")
    ap.add_argument("--csv", help="ไฟล์ราคา เมื่อใช้ --source csv")
    ap.add_argument("--symbol", help="เช่น XAUUSD (mt5) หรือ GC=F (yahoo)")
    ap.add_argument("--start", help="เริ่มทดสอบตั้งแต่วันที่ เช่น 2015-01-01")
    ap.add_argument("--equity", type=float, default=BTConfig.initial_equity)
    ap.add_argument("--risk", type=float, default=BTConfig.risk_pct, help="%% ของพอร์ตที่เสี่ยงต่อไม้")
    ap.add_argument("--spread", type=float, default=BTConfig.spread, help="USD ต่อออนซ์ ต่อรอบ")
    ap.add_argument("--ema-fast", type=int, default=Params.ema_fast)
    ap.add_argument("--ema-slow", type=int, default=Params.ema_slow)
    ap.add_argument("--ema-trend", type=int, default=Params.ema_trend)
    ap.add_argument("--rsi-level", type=float, default=Params.rsi_level)
    ap.add_argument("--sl-atr", type=float, default=Params.sl_atr)
    ap.add_argument("--tp-atr", type=float, default=Params.tp_atr)
    ap.add_argument("--long-only", action="store_true", help="เทรดเฉพาะฝั่ง BUY")
    ap.add_argument("--sweep", action="store_true", help="ทดสอบพารามิเตอร์ 36 ชุด")
    a = ap.parse_args()

    p = Params(ema_fast=a.ema_fast, ema_slow=a.ema_slow, ema_trend=a.ema_trend, rsi_level=a.rsi_level,
               sl_atr=a.sl_atr, tp_atr=a.tp_atr, long_only=a.long_only)
    cfg = BTConfig(initial_equity=a.equity, risk_pct=a.risk, spread=a.spread)

    df = load_prices(a.source, a.timeframe, a.csv, a.symbol)
    if a.start:
        df = df[df.index >= pd.Timestamp(a.start, tz="UTC")]
    label = f"{a.symbol or ('XAUUSD' if a.source == 'mt5' else 'GC=F' if a.source == 'yahoo' else Path(a.csv).stem)} {a.timeframe}"
    if a.source != "csv":
        saved = save_csv(df, DATA_DIR / f"{a.source}_{a.timeframe}.csv")
        print(f"บันทึกข้อมูลราคา {len(df):,} แท่งไว้ที่ {saved}")

    if a.sweep:
        res = run_sweep(df, p, cfg)
        print(f"\n=== ทดสอบพารามิเตอร์ {len(res)} ชุด: {label} ===")
        print(res.sort_values("return_%", ascending=False).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        win = (res["return_%"] > 0).sum()
        print(f"\nได้กำไร {win} จาก {len(res)} ชุด | ผลตอบแทนกลาง (median) {res['return_%'].median():.2f}% "
              f"| แย่สุด {res['return_%'].min():.2f}% | ดีสุด {res['return_%'].max():.2f}%")
        print("ข้อควรระวัง: อย่าเลือกชุดที่กำไรสูงสุดไปใช้ทันที ชุดนั้นมักแค่เข้ากับอดีตได้พอดี (overfitting)")
        print("ให้ดูว่าชุดส่วนใหญ่กำไรหรือไม่ ถ้ากำไรแค่ไม่กี่ชุด แปลว่ากลยุทธ์ไม่ทนทาน")
        OUT_DIR.mkdir(exist_ok=True)
        res.to_csv(OUT_DIR / f"sweep_{a.timeframe}.csv", index=False)
        return

    trades, equity = run_backtest(df, p, cfg)
    m = compute_metrics(trades, equity, df, cfg)
    print_report(m, trades, p, cfg, label)

    OUT_DIR.mkdir(exist_ok=True)
    trades.to_csv(OUT_DIR / f"trades_{a.timeframe}.csv", index=False)
    chart = OUT_DIR / f"equity_{a.timeframe}.png"
    save_chart(equity, df, cfg, chart, f"{label} backtest: strategy vs buy & hold")
    print(f"\nรายการเทรด: {OUT_DIR / f'trades_{a.timeframe}.csv'}\nกราฟ      : {chart}")


if __name__ == "__main__":
    main()
