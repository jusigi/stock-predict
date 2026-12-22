"""프로그램 점검용 가짜 자료 (실제 자료와 같은 모양). 숫자 자체는 의미 없음."""
import json
import os

import numpy as np
import pandas as pd


def make(folder, n_tickers=300, years=6, seed=1):
    if os.path.exists(os.path.join(folder, "state.json")):
        return
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=250 * years)
    D = len(days)
    ds = [d.strftime("%Y%m%d") for d in days]
    tick = [f"{i:05d}0" for i in range(1, n_tickers + 1)] + ["123455"]  # 마지막은 우선주
    T = len(tick)

    mret = rng.normal(0.0003, 0.011, D)
    quality = rng.normal(0, 1, T)
    beta = rng.uniform(0.6, 1.5, T)
    rets = np.zeros((D, T))
    mom = np.zeros(T)
    for t in range(D):
        r = beta * mret[t] + 0.00015 * quality + 0.0004 * np.tanh(mom) + rng.normal(0, 0.022, T)
        rets[t] = np.clip(r, -0.29, 0.29)
        mom = 0.97 * mom + 20 * r
    price = 10000 * np.cumprod(1 + rets, axis=0)
    vol = rng.integers(50_000, 3_000_000, (D, T))
    # 몇 종목은 중간에 상장, 몇 종목은 상장폐지
    alive = np.ones((D, T), bool)
    alive[:300, :10] = False
    alive[-200:, 10:15] = False

    rows = []
    for t in range(D):
        a = alive[t]
        rows.append(pd.DataFrame({"date": ds[t], "ticker": np.array(tick)[a], "close": price[t, a].round(),
                                  "volume": vol[t, a], "value": (price[t, a] * vol[t, a]).round(),
                                  "chg": (rets[t, a] * 100).round(2)}))
    daily = pd.concat(rows)
    os.makedirs(os.path.join(folder, "daily"), exist_ok=True)
    daily["y"] = daily["date"].str[:4]
    for y, g in daily.groupby("y"):
        g.drop(columns="y").to_parquet(os.path.join(folder, "daily", f"{y}.parquet"), index=False)

    s = pd.Series(days)
    wk = s.dt.isocalendar()
    wlast = s.groupby((wk["year"].astype(str) + wk["week"].astype(str)).values).max().sort_values()
    wds = [d.strftime("%Y%m%d") for d in wlast]
    shares = rng.integers(5_000_000, 200_000_000, T)
    eps0 = 500 + 400 * quality
    rows = []
    for d in wds:
        t = ds.index(d)
        a = alive[t]
        eps = eps0 * (1 + 0.1 * np.sin(t / 200 + quality))
        bps = np.abs(eps) * 8 + 3000
        p = price[t]
        rows.append(pd.DataFrame({
            "date": d, "ticker": np.array(tick)[a], "BPS": bps[a].round(), "EPS": eps[a].round(),
            "PER": (p / eps)[a], "PBR": (p / bps)[a], "DIV": rng.uniform(0, 4, a.sum()), "DPS": 100,
            "mcap": (p * shares)[a], "shares": shares[a], "frgn_pct": (20 + 5 * quality + rng.normal(0, .3, T))[a],
            "frgn_net": rng.normal(0, 1e9, a.sum()), "inst_net": rng.normal(0, 1e9, a.sum())}))
    weekly = pd.concat(rows)
    os.makedirs(os.path.join(folder, "weekly"), exist_ok=True)
    weekly["y"] = weekly["date"].str[:4]
    for y, g in weekly.groupby("y"):
        g.drop(columns="y").to_parquet(os.path.join(folder, "weekly", f"{y}.parquet"), index=False)

    k = 2000 * np.cumprod(1 + mret)
    y3 = 2 + np.cumsum(rng.normal(0, 0.02, D))
    m = pd.DataFrame({"date": ds, "kospi": k, "kospi_value": 1e13, "kosdaq": k / 3,
                      "m_ind": rng.normal(0, 3e11, D), "m_frgn": rng.normal(0, 3e11, D), "m_inst": rng.normal(0, 2e11, D),
                      "y3": y3, "y10": y3 + 0.4 + np.cumsum(rng.normal(0, 0.01, D)), "cd": y3 - 0.3,
                      "aa": y3 + 0.7 + np.cumsum(rng.normal(0, 0.005, D)), "bbb": y3 + 6,
                      "usdkrw": 1200 * np.cumprod(1 + rng.normal(0, 0.004, D))})
    m.to_parquet(os.path.join(folder, "market.parquet"), index=False)
    names = {t: f"가상종목{i + 1}" for i, t in enumerate(tick)}
    json.dump({"daily_done": ds, "weekly_done": wds, "names": names, "progress": 100.0},
              open(os.path.join(folder, "state.json"), "w", encoding="utf-8"), ensure_ascii=False)
