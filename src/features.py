"""네 축 지표 만들기.

1. 기본적 분석 (무엇을): 이익수익률, 자산가치, 자기자본이익률, 배당, 이익 증가, 기업 크기
2. 기술적 분석 (언제): 기간별 수익률, 이동평균 이격, 상대강도, 신고가 근접, 변동성, 거래 급증
3. 시장 국면 (어떤 환경에서): 지수 추세, 금리 수준·변화, 장단기 금리차, 신용 위험, 환율
4. 심리 (사람들이 어떻게 반응하는지):
   - 종목: 외국인·기관 순매수, 외국인 지분 변화, 거래대금 쏠림
   - 시장: 상승 종목 비율, 신고가·신저가 비율, 거래 과열, 변동성(공포), 개인 쏠림

결과: 주(週) 단위 표 — 한 줄 = (날짜, 종목), 정답 = 20거래일 뒤 시장 대비 초과수익 여부
"""
import glob
import os

import numpy as np
import pandas as pd

from config import DATA, HORIZON, MIN_VALUE_20D, MIN_PRICE, MIN_MCAP

FUND = ["f_ey", "f_by", "f_roe", "f_div", "f_eps_g", "f_size"]
TECH = ["t_r1w", "t_r1m", "t_r3m", "t_r6m", "t_r12_1", "t_ma20", "t_ma60", "t_ma120",
        "t_rsi", "t_hi52", "t_vol20", "t_dd3m", "t_valratio"]
FLOW = ["p_frgn1w", "p_inst1w", "p_frgn4w", "p_inst4w", "p_frgn_pct_chg", "p_value_share"]
REGIME = ["r_kospi_ma200", "r_kospi_3m", "r_kosdaq_3m", "r_y3", "r_y3_chg", "r_term", "r_credit",
          "r_credit_chg", "r_fx_chg"]
MOOD = ["m_breadth", "m_hilo", "m_turnover", "m_vol", "m_ind_buy", "m_frgn_buy", "m_up_ratio"]
AXES = {"기본": FUND, "기술": TECH, "수급심리": FLOW}
MARKET_COLS = REGIME + MOOD


def read_folder(name):
    files = sorted(glob.glob(os.path.join(DATA, name, "*.parquet")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def rsi(adj, n=14):
    d = adj.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build():
    daily = read_folder("daily")
    weekly = read_folder("weekly")
    market = pd.read_parquet(os.path.join(DATA, "market.parquet")).set_index("date").sort_index()
    if daily.empty or weekly.empty:
        raise RuntimeError("자료가 아직 없습니다")

    # ---------- 일별 넓은 표 (행=날짜, 열=종목) ----------
    daily = daily.drop_duplicates(["date", "ticker"], keep="last")
    close = daily.pivot(index="date", columns="ticker", values="close").sort_index()
    chg = daily.pivot(index="date", columns="ticker", values="chg").reindex(close.index)
    value = daily.pivot(index="date", columns="ticker", values="value").reindex(close.index)
    volume = daily.pivot(index="date", columns="ticker", values="volume").reindex(close.index)
    del daily

    # 등락률을 이어 붙여 액면분할·증자 영향을 없앤 '수정주가'를 만든다
    listed = close.notna()
    adj = (1 + chg.fillna(0) / 100).cumprod().where(listed)
    trading = (volume > 0) & listed

    ma = {n: adj.rolling(n, min_periods=int(n * .8)).mean() for n in (20, 60, 120)}
    ret = lambda n: adj / adj.shift(n) - 1  # noqa: E731
    dret = adj.pct_change(fill_method=None)
    hi250 = adj.rolling(250, min_periods=200).max()
    lo250 = adj.rolling(250, min_periods=200).min()
    val20 = value.rolling(20, min_periods=15).mean()
    val60 = value.rolling(60, min_periods=40).mean()
    val5 = value.rolling(5, min_periods=4).mean()

    tech = {
        "t_r1w": ret(5), "t_r1m": ret(20), "t_r3m": ret(60), "t_r6m": ret(120),
        "t_r12_1": adj.shift(20) / adj.shift(250) - 1,
        "t_ma20": adj / ma[20] - 1, "t_ma60": adj / ma[60] - 1, "t_ma120": adj / ma[120] - 1,
        "t_rsi": rsi(adj), "t_hi52": adj / hi250 - 1,
        "t_vol20": dret.rolling(20, min_periods=15).std() * np.sqrt(250),
        "t_dd3m": adj / adj.rolling(60, min_periods=40).max() - 1,
        "t_valratio": val5 / val60,
    }

    # 정답: 20거래일 뒤 수익률 (상장폐지 등으로 자료가 끊기면 마지막 가격 사용)
    fwd = adj.ffill(limit=HORIZON).shift(-HORIZON) / adj - 1
    fwd_w = adj.ffill(limit=5).shift(-5) / adj - 1   # 1주(5거래일) 뒤

    # ---------- 시장 심리 (일별) ----------
    elig_d = trading & (val20 >= MIN_VALUE_20D) & (close >= MIN_PRICE)
    breadth = (adj > ma[60]).astype(float).where(elig_d).mean(axis=1)
    highs = ((adj >= hi250) & elig_d).sum(axis=1)
    lows = ((adj <= lo250) & elig_d).sum(axis=1)
    hilo = ((highs - lows) / (highs + lows).replace(0, np.nan)).rolling(10, min_periods=5).mean()
    up_ratio = (dret > 0).astype(float).where(elig_d).mean(axis=1).rolling(20, min_periods=10).mean()
    tot_val = value.sum(axis=1)
    turnover = tot_val.rolling(20, min_periods=15).mean() / tot_val.rolling(250, min_periods=150).mean()

    m = market.reindex(close.index).ffill()
    k = m["kospi"]
    kret = k.pct_change(fill_method=None)
    mood = pd.DataFrame({
        "m_breadth": breadth, "m_hilo": hilo, "m_turnover": turnover,
        "m_vol": kret.rolling(20, min_periods=15).std() * np.sqrt(250),
        "m_up_ratio": up_ratio,
    })
    tv20 = tot_val.rolling(20, min_periods=15).sum()
    for col, name in [("m_ind", "m_ind_buy"), ("m_frgn", "m_frgn_buy")]:
        mood[name] = m[col].rolling(20, min_periods=15).sum() / tv20 if col in m else np.nan

    regime = pd.DataFrame(index=close.index)
    regime["r_kospi_ma200"] = k / k.rolling(200, min_periods=150).mean() - 1
    regime["r_kospi_3m"] = k / k.shift(60) - 1
    regime["r_kosdaq_3m"] = m["kosdaq"] / m["kosdaq"].shift(60) - 1 if "kosdaq" in m else np.nan
    regime["r_y3"] = m.get("y3", np.nan)
    regime["r_y3_chg"] = m["y3"] - m["y3"].shift(60) if "y3" in m else np.nan
    regime["r_term"] = m["y10"] - m["y3"] if {"y10", "y3"} <= set(m) else np.nan
    regime["r_credit"] = m["aa"] - m["y3"] if {"aa", "y3"} <= set(m) else np.nan
    regime["r_credit_chg"] = regime["r_credit"] - regime["r_credit"].shift(60)
    regime["r_fx_chg"] = m["usdkrw"] / m["usdkrw"].shift(60) - 1 if "usdkrw" in m else np.nan
    mkt = pd.concat([regime, mood], axis=1)
    mkt["kospi"] = k
    mkt["kospi_fwd"] = k.shift(-HORIZON) / k - 1

    # ---------- 주 단위로 잘라 긴 표로 ----------
    wdates = sorted(set(weekly["date"]) & set(close.index))
    stack = lambda df, name: df.loc[wdates].stack(future_stack=True).rename(name)  # noqa: E731
    parts = [stack(v, n) for n, v in tech.items()]
    parts += [stack(close, "close"), stack(val20, "val20"), stack(fwd, "fwd"), stack(fwd_w, "fwd_w"),
              stack(trading, "trading"), stack(value.rolling(5, min_periods=4).sum(), "val5sum")]
    panel = pd.concat(parts, axis=1)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()
    del tech, parts

    w = weekly.drop_duplicates(["date", "ticker"], keep="last").sort_values(["ticker", "date"])
    g = w.groupby("ticker")
    w["eps_52w"] = g["EPS"].shift(52)
    w["frgn_pct_12w"] = g["frgn_pct"].shift(12) if "frgn_pct" in w else np.nan
    for c in ("frgn_net", "inst_net"):
        if c not in w:
            w[c] = np.nan
        w[c + "4"] = g[c].transform(lambda s: s.rolling(4, min_periods=2).sum())
    panel = panel.merge(w, on=["date", "ticker"], how="inner")

    p = panel
    price = p["close"].replace(0, np.nan)
    mcap = p["mcap"].replace(0, np.nan)
    p["f_ey"] = p["EPS"] / price
    p["f_by"] = p["BPS"] / price
    p["f_roe"] = np.where(p["BPS"] > 0, p["EPS"] / p["BPS"], np.nan)
    p["f_div"] = p["DIV"]
    p["f_eps_g"] = (p["EPS"] - p["eps_52w"]) / p["eps_52w"].abs().replace(0, np.nan)
    p["f_size"] = np.log(mcap)
    p["p_frgn1w"] = p["frgn_net"] / mcap
    p["p_inst1w"] = p["inst_net"] / mcap
    p["p_frgn4w"] = p["frgn_net4"] / mcap
    p["p_inst4w"] = p["inst_net4"] / mcap
    p["p_frgn_pct_chg"] = p["frgn_pct"] - p["frgn_pct_12w"] if "frgn_pct" in p else np.nan
    p["p_value_share"] = p["val5sum"] / p.groupby("date")["val5sum"].transform("sum")

    # 분석 대상: 거래 중, 유동성·주가·규모 기준 통과, 보통주만
    p["eligible"] = (p["trading"].astype(bool) & (p["val20"] >= MIN_VALUE_20D)
                     & (p["close"] >= MIN_PRICE) & (p["mcap"] >= MIN_MCAP)
                     & p["ticker"].str.endswith("0"))
    p = p[p["eligible"]].copy()

    # 날짜마다 순위(0~1)로 바꿔 시기별 수준 차이를 없앤다 → 국면 영향은 시장 지표가 따로 담당
    for c in FUND + TECH + FLOW:
        p[c] = p.groupby("date")[c].rank(pct=True)

    p["excess"] = p["fwd"] - p.groupby("date")["fwd"].transform("median")
    p["label"] = (p["excess"] > 0).astype(float).where(p["fwd"].notna())
    p["excess_w"] = p["fwd_w"] - p.groupby("date")["fwd_w"].transform("median")
    p["label_w"] = (p["excess_w"] > 0).astype(float).where(p["fwd_w"].notna())

    mk = mkt.loc[wdates]
    p = p.merge(mk[MARKET_COLS], left_on="date", right_index=True, how="left")
    for c in MARKET_COLS:
        p[c] = pd.to_numeric(p[c], errors="coerce").astype(float)
    keep = ["date", "ticker", "close", "mcap", "fwd", "excess", "label", "fwd_w", "excess_w", "label_w"] + FUND + TECH + FLOW + MARKET_COLS
    return p[keep].reset_index(drop=True), mkt, adj


if __name__ == "__main__":
    panel, mkt, adj = build()
    print(panel.shape, panel["date"].nunique())
