"""지난 예측 확인: 예측했던 날의 상위 30종목과 종목별 예측이 실제로 어떻게 됐는지.

예측 기록은 두 곳에서 가져온다.
- 매일 실행 때 남긴 예측 (data/predictions/날짜.csv)
- 아직 기록이 없는 과거 주는 10년 검증 때의 예측 (그 해 이전 자료로만 학습한, 미래를 모르는 예측)
"""
import glob
import os

import numpy as np
import pandas as pd

from config import DATA, TOP_N

H = {"w": 5, "m": 20}          # 1주 = 5거래일, 1개월 = 20거래일
COL = {"w": "prob_w", "m": "prob"}
ORD = {"w": "ord_w", "m": "ord_m"}   # 30종목 안 순서 점수
KEEP_WEEKS = 26                # 화면에 남길 기간(주)


def save_oos(preds_m, preds_w):
    """검증 때의 예측 중 최근 1년만 저장 (지난 예측 확인을 처음부터 채우는 용도)."""
    for k, p in (("m", preds_m), ("w", preds_w)):
        if p is None or not len(p):
            continue
        last = sorted(p["date"].unique())[-52:]
        cols = ["date", "ticker", "prob"] + (["ord"] if "ord" in p else [])
        p[p["date"].isin(last)][cols].to_parquet(
            os.path.join(DATA, f"oos_{k}.parquet"), index=False)


def load_preds(k):
    """날짜별 예측 표 (date, ticker, prob). 매일 기록이 있으면 그것을 우선한다."""
    parts = []
    f = os.path.join(DATA, f"oos_{k}.parquet")
    if os.path.exists(f):
        parts.append(pd.read_parquet(f))
    live = []
    for path in sorted(glob.glob(os.path.join(DATA, "predictions", "*.csv"))):
        d = os.path.basename(path)[:8]
        x = pd.read_csv(path, dtype={"ticker": str})
        if COL[k] not in x:
            continue
        live.append(pd.DataFrame({"date": d, "ticker": x["ticker"], "prob": x[COL[k]],
                                  "ord": x[ORD[k]] if ORD[k] in x else np.nan}))
    if live:
        lv = pd.concat(live)
        parts = [q[~q["date"].isin(lv["date"].unique())] for q in parts] + [lv]
    if not parts:
        return pd.DataFrame(columns=["date", "ticker", "prob"])
    return pd.concat(parts, ignore_index=True)


def build(adj, kospi, names, universe=None):
    days = list(adj.index)
    pos = {d: i for i, d in enumerate(days)}
    out = {"w": [], "m": [], "stock": {}}
    per_stock = {}
    for k, h in H.items():
        p = load_preds(k)
        p = p[p["date"].isin(pos)]
        dates = sorted(p["date"].unique())[-KEEP_WEEKS:]
        for d in dates:
            g = p[p["date"] == d].copy()
            g["rank"] = g["prob"].rank(ascending=False, method="first").astype(int)
            i = pos[d]
            matured = i + h < len(days)
            if matured:
                d2 = days[i + h]
                seg = adj.iloc[i:i + h + 1].ffill()
                r = (seg.iloc[-1] / seg.iloc[0] - 1).reindex(g["ticker"]).values
                g["ret"] = r
                avg = float(np.nanmean(r))
                top = g.nsmallest(TOP_N, "rank").copy()
                # 화면에 보여 준 30종목 안 순서 (순서 점수가 있으면 그것으로)
                if "ord" in top and top["ord"].notna().all():
                    top = top.sort_values("ord", ascending=False)
                top["pos"] = range(1, len(top) + 1)
                out[k].append({
                    "d": d, "d2": d2,
                    "top": round(float(top["ret"].mean()) * 100, 2),
                    "avg": round(avg * 100, 2),
                    "kospi": round(float(kospi[d2] / kospi[d] - 1) * 100, 2),
                    "hit": int((top["ret"] > avg).sum()),
                    # 이긴 종목 수만큼의 상위 순위(1~N위) 안에서 이긴 종목 수
                    "hit_top": int((top.head(int((top["ret"] > avg).sum()))["ret"] > avg).sum()),
                    "list": [[t, names.get(t, t), round(float(pp) * 100, 1),
                              None if pd.isna(rr) else round(float(rr) * 100, 2)]
                             for t, pp, rr in zip(top["ticker"], top["prob"], top["ret"])],
                })
            else:
                g["ret"] = np.nan
                avg = np.nan
            for t, pp, rk, rr in zip(g["ticker"], g["prob"], g["rank"], g["ret"]):
                e = per_stock.setdefault(t, {}).setdefault(d, {})
                e[k] = [round(float(pp) * 100, 1), int(rk),
                        None if pd.isna(rr) else round(float(rr) * 100, 2),
                        None if pd.isna(rr) or pd.isna(avg) else round(float(rr - avg) * 100, 2)]
    # 종목별: 최근 12주만, 최신이 위로
    for t, byd in per_stock.items():
        if universe is not None and t not in universe:
            continue
        ds = sorted(byd)[-12:][::-1]
        out["stock"][t] = [[d, byd[d].get("w"), byd[d].get("m")] for d in ds]
    out["w"] = out["w"][::-1]
    out["m"] = out["m"][::-1]
    return out
