"""예측 모델과 역추적 검증.

- 모델: 네 축 지표를 모두 넣은 의사결정나무 묶음(LightGBM). 시장 국면·심리 지표가 함께 들어가므로
  "이런 국면·이런 심리일 때는 어떤 종목 조건이 통했는가"를 스스로 학습한다.
- 검증: 해마다 '그 해 이전 자료로만' 학습하고 그 해를 맞혀 본다(전진 검증). 미래 정보를 쓰지 않는다.
- 닮은 과거: 지금의 국면·심리와 가장 비슷했던 과거 주들을 찾아, 그때 시장이 어떻게 움직였고
  어떤 축이 잘 통했는지 보여 준다.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from config import HORIZON, COST, SIMILAR_K
from features import FUND, TECH, FLOW, MARKET_COLS, REGIME, MOOD, AXES

FEATS = FUND + TECH + FLOW + MARKET_COLS
GAP_WEEKS = 5  # 학습 자료와 시험 자료 사이 간격 (정답 기간 20거래일이 겹치지 않게)

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=400,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
              verbose=-1, num_threads=0, seed=7)
ROUNDS = 400


def fit(train):
    d = lgb.Dataset(train[FEATS], label=train["label"])
    return lgb.train(PARAMS, d, num_boost_round=ROUNDS)


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().values
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def week_view(panel):
    """1주 예측용: 정답 열을 1주짜리로 바꿔 끼운 표."""
    v = panel.drop(columns=["fwd", "excess", "label"]).rename(
        columns={"fwd_w": "fwd", "excess_w": "excess", "label_w": "label"})
    return v


# ---------- 30종목 안 순서 ----------
RR_FEATS = FUND + TECH + FLOW + ["prob", "oth"]
RR_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=100,
                 feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=20.0,
                 verbose=-1, num_threads=0, seed=7)


def pool_frame(preds_m, preds_w, panel, n=30):
    """검증 때의 1개월 예측에서 날짜마다 상위 30종목 묶음을 꺼내고, 그 안에서 이겼는지(전체 평균보다 더 올랐는지) 붙인다."""
    from features import FUND as F_, TECH as T_, FLOW as L_
    d = preds_m[preds_m["label"].notna()].copy()
    d["avg"] = d.groupby("date")["fwd"].transform("mean")
    d["win"] = (d["fwd"] > d["avg"]).astype(int)
    d["rk"] = d.groupby("date")["prob"].rank(ascending=False, method="first")
    d = d[d["rk"] <= n]
    d = d.merge(panel[["date", "ticker"] + F_ + T_ + L_], on=["date", "ticker"], how="left")
    w = preds_w[["date", "ticker", "prob"]].rename(columns={"prob": "oth"})
    return d.merge(w, on=["date", "ticker"], how="left")


def fit_rerank(pool):
    """30종목 묶음 안에서 '이길 종목'을 위로 올리도록 학습한 순서 전용 모델."""
    return lgb.train(RR_PARAMS, lgb.Dataset(pool[RR_FEATS], label=pool["win"]), 200)


def rerank_oos(pool):
    """검증용: 해마다 그 이전 묶음으로만 학습한 순서 점수 (미래 정보 없음)."""
    pool = pool.copy()
    pool["y"] = pool["date"].str[:4]
    pool["ord"] = np.nan
    for y in sorted(pool["y"].unique()):
        trn = pool[pool["y"] < y]
        if trn["date"].nunique() < 80:
            continue
        idx = pool["y"] == y
        pool.loc[idx, "ord"] = fit_rerank(trn).predict(pool.loc[idx, RR_FEATS])
    return pool


def week_order(df):
    """1주 30종목 안 순서 규칙: 자산 대비 주가가 높은 종목부터 (자산 대비 싼 주가 지표가 낮은 순)."""
    return 1 - df["f_by"].fillna(0.5)


def walk_forward(panel, adj=None, kospi=None, min_train_years=3, step=4, horizon=HORIZON, gap=GAP_WEEKS):
    """연도별 전진 검증. 결과: 연도별 성적표와 모든 예측값.
    step: 몇 주마다 갈아타는지(1개월=4, 1주=1), gap: 학습·시험 사이 간격(주)."""
    lab = panel[panel["label"].notna()].copy()
    lab["year"] = lab["date"].str[:4]
    years = sorted(lab["year"].unique())
    dates = sorted(lab["date"].unique())
    rows, preds = [], []
    for y in years[min_train_years:]:
        test = lab[lab["year"] == y]
        first = test["date"].min()
        cut = dates[max(0, dates.index(first) - gap)]
        train = lab[lab["date"] < cut]
        if train["date"].nunique() < 100:
            continue
        mdl = fit(train)
        t = test.copy()
        t["prob"] = mdl.predict(t[FEATS])
        # 정답이 아직 없는 그 해의 최근 주도 예측만 해 둔다 (지난 예측 확인에서 '대기'로 표시)
        pend = panel[(panel["date"].str[:4] == y) & panel["label"].isna() & (panel["date"] < panel["date"].max())]
        if len(pend):
            pp = pend.copy()
            pp["prob"] = mdl.predict(pp[FEATS])
            preds.append(pp[["date", "ticker", "prob", "fwd", "excess", "label"]])
        preds.append(t[["date", "ticker", "prob", "fwd", "excess", "label"]])
        rows.append(year_report(t, y, adj, kospi, step, horizon))
    return pd.DataFrame(rows), (pd.concat(preds) if preds else pd.DataFrame())


def zone_stats(preds):
    preds = preds[preds["label"].notna()]
    """확률 순위를 다섯 구간(하위 20%부터 상위 20%)으로 나눠, 과거 검증에서 각 구간 종목의 실제 성적."""
    p = preds.copy()
    p["pct"] = p.groupby("date")["prob"].rank(pct=True)
    p["zone"] = np.minimum(4, (p["pct"] * 5).astype(int))
    p["vs_avg"] = p["fwd"] - p.groupby("date")["fwd"].transform("mean")  # 전체 종목 평균 대비
    out = []
    for z in range(5):
        g = p[p["zone"] == z]
        out.append({"hit": round(float((g["excess"] > 0).mean()) * 100, 1),
                    "ex": round(float(g["vs_avg"].mean()) * 100, 2),
                    "up": round(float((g["fwd"] > 0).mean()) * 100, 1)})
    return out


def type_stats(preds, sizes=(3, 10)):
    """검증 기록에서 상위 3종목(공격형)·10종목(안정형)의 실제 성적."""
    d = preds[preds["label"].notna()].copy()
    d["avg"] = d.groupby("date")["fwd"].transform("mean")
    d["win"] = d["fwd"] > d["avg"]
    d["rk"] = d.groupby("date")["prob"].rank(ascending=False, method="first")
    last = sorted(d["date"].unique())[-52:]
    out = {"base": round(float(d["win"].mean()) * 100, 1)}
    for n in sizes:
        t = d[d["rk"] <= n]
        per = t.groupby("date")["win"].sum()
        out[str(n)] = {"hit": round(float(t["win"].mean()) * 100, 1),
                       "hit_recent": round(float(t[t["date"].isin(last)]["win"].mean()) * 100, 1),
                       "ex": round(float((t["fwd"] - t["avg"]).mean()) * 100, 2),
                       "none": round(float((per == 0).mean()) * 100, 1),
                       "weeks": int(t["date"].nunique())}
    return out


def year_report(t, y, adj=None, kospi=None, step=4, horizon=HORIZON):
    """한 해 성적: 맞힌 비율, 상위 10% 종목의 초과수익,
    4주마다 상위 30종목으로 갈아탔을 때의 실제 누적 수익 (보유 기간이 겹치거나 비지 않게 날짜 사이로 계산)."""
    t = t.copy()
    t["dec"] = t.groupby("date")["prob"].rank(pct=True)
    top = t[t["dec"] > 0.9]
    hit = (top["excess"] > 0).mean()
    ds = sorted(t["date"].unique())[::step]
    port, mkt, kos = [], [], []
    days = list(adj.index) if adj is not None else []
    for i, d in enumerate(ds):
        g = t[t["date"] == d]
        if adj is not None and d in days:
            nxt = ds[i + 1] if i + 1 < len(ds) else days[min(len(days) - 1, days.index(d) + horizon)]
            seg = adj.loc[d:nxt].ffill()
            r = (seg.iloc[-1] / seg.iloc[0] - 1)
            port.append(r.reindex(g.nlargest(30, "prob")["ticker"]).fillna(0).mean() - COST)
            mkt.append(r.reindex(g["ticker"]).fillna(0).mean())
            if kospi is not None:
                kos.append(kospi[nxt] / kospi[d] - 1)
        else:
            port.append(g.nlargest(30, "prob")["fwd"].mean() - COST)
            mkt.append(g["fwd"].mean())
    port, mkt = np.array(port), np.array(mkt)
    return {
        "연도": y,
        "구분력": round(auc(t["label"], t["prob"]), 3),
        "상위10%_시장이긴비율": round(hit, 3),
        "상위10%_평균초과": round(top["excess"].mean(), 4),
        "상위30_연수익": round(np.prod(1 + port) - 1, 4),
        "전체평균_연수익": round(np.prod(1 + mkt) - 1, 4),
        "코스피_연수익": round(np.prod(1 + np.array(kos)) - 1, 4) if kos else np.nan,
    }


def similar_periods(mkt_w, latest_date, k=SIMILAR_K):
    """지금과 국면·심리가 가장 닮은 과거 주 찾기 (최근 6개월은 제외)."""
    cols = [c for c in REGIME + MOOD if mkt_w[c].notna().mean() > 0.8]
    hist = mkt_w[cols].dropna()
    z = (hist - hist.mean()) / hist.std().replace(0, 1)
    if latest_date not in z.index:
        return pd.DataFrame(), cols
    now = z.loc[latest_date]
    past = z[z.index < z.index[max(0, list(z.index).index(latest_date) - 26)]]
    past = past[mkt_w.loc[past.index, "kospi_fwd"].notna()]
    dist = np.sqrt(((past - now) ** 2).sum(axis=1)).sort_values()
    # 같은 시기만 잔뜩 뽑히지 않게 서로 4주 이상 떨어진 주만 고른다
    chosen = []
    for d in dist.index:
        if all(abs((pd.Timestamp(d) - pd.Timestamp(c)).days) > 27 for c in chosen):
            chosen.append(d)
        if len(chosen) >= k:
            break
    out = mkt_w.loc[chosen, ["kospi", "kospi_fwd"]].copy()
    out["거리"] = dist.loc[chosen]
    return out, cols


def axis_strength(panel, dates):
    """닮은 과거 시기에 각 지표가 얼마나 잘 통했는지(순위상관). 축별 점수 방향과 가중치로 쓴다."""
    sub = panel[panel["date"].isin(dates) & panel["excess"].notna()]
    ic = {}
    for c in FUND + TECH + FLOW:
        vals = sub.groupby("date").apply(lambda g: g[c].corr(g["excess"], method="spearman"),
                                         include_groups=False)
        ic[c] = vals.mean()
    return pd.Series(ic).fillna(0)


def market_temperature(mkt_w, date):
    """시장 심리 온도 0~100: 과거 전체에서 지금이 얼마나 '탐욕' 쪽인지."""
    greed_up = ["m_breadth", "m_hilo", "m_turnover", "m_up_ratio", "m_ind_buy"]
    greed_down = ["m_vol"]
    sc = []
    for c in greed_up + greed_down:
        s = mkt_w[c].dropna()
        if date not in s.index or len(s) < 50:
            continue
        pct = (s < s.loc[date]).mean()
        sc.append(pct if c in greed_up else 1 - pct)
    return round(100 * np.mean(sc)) if sc else None


def predict_latest(panel, mkt_w, pool=None):
    lab = panel[panel["label"].notna()]
    latest = panel["date"].max()
    mdl = fit(lab)
    now = panel[panel["date"] == latest].copy()
    now["prob"] = mdl.predict(now[FEATS])
    wv = week_view(panel)
    mdl_w = fit(wv[wv["label"].notna()])
    now["prob_w"] = mdl_w.predict(now[FEATS])
    # 종목별 판단 근거: 각 지표가 확률을 얼마나 올리고 내렸는지 (나무 모델의 기여도)
    res_contrib = {
        "m": pd.DataFrame(mdl.predict(now[FEATS], pred_contrib=True)[:, :-1], index=now["ticker"].values, columns=FEATS),
        "w": pd.DataFrame(mdl_w.predict(now[FEATS], pred_contrib=True)[:, :-1], index=now["ticker"].values, columns=FEATS),
    }

    # 30종목 안 순서: 1개월은 순서 전용 모델, 1주는 규칙
    now["ord_m"] = np.nan
    now["ord_w"] = np.nan
    if pool is not None and len(pool):
        tm = now.nlargest(30, "prob").copy()
        tm["oth"] = tm["prob_w"]
        now.loc[tm.index, "ord_m"] = fit_rerank(pool).predict(tm[RR_FEATS])
    tw = now.nlargest(30, "prob_w")
    now.loc[tw.index, "ord_w"] = week_order(tw)

    sim, sim_cols = similar_periods(mkt_w, latest)
    ic = axis_strength(panel, list(sim.index)) if len(sim) else pd.Series(0, index=FUND + TECH + FLOW)
    for name, cols in AXES.items():
        w = ic[cols]
        score = sum(np.where(w[c] >= 0, now[c], 1 - now[c]) * abs(w[c]) for c in cols)
        tot = abs(w).sum()
        now[name] = 100 * score / tot if tot > 0 else 50

    imp = pd.Series(mdl.feature_importance("gain"), index=FEATS)
    axis_imp = {"기본적 분석": imp[FUND].sum(), "기술적 분석": imp[TECH].sum(),
                "수급·종목 심리": imp[FLOW].sum(), "시장 국면": imp[REGIME].sum(),
                "시장 심리": imp[MOOD].sum()}
    tot = sum(axis_imp.values()) or 1
    axis_imp = {k: round(100 * v / tot, 1) for k, v in axis_imp.items()}

    temp = market_temperature(mkt_w, latest)
    up_rate = (sim["kospi_fwd"] > 0).mean() if len(sim) else None
    avg = sim["kospi_fwd"].mean() if len(sim) else None
    return {
        "date": latest, "now": now, "contrib": res_contrib, "similar": sim, "ic": ic, "axis_imp": axis_imp,
        "temperature": temp, "market_up_rate": up_rate, "market_avg": avg,
    }
