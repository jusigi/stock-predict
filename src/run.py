"""전체 실행: 자료 수집 → 지표 계산 → 검증 → 예측 → 화면 저장.

    python src/run.py            # 실제 실행 (깃허브에서 매일 자동)
    python src/run.py --demo     # 가짜 자료로 프로그램 점검
    python src/run.py --skip-collect
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402


def main():
    demo = "--demo" in sys.argv
    if demo:
        config.DATA = os.path.join(config.ROOT, "demo_data")
        config.DOCS = os.path.join(config.ROOT, "demo_docs")
        for m in ("collect", "features", "report"):
            sys.modules.pop(m, None)
        import demo_data
        demo_data.make(config.DATA)
    elif "--skip-collect" not in sys.argv:
        import collect
        collect.DATA = config.DATA
        collect.main()

    import features
    import model
    import report
    features.DATA = config.DATA
    report.DOCS = config.DOCS

    state_path = os.path.join(config.DATA, "state.json")
    state = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {}
    names = state.get("names", {})
    progress = state.get("progress", 100.0)

    panel, mkt, adj = features.build()
    weeks = panel["date"].nunique()
    print(f"분석표 {len(panel):,}줄, {weeks}주, 종목 {panel['ticker'].nunique():,}개", flush=True)
    if weeks < 160:
        print("자료가 3년치도 안 돼 예측을 건너뜁니다 (다음 실행 때 이어서 수집)")
        return

    mkt_w = mkt.loc[sorted(panel["date"].unique())]
    wf_path = os.path.join(config.DATA, "walk_forward.csv")
    # 검증은 오래 걸리므로 일주일에 한 번(월요일) 또는 결과가 없을 때만 다시 한다
    redo = demo or not os.path.exists(wf_path) or pd.Timestamp.now(tz="Asia/Seoul").weekday() == 0 \
        or "--full" in sys.argv or "평균초과" not in open(wf_path, encoding="utf-8").readline().replace("월평균초과", "")
    q_path = os.path.join(config.DATA, "zones.json")
    redo = redo or not os.path.exists(q_path)
    zones = {}
    if redo:
        wf, preds_m = model.walk_forward(panel, adj, mkt["kospi"])
        wf.to_csv(wf_path, index=False)
        zones["m"] = model.zone_stats(preds_m)
    wf = pd.read_csv(wf_path, dtype={"연도": str})
    wfw_path = os.path.join(config.DATA, "walk_forward_week.csv")
    if redo or not os.path.exists(wfw_path):
        wfw, preds_w = model.walk_forward(model.week_view(panel), adj, mkt["kospi"], step=1, horizon=5, gap=2)
        wfw.to_csv(wfw_path, index=False)
        zones["w"] = model.zone_stats(preds_w)
    if zones:
        json.dump(zones, open(q_path, "w", encoding="utf-8"), ensure_ascii=False)
    res_zones = json.load(open(q_path, encoding="utf-8")) if os.path.exists(q_path) else {}
    wfw = pd.read_csv(wfw_path, dtype={"연도": str})

    res = model.predict_latest(panel, mkt_w)

    # 예측 기록 남기기, 1개월 지난 예측은 실제 결과와 비교
    pred_dir = os.path.join(config.DATA, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    res["now"][["ticker", "close", "prob", "prob_w"]].to_csv(os.path.join(pred_dir, f"{res['date']}.csv"), index=False)
    days = list(adj.index)
    checks = []
    for f in sorted(os.listdir(pred_dir)):
        d = f[:8]
        if d not in days or days.index(d) + config.HORIZON >= len(days):
            continue
        d2 = days[days.index(d) + config.HORIZON]
        p = pd.read_csv(os.path.join(pred_dir, f), dtype={"ticker": str})
        r = (adj.loc[d2] / adj.loc[d] - 1).reindex(p["ticker"]).values
        p["ret"] = r
        med = p["ret"].median()
        top = p.nlargest(config.TOP_N, "prob")
        checks.append({"date": d, "top": top["ret"].mean(), "mkt": med, "hit": (top["ret"] > med).mean()})

    page = report.build_page(res, wf, names, mkt_w, checks, progress, demo, wfw, res_zones)
    report.save(page, res, names)
    print("완료:", os.path.join(config.DOCS, "index.html"))


if __name__ == "__main__":
    main()
