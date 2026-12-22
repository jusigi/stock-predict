"""휴대폰으로 보는 결과 화면(docs/index.html) 만들기."""
import html
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from config import DOCS, TOP_N, HORIZON

KST = timezone(timedelta(hours=9))

NAMES = {
    "f_ey": "이익 대비 싼 주가", "f_by": "자산 대비 싼 주가", "f_roe": "자기자본이익률", "f_div": "배당수익률",
    "f_eps_g": "1년 이익 증가", "f_size": "기업 규모(큰 기업)",
    "t_r1w": "1주 수익률", "t_r1m": "1개월 수익률", "t_r3m": "3개월 수익률", "t_r6m": "6개월 수익률",
    "t_r12_1": "1년 추세(최근 1개월 제외)", "t_ma20": "20일선 위 이격", "t_ma60": "60일선 위 이격",
    "t_ma120": "120일선 위 이격", "t_rsi": "상대강도", "t_hi52": "52주 신고가 근접", "t_vol20": "주가 변동성",
    "t_dd3m": "3개월 고점 대비 덜 빠짐", "t_valratio": "최근 거래대금 급증",
    "p_frgn1w": "외국인 1주 순매수", "p_inst1w": "기관 1주 순매수", "p_frgn4w": "외국인 4주 순매수",
    "p_inst4w": "기관 4주 순매수", "p_frgn_pct_chg": "외국인 지분 증가(12주)", "p_value_share": "거래대금 쏠림",
}


def fmt_pct(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def regime_text(row):
    a, b = row.get("r_kospi_ma200"), row.get("r_kospi_3m")
    if a is None or np.isnan(a):
        return "판단 자료 부족"
    if a > 0.03 and b > 0:
        return "상승 국면"
    if a < -0.03 and b < 0:
        return "하락 국면"
    return "횡보·전환 국면"


def temp_text(t):
    if t is None:
        return "-"
    return ["극단적 공포", "공포", "중립", "탐욕", "극단적 탐욕"][min(4, int(t // 20))]


CSS = """
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,'Apple SD Gothic Neo','Noto Sans KR',sans-serif;
background:#f4f5f7;color:#1d2330;font-size:15px;line-height:1.5}
main{max-width:760px;margin:0 auto;padding:16px}
h1{font-size:21px;margin:6px 0 2px}h2{font-size:17px;margin:0 0 10px}
.sub{color:#6b7280;font-size:13px}
.card{background:#fff;border-radius:14px;padding:16px;margin:14px 0;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.k{font-size:12px;color:#6b7280}.v{font-size:20px;font-weight:700}
.bar{height:12px;border-radius:6px;background:linear-gradient(90deg,#2563eb,#a3a3a3,#dc2626);position:relative;margin:8px 0 4px}
.pin{position:absolute;top:-5px;width:4px;height:22px;background:#111;border-radius:2px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th,td{padding:7px 5px;border-bottom:1px solid #eef0f3;text-align:right;white-space:nowrap}
th{color:#6b7280;font-weight:600;font-size:12px}td:first-child,th:first-child{text-align:left}
.nm{text-align:left!important;white-space:normal}.code{color:#9ca3af;font-size:11px}
.up{color:#dc2626}.dn{color:#2563eb}
.chip{display:inline-block;padding:3px 9px;border-radius:999px;background:#eef2ff;margin:3px 4px 0 0;font-size:13px}
.chip.neg{background:#fef2f2}
.mini{display:inline-block;width:46px;height:6px;background:#e5e7eb;border-radius:3px;vertical-align:middle}
.mini i{display:block;height:100%;border-radius:3px;background:#4f46e5}
.sc{display:inline-block;min-width:34px;text-align:center;padding:3px 0;border-radius:6px;font-weight:600}
.warn{font-size:12.5px;color:#6b7280}
.scroll{overflow-x:auto}
"""


def mini(v):
    v = 0 if v is None or np.isnan(v) else v
    return f'<span class="mini"><i style="width:{v:.0f}%"></i></span> {v:.0f}'


def sc(v):
    v = 0 if v is None or np.isnan(v) else v
    return f'<span class="sc" style="background:rgba(79,70,229,{0.08 + 0.6 * v / 100:.2f});color:{"#fff" if v > 60 else "#1d2330"}">{v:.0f}</span>'


def cls(x):
    return "up" if x > 0 else "dn"


def build_page(res, wf, names, mkt_w, past_checks, progress=100.0, demo=False):
    now = res["now"].copy()
    now["이름"] = now["ticker"].map(names).fillna(now["ticker"])
    top = now.nlargest(TOP_N, "prob")
    d = res["date"]
    dd = f"{d[:4]}.{d[4:6]}.{d[6:]}"
    row = mkt_w.loc[d].to_dict()
    t = res["temperature"]

    sim = res["similar"]
    sim_rows = "".join(
        f"<tr><td>{i[:4]}.{i[4:6]}.{i[6:]}</td><td class='{cls(r.kospi_fwd)}'>{fmt_pct(r.kospi_fwd)}</td></tr>"
        for i, r in sim.head(8).iterrows())

    ic = res["ic"].sort_values()
    good = "".join(f'<span class="chip">{NAMES[c]}</span>' for c in ic.index[::-1][:5] if ic[c] > 0)
    bad = "".join(f'<span class="chip neg">{NAMES[c]}</span>' for c in ic.index[:4] if ic[c] < 0)

    imp = "".join(f"<tr><td>{k}</td><td>{mini(v)}%</td></tr>" for k, v in res["axis_imp"].items())

    rows = ""
    for i, (_, r) in enumerate(top.iterrows(), 1):
        rows += (f"<tr><td>{i}</td><td class='nm'><b>{html.escape(str(r['이름']))}</b><br>"
                 f"<span class='code'>{r['ticker']} · {r['close']:,.0f}원</span></td>"
                 f"<td><b>{r['prob'] * 100:.0f}%</b></td>"
                 f"<td>{sc(r['기본'])}</td><td>{sc(r['기술'])}</td><td>{sc(r['수급심리'])}</td></tr>")

    wf_rows = ""
    if len(wf):
        for _, r in wf.iterrows():
            wf_rows += (f"<tr><td>{r['연도']}</td><td>{r['구분력']:.2f}</td><td>{r['상위10%_시장이긴비율'] * 100:.0f}%</td>"
                        f"<td class='{cls(r['상위10%_월평균초과'])}'>{fmt_pct(r['상위10%_월평균초과'])}</td>"
                        f"<td class='{cls(r['상위30_연수익'])}'>{fmt_pct(r['상위30_연수익'], 0)}</td>"
                        f"<td class='{cls(r['전체평균_연수익'])}'>{fmt_pct(r['전체평균_연수익'], 0)}</td>"
                        f"<td class='{cls(r['코스피_연수익'])}'>{fmt_pct(r['코스피_연수익'], 0)}</td></tr>")
        avg_auc = wf["구분력"].mean()
        avg_hit = wf["상위10%_시장이긴비율"].mean()
        beat = (wf["상위30_연수익"] > wf["전체평균_연수익"]).sum()
        wf_sum = (f"<p class='sub'>평균 구분력 {avg_auc:.2f} (0.5면 동전 던지기 수준), "
                  f"상위 10% 종목이 시장을 이긴 비율 평균 {avg_hit * 100:.0f}%, "
                  f"{len(wf)}년 중 {beat}년 전체 종목 평균보다 나았음 (수수료·세금 0.3% 반영)</p>")
    else:
        wf_sum = "<p class='sub'>검증할 만큼 자료가 쌓이면 표시됩니다.</p>"

    pc = ""
    if past_checks:
        for c in past_checks[-6:][::-1]:
            pc += (f"<tr><td>{c['date'][:4]}.{c['date'][4:6]}.{c['date'][6:]}</td>"
                   f"<td class='{cls(c['top'])}'>{fmt_pct(c['top'])}</td><td class='{cls(c['mkt'])}'>{fmt_pct(c['mkt'])}</td>"
                   f"<td>{c['hit'] * 100:.0f}%</td></tr>")
        pc = ("<table><tr><th>예측한 날</th><th>상위 30 평균</th><th>시장 중간값</th><th>시장 이긴 종목</th></tr>"
              f"{pc}</table>")
    else:
        pc = "<p class='sub'>예측한 지 1개월이 지나면 실제 결과가 여기에 쌓입니다.</p>"

    up = res["market_up_rate"]
    note = ""
    if demo:
        note = "<div class='card' style='background:#fff7ed'><b>시험용 가짜 자료로 만든 화면입니다.</b> 숫자는 의미가 없습니다.</div>"
    elif progress < 100:
        note = f"<div class='card' style='background:#fff7ed'>자료 수집 진행률 {progress:.0f}% — 다 모이면 결과가 더 정확해집니다.</div>"

    pin = 0 if t is None else t
    updated = datetime.now(KST).strftime("%Y.%m.%d %H:%M")
    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>주가 방향 예측</title><style>{CSS}</style></head>
<body><main>
<h1>주가 방향 예측</h1><div class="sub">기준일 {dd} · 1개월(20거래일) 뒤 예측 · 갱신 {updated}</div>
{note}
<div class="card"><h2>지금 시장</h2>
<div class="grid">
<div><div class="k">시장 국면</div><div class="v">{regime_text(row)}</div></div>
<div><div class="k">닮은 과거 시기, 1개월 뒤 코스피가 오른 비율</div><div class="v">{'-' if up is None else f'{up * 100:.0f}%'}</div>
<div class="k">평균 {fmt_pct(res['market_avg'])}</div></div>
</div>
<div style="margin-top:14px"><div class="k">시장 심리 온도</div>
<div class="v">{'-' if t is None else t}점 · {temp_text(t)}</div>
<div class="bar"><span class="pin" style="left:calc({pin}% - 2px)"></span></div>
<div class="sub" style="display:flex;justify-content:space-between"><span>공포</span><span>탐욕</span></div></div>
<div class="grid" style="margin-top:12px;font-size:13px">
<div>코스피 200일선 대비 {fmt_pct(row.get('r_kospi_ma200'))}</div><div>코스피 3개월 {fmt_pct(row.get('r_kospi_3m'))}</div>
<div>국고채 3년 {'-' if pd.isna(row.get('r_y3')) else f"{row.get('r_y3'):.2f}%"}</div>
<div>60일선 위 종목 비율 {fmt_pct(row.get('m_breadth'), 0, False)}</div>
</div></div>

<div class="card"><h2>지금과 닮은 과거 시기</h2>
<p class="sub">금리·지수 추세·환율·심리 지표가 지금과 가장 비슷했던 주들입니다.</p>
<table><tr><th>날짜</th><th>1개월 뒤 코스피</th></tr>{sim_rows}</table>
<h2 style="margin-top:16px">그 시기에 잘 통한 조건</h2><div>{good or '-'}</div>
<h2 style="margin-top:14px">그 시기에 오히려 불리했던 조건</h2><div>{bad or '-'}</div></div>

<div class="card"><h2>시장을 이길 확률 상위 {TOP_N}종목</h2>
<p class="sub">확률은 1개월 뒤 수익률이 분석 대상 종목의 중간값보다 높을 가능성입니다. 축별 점수는 닮은 과거 시기에 통했던 방향으로 매긴 0~100점입니다.</p>
<div class="scroll"><table><tr><th>순위</th><th class="nm">종목</th><th>확률</th><th>기본</th><th>기술</th><th>수급심리</th></tr>{rows}</table></div></div>

<div class="card"><h2>예측 모델이 판단에 쓴 비중</h2><table>{imp}</table></div>

<div class="card"><h2>지난 예측 확인</h2>{pc}</div>

<div class="card"><h2>10년 역추적 검증</h2>
<p class="sub">해마다 그 이전 자료로만 학습하고 그 해를 맞혀 본 결과입니다(미래 정보 사용 없음). 승률·월초과는 확률 상위 10% 종목 기준, 상위30·전체평균·코스피는 4주마다 갈아탔을 때의 한 해 누적 수익입니다.</p>{wf_sum}
<div class="scroll"><table><tr><th>연도</th><th>구분력</th><th>승률</th><th>월초과</th><th>상위30</th><th>전체평균</th><th>코스피</th></tr>{wf_rows}</table></div></div>

<p class="warn">이 화면은 과거 자료의 통계로 만든 참고 자료이며 투자 권유가 아닙니다. 갑작스러운 사건은 예측할 수 없고, 과거에 통한 조건이 앞으로도 통한다는 보장은 없습니다. 투자 판단과 책임은 본인에게 있습니다.</p>
</main></body></html>"""


def save(page, res, names):
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    now = res["now"].copy()
    now["name"] = now["ticker"].map(names)
    cols = ["ticker", "name", "close", "prob", "기본", "기술", "수급심리"]
    now.sort_values("prob", ascending=False)[cols].to_csv(
        os.path.join(DOCS, "latest.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(DOCS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"date": res["date"], "temperature": res["temperature"],
                   "market_up_rate": res["market_up_rate"], "axis_imp": res["axis_imp"],
                   "top": now.nlargest(TOP_N, "prob")[["ticker", "name", "prob"]].to_dict("records")},
                  f, ensure_ascii=False, indent=1, default=float)
