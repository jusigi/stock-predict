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
#q{width:100%;font-size:16px;padding:12px 14px;border:1.5px solid #c7cbd4;border-radius:10px;outline:none}
#q:focus{border-color:#4f46e5}
#sug button{display:block;width:100%;text-align:left;background:none;border:0;border-bottom:1px solid #eef0f3;padding:11px 4px;font-size:15px;cursor:pointer}
#sug button span{color:#9ca3af;font-size:12px;margin-left:6px}
.big{font-size:34px;font-weight:800;margin:4px 0}
.fl{display:grid;grid-template-columns:minmax(0,1fr) 120px 36px;gap:6px 8px;align-items:center;font-size:13.5px;margin-top:8px}
.fb{height:8px;background:#e5e7eb;border-radius:4px}.fb i{display:block;height:100%;border-radius:4px;background:#4f46e5}
.tabs>input{position:absolute;opacity:0;pointer-events:none}
.tabs>label{display:inline-block;padding:8px 16px;margin:0 6px 10px 0;border-radius:999px;background:#eef0f3;font-weight:600;cursor:pointer;font-size:14px}
.tabs>input:checked+label{background:#4f46e5;color:#fff}.tabs>input:focus-visible+label{outline:2px solid #4f46e5;outline-offset:2px}
.tabs .pane{display:none}.tabs>input:nth-of-type(1):checked~.pw,.tabs>input:nth-of-type(2):checked~.pm{display:block}
.rr{display:flex;justify-content:space-between;gap:10px;padding:7px 0;border-bottom:1px solid #eef0f3;font-size:14px}
.warn{font-size:12.5px;color:#6b7280}
.scroll{overflow-x:auto}
"""


SEARCH_JS = r"""
{
const D=JSON.parse(document.getElementById('sd').textContent);
const q=document.getElementById('q'),sug=document.getElementById('sug'),res=document.getElementById('res');
const all=D.rows.map(r=>({...r,in:true})).concat(D.others.map(o=>({...o,in:false})));
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const norm=s=>String(s).toLowerCase().replace(/\s/g,'');
function find(v){v=norm(v);if(!v)return[];
 const a=all.filter(r=>norm(r.n).includes(v)||r.t.includes(v));
 a.sort((x,y)=>(norm(x.n)===v||x.t===v?-1:0)-(norm(y.n)===v||y.t===v?-1:0)||(y.in-x.in)||(x.n.length-y.n.length));
 return a.slice(0,8);}
function chips(l,neg){return l.length?l.map(x=>'<span class="chip'+(neg?' neg':'')+'">'+esc(x)+'</span>').join(''):'<span class="sub">뚜렷한 항목 없음</span>';}
function rl(l,up){if(!l||!l.length)return '<div class="sub">뚜렷한 요인 없음</div>';
 return l.map(x=>'<div class="rr"><span>'+esc(x[0])+(x[1]==null?'':' <span class="code">'+(x[1]<=50?'상위 '+Math.max(1,x[1]):'하위 '+Math.max(1,100-x[1]))+'%</span>')+'</span><b class="'+(up?'up':'dn')+'">'+(up?'+':'')+x[2]+'%p</b></div>').join('');}
function reasons(r){if(!r.r||!r.r.m)return '';
 const blk=(k,t)=>'<div class="pane p'+k+'"><div class="k" style="margin:8px 0 4px">확률을 올린 요인</div>'+rl(r.r[k].u,1)+'<div class="k" style="margin:10px 0 4px">확률을 내린 요인</div>'+rl(r.r[k].d,0)+'</div>';
 return '<h2 style="margin-top:16px">확률 판단 근거</h2><div class="tabs"><input type="radio" name="rp" id="rw"><label for="rw">1주</label><input type="radio" name="rp" id="rm" checked><label for="rm">1개월</label>'
 +blk('w')+blk('m')+'</div><p class="sub" style="margin-top:6px">수치는 각 요인이 확률을 대략 몇 %p 올리거나 내렸는지입니다. 상위·하위 몇 %는 그 지표 값이 전체 종목 중 어디쯤인지입니다.</p>';}
function show(r){sug.innerHTML='';q.value=r.n;
 if(!r.in){res.innerHTML='<h2 style="margin-top:14px">'+esc(r.n)+' <span class="code">'+esc(r.t)+'</span></h2><p class="sub">이번 주 분석 대상이 아닙니다. 거래대금(최근 20일 평균 5억 원), 주가(1,000원), 시가총액(300억 원) 기준에 못 미치거나 우선주·거래정지 종목은 예측하지 않습니다.</p>';return;}
 const pct=Math.round(100*r.k/D.total);
 const f=D.fn.map((k,j)=>[k,r.f[j]]).filter(x=>x[1]!=null).map(([k,v])=>'<div>'+esc(k)+'</div><div class="fb"><i style="width:'+v+'%"></i></div><div style="text-align:right">'+v+'</div>').join('');
 const ax=['기본','기술','수급심리'].map((n,i)=>'<div><div class="k">'+n+'</div><div class="v">'+(r.a[i]==null?'-':r.a[i])+'</div></div>').join('');
 res.innerHTML='<h2 style="margin-top:14px">'+esc(r.n)+' <span class="code">'+esc(r.t)+' · '+r.c.toLocaleString()+'원</span></h2>'
 +'<div class="grid" style="margin-top:6px">'
 +(r.pw==null?'':'<div><div class="k">1주 뒤 시장을 이길 확률</div><div class="big">'+r.pw+'%</div><div class="sub">'+r.kw.toLocaleString()+'위 (상위 '+Math.round(100*r.kw/D.total)+'%)</div></div>')
 +'<div><div class="k">1개월 뒤 시장을 이길 확률</div><div class="big">'+r.p+'%</div><div class="sub">'+r.k.toLocaleString()+'위 (상위 '+pct+'%)</div></div></div>'
 +'<div class="sub" style="margin-top:4px">분석 대상 '+D.total.toLocaleString()+'종목 기준</div>'
 +'<div class="grid" style="grid-template-columns:repeat(3,minmax(0,1fr));margin-top:12px">'+ax+'</div>'
 +reasons(r)
 +'<details style="margin-top:14px"><summary>지표별 순위 보기 (전체 종목 중 위치, 100이 가장 높음)</summary><div class="fl">'+f+'</div></details>';}
q.addEventListener('input',()=>{const a=find(q.value);res.innerHTML='';
 sug.innerHTML=a.map((r,i)=>'<button data-i="'+i+'">'+esc(r.n)+'<span>'+esc(r.t)+(r.in?' · 1주 '+(r.pw==null?'-':r.pw+'%')+' · 1개월 '+r.p+'%':' · 분석 대상 아님')+'</span></button>').join('');
 sug.querySelectorAll('button').forEach(b=>b.onclick=()=>show(a[+b.dataset.i]));});
q.addEventListener('keydown',e=>{if(e.key==='Enter'){const a=find(q.value);if(a.length)show(a[0]);}});
}
"""


def mini(v):
    v = 0 if v is None or np.isnan(v) else v
    return f'<span class="mini"><i style="width:{v:.0f}%"></i></span> {v:.0f}'


def sc(v):
    if v is None or pd.isna(v):
        return '<span class="sc" style="background:#f3f4f6;color:#9ca3af">-</span>'

    return f'<span class="sc" style="background:rgba(79,70,229,{0.08 + 0.6 * v / 100:.2f});color:{"#fff" if v > 60 else "#1d2330"}">{v:.0f}</span>'


def cls(x):
    return "up" if x > 0 else "dn"


def reasons_for(res, r, key, n=3):
    """한 종목의 확률을 올린 요인·내린 요인 (기여도를 확률 %p로 대략 환산)."""
    from features import REGIME, MOOD
    c = res["contrib"][key].loc[r["ticker"]]
    p = float(r["prob" if key == "m" else "prob_w"])
    scale = p * (1 - p) * 100  # 로그 승산 → 확률 %p 근사
    items = []
    mk = c[REGIME + MOOD].sum()
    items.append(("지금 시장 상황과의 궁합", None, mk * scale))
    for f, v in c.drop(REGIME + MOOD).items():
        lv = r[f]
        items.append((NAMES[f], None if pd.isna(lv) else round(100 * (1 - lv)), v * scale))
    up = sorted([x for x in items if x[2] > 0.3], key=lambda x: -x[2])[:n]
    dn = sorted([x for x in items if x[2] < -0.3], key=lambda x: x[2])[:n]
    fmt = lambda x: [x[0], x[1], round(x[2], 1)]  # noqa: E731
    return {"u": [fmt(x) for x in up], "d": [fmt(x) for x in dn]}


def search_data(res, names):
    """종목 검색용 자료: 분석 대상 전체 + 대상이 아닌 종목 이름."""
    from features import FUND, TECH, FLOW
    now = res["now"].sort_values("prob", ascending=False).reset_index(drop=True)
    ic = res["ic"]
    feats = FUND + TECH + FLOW
    wk = now["prob_w"].rank(ascending=False, method="first") if "prob_w" in now else None
    rows = []
    for i, r in now.iterrows():
        # 닮은 과거 시기에 통한 방향으로 본 지표별 점수 (0~100, 높을수록 유리)
        sc = {}
        for c in feats:
            v = r[c]
            if pd.isna(v):
                continue
            sc[c] = round(100 * (v if ic.get(c, 0) >= 0 else 1 - v))
        reasons = {k: reasons_for(res, r, k) for k in ("w", "m")} if "contrib" in res else {}
        strong = [NAMES[c] for c in sorted(sc, key=lambda c: -sc[c] * abs(ic.get(c, 0)))[:3] if sc[c] >= 60]
        weak = [NAMES[c] for c in sorted(sc, key=lambda c: sc[c] * abs(ic.get(c, 0)) - abs(ic.get(c, 0)) * 100)[:3] if sc[c] <= 40]
        rows.append({
            "t": r["ticker"], "n": names.get(r["ticker"], r["ticker"]), "c": round(float(r["close"])),
            "p": round(float(r["prob"]) * 100, 1), "k": i + 1,
            "pw": None if wk is None else round(float(r["prob_w"]) * 100, 1), "kw": None if wk is None else int(wk[i]),
            "a": [None if pd.isna(r[x]) else round(float(r[x])) for x in ("기본", "기술", "수급심리")],
            "g": strong, "w": weak, "r": reasons,
            "f": [None if pd.isna(r[c]) else round(100 * float(r[c])) for c in feats],
        })
    inside = set(now["ticker"])
    others = [{"t": t, "n": n} for t, n in names.items() if t not in inside]
    return {"rows": rows, "others": others, "total": len(rows), "fn": [NAMES[c] for c in feats]}


def build_page(res, wf, names, mkt_w, past_checks, progress=100.0, demo=False, wfw=None):
    now = res["now"].copy()
    now["이름"] = now["ticker"].map(names).fillna(now["ticker"])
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

    mx = max(res["axis_imp"].values()) or 1
    imp = "".join(
        f"<tr><td>{k}</td><td style='width:55%'><span class='fb' style='display:block'><i style='width:{100 * v / mx:.0f}%'></i></span></td>"
        f"<td><b>{v:.1f}%</b></td></tr>"
        for k, v in sorted(res["axis_imp"].items(), key=lambda x: -x[1]))

    def top_rows(col):
        out = ""
        for i, (_, r) in enumerate(now.nlargest(TOP_N, col).iterrows(), 1):
            out += (f"<tr><td>{i}</td><td class='nm'><b>{html.escape(str(r['이름']))}</b><br>"
                    f"<span class='code'>{r['ticker']} · {r['close']:,.0f}원</span></td>"
                    f"<td><b>{r[col] * 100:.0f}%</b></td>"
                    f"<td>{sc(r['기본'])}</td><td>{sc(r['기술'])}</td><td>{sc(r['수급심리'])}</td></tr>")
        return out
    rows_m = top_rows("prob")
    rows_w = top_rows("prob_w") if "prob_w" in now else ""

    def wf_block(w, per, every):
        if w is None or not len(w):
            return "<p class='sub'>검증할 만큼 자료가 쌓이면 표시됩니다.</p>"
        ex = "상위10%_평균초과" if "상위10%_평균초과" in w else "상위10%_월평균초과"
        rws = ""
        for _, r in w.iterrows():
            rws += (f"<tr><td>{r['연도']}</td><td>{r['구분력']:.2f}</td><td>{r['상위10%_시장이긴비율'] * 100:.0f}%</td>"
                    f"<td class='{cls(r[ex])}'>{fmt_pct(r[ex])}</td>"
                    f"<td class='{cls(r['상위30_연수익'])}'>{fmt_pct(r['상위30_연수익'], 0)}</td>"
                    f"<td class='{cls(r['전체평균_연수익'])}'>{fmt_pct(r['전체평균_연수익'], 0)}</td>"
                    f"<td class='{cls(r['코스피_연수익'])}'>{fmt_pct(r['코스피_연수익'], 0)}</td></tr>")
        beat = (w["상위30_연수익"] > w["전체평균_연수익"]).sum()
        return (f"<p class='sub'>평균 구분력 {w['구분력'].mean():.2f} (0.5면 동전 던지기 수준), "
                f"상위 10% 종목이 시장을 이긴 비율 평균 {w['상위10%_시장이긴비율'].mean() * 100:.0f}%, "
                f"{len(w)}년 중 {beat}년 전체 종목 평균보다 나았음. {every} 상위 30종목으로 갈아탔을 때의 한 해 누적 수익이며, "
                f"갈아탈 때마다 수수료·세금 0.3%를 뺐습니다.</p>"
                f"<div class='scroll'><table><tr><th>연도</th><th>구분력</th><th>승률</th><th>{per}초과</th><th>상위30</th>"
                f"<th>전체평균</th><th>코스피</th></tr>{rws}</table></div>")
    wf_m = wf_block(wf, "월", "4주마다")
    wf_w = wf_block(wfw, "주", "매주")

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
    sd = search_data(res, names)
    sd_json = json.dumps(sd, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    updated = datetime.now(KST).strftime("%Y.%m.%d %H:%M")
    return f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>주가 방향 예측</title><style>{CSS}</style></head>
<body><main>
<h1>주가 방향 예측</h1><div class="sub">기준일 {dd} · 1주·1개월 뒤 예측 · 갱신 {updated}</div>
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

<div class="card" id="search"><h2>종목 검색</h2>
<p class="sub">종목 이름이나 번호(6자리)를 입력하세요. 분석 대상 {sd["total"]:,}종목의 확률과 순위, 강점·약점을 보여 줍니다.</p>
<input id="q" type="search" placeholder="예: 삼성전자, 005930" autocomplete="off">
<div id="sug"></div><div id="res"></div></div>

<div class="card"><h2>시장을 이길 확률 상위 {TOP_N}종목</h2>
<div class="tabs"><input type="radio" name="tp" id="tw"><label for="tw">1주 (단기)</label><input type="radio" name="tp" id="tm" checked><label for="tm">1개월</label>
<div class="pane pw"><p class="sub">확률은 1주(5거래일) 뒤 수익률이 분석 대상 종목의 중간값보다 높을 가능성입니다. 단기 예측은 흔들림이 커서 1개월보다 맞히기 어렵습니다.</p>
<div class="scroll"><table><tr><th>순위</th><th class="nm">종목</th><th>확률</th><th>기본</th><th>기술</th><th>수급심리</th></tr>{rows_w}</table></div></div>
<div class="pane pm"><p class="sub">확률은 1개월(20거래일) 뒤 수익률이 분석 대상 종목의 중간값보다 높을 가능성입니다. 축별 점수는 닮은 과거 시기에 통했던 방향으로 매긴 0~100점입니다.</p>
<div class="scroll"><table><tr><th>순위</th><th class="nm">종목</th><th>확률</th><th>기본</th><th>기술</th><th>수급심리</th></tr>{rows_m}</table></div></div></div></div>

<div class="card"><h2>예측 모델이 판단에 쓴 비중</h2>
<p class="sub">1개월 예측에서 다섯 축이 판단에 쓰인 몫입니다. 모두 더하면 100%이고, 다섯 축이 똑같다면 각각 20%입니다.</p>
<table>{imp}</table></div>

<div class="card"><h2>지난 예측 확인</h2>{pc}</div>

<div class="card"><h2>10년 역추적 검증</h2>
<p class="sub">해마다 그 이전 자료로만 학습하고 그 해를 맞혀 본 결과입니다(미래 정보 사용 없음).</p>
<div class="tabs"><input type="radio" name="vp" id="vw"><label for="vw">1주 (단기)</label><input type="radio" name="vp" id="vm" checked><label for="vm">1개월</label>
<div class="pane pw">{wf_w}</div><div class="pane pm">{wf_m}</div></div></div>

<p class="warn">이 화면은 과거 자료의 통계로 만든 참고 자료이며 투자 권유가 아닙니다. 갑작스러운 사건은 예측할 수 없고, 과거에 통한 조건이 앞으로도 통한다는 보장은 없습니다. 투자 판단과 책임은 본인에게 있습니다.</p>
</main>
<script id="sd" type="application/json">{sd_json}</script>
<script>{SEARCH_JS}</script>
</body></html>"""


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
