"""자료 수집: 한국거래소(KRX) 자료를 10년치 모으고, 이후에는 매일 새 날짜만 추가한다.

- 일별 자료(전 종목): 종가, 거래량, 거래대금, 등락률
- 주별 자료(전 종목, 매주 마지막 거래일): 재무지표, 시가총액, 외국인 지분율, 외국인·기관 순매수
- 시장 자료(일별): 코스피·코스닥 지수, 투자자별 순매수, 국고채·회사채 금리, 원달러 환율

중간에 멈춰도 다음 실행 때 이어서 모은다.
"""
import json
import os
import time
from datetime import datetime, timedelta

import pandas as pd

from config import DATA, YEARS, TIME_LIMIT_MIN, SLEEP

START_TIME = time.time()
STATE = os.path.join(DATA, "state.json")


def log(msg):
    print(datetime.now().strftime("%H:%M:%S"), msg, flush=True)


def out_of_time():
    return (time.time() - START_TIME) / 60 > TIME_LIMIT_MIN


def retry(fn, *a, tries=4, **k):
    for i in range(tries):
        try:
            r = fn(*a, **k)
            time.sleep(SLEEP)
            return r
        except Exception as e:  # 거래소 서버가 가끔 응답을 끊는다
            log(f"  재시도 {i + 1}/{tries}: {e}")
            time.sleep(3 * (i + 1))
    return None


_last_cp = [0.0]


def checkpoint(msg, force=False):
    """깃허브에서 실행 중이면 20분마다 중간 결과와 실행 기록을 저장소에 올린다."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return
    if not force and time.time() - _last_cp[0] < 1200:
        return
    _last_cp[0] = time.time()
    import subprocess
    cmds = [["git", "config", "user.name", "주가예측봇"],
            ["git", "config", "user.email", "actions@users.noreply.github.com"],
            ["git", "add", "-A", "data", "docs"],
            ["git", "commit", "-qm", f"진행 중: {msg}"],
            ["git", "pull", "-q", "--rebase", "-X", "ours", "origin", "main"],
            ["git", "push", "-q"]]
    for c in cmds:
        subprocess.run(c, cwd=os.path.dirname(DATA), capture_output=True)


def load_state():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"daily_done": [], "weekly_done": [], "names": {}}


def save_state(s):
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False)


def append_year_file(folder, df):
    """연도별 파일에 덧붙여 저장 (파일 하나가 너무 커지지 않게)."""
    os.makedirs(folder, exist_ok=True)
    df = df.copy()
    df["year"] = df["date"].str[:4]
    for y, g in df.groupby("year"):
        path = os.path.join(folder, f"{y}.parquet")
        g = g.drop(columns="year")
        if os.path.exists(path):
            old = pd.read_parquet(path)
            old = old[~old["date"].isin(g["date"].unique())]
            g = pd.concat([old, g], ignore_index=True)
        g.sort_values(["date", "ticker"]).to_parquet(path, index=False)


def business_days(stock, start, end):
    days = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        df = retry(stock.get_index_ohlcv, max(start, f"{y}0101"), min(end, f"{y}1231"), "1001")
        if df is not None:
            days += [d.strftime("%Y%m%d") for d in pd.to_datetime(df.index)]
    return sorted(set(days))


def week_last_days(days):
    s = pd.Series(pd.to_datetime(days))
    wk = s.dt.isocalendar()
    key = wk["year"].astype(str) + "-" + wk["week"].astype(str)
    return [d.strftime("%Y%m%d") for d in s.groupby(key.values).max().sort_values()]


def collect_market(stock, bond, start, end):
    """시장 전체 자료는 기간 단위로 받을 수 있어 매번 처음부터 다시 받는다 (호출 수가 적음)."""
    log("시장 자료 수집")
    frames = []
    y0 = int(start[:4])
    y1 = int(end[:4])
    idx_parts, inv_parts = [], []
    for y in range(y0, y1 + 1):
        a = max(start, f"{y}0101")
        b = min(end, f"{y}1231")
        k = retry(stock.get_index_ohlcv, a, b, "1001")
        q = retry(stock.get_index_ohlcv, a, b, "2001")
        if k is not None and q is not None:
            idx_parts.append(pd.DataFrame({
                "kospi": k["종가"], "kospi_value": k["거래대금"], "kosdaq": q["종가"],
            }))
        inv = retry(stock.get_market_trading_value_by_date, a, b, "ALL")
        if inv is not None:
            cols = {c: c for c in inv.columns}
            inv = inv.rename(columns=cols)
            pick = pd.DataFrame(index=inv.index)
            pick["m_ind"] = inv.get("개인")
            pick["m_frgn"] = inv.get("외국인합계", inv.get("외국인"))
            pick["m_inst"] = inv.get("기관합계")
            inv_parts.append(pick)
    m = pd.concat(idx_parts)
    if inv_parts:
        m = m.join(pd.concat(inv_parts), how="left")

    for name, code in [("y3", "국고채3년"), ("y10", "국고채10년"), ("cd", "CD"),
                       ("aa", "회사채AA"), ("bbb", "회사채BBB")]:
        parts = []
        for y in range(y0, y1 + 1):
            a = max(start, f"{y}0101")
            b = min(end, f"{y}1231")
            r = retry(bond.get_otc_treasury_yields, a, b, code)
            if r is not None and len(r):
                parts.append(r["수익률"].rename(name))
        if parts:
            m = m.join(pd.concat(parts), how="left")

    try:  # 환율은 거래소 자료가 아니라 별도 도구로 받는다 (실패해도 계속)
        import FinanceDataReader as fdr
        fx = fdr.DataReader("USD/KRW", f"{start[:4]}-{start[4:6]}-{start[6:]}")
        m = m.join(fx["Close"].rename("usdkrw"), how="left")
    except Exception as e:
        log(f"  환율 수집 실패(건너뜀): {e}")

    m.index = [d.strftime("%Y%m%d") for d in pd.to_datetime(m.index)]
    m.index.name = "date"
    m = m[~m.index.duplicated(keep="last")].sort_index().ffill()
    m.reset_index().to_parquet(os.path.join(DATA, "market.parquet"), index=False)


def collect_daily(stock, days, state):
    done = set(state["daily_done"])
    todo = [d for d in days if d not in done]
    log(f"일별 자료: 남은 날짜 {len(todo)}일")
    buf = []
    for i, d in enumerate(todo):
        if out_of_time():
            log("시간 제한 도달 — 다음 실행 때 이어서 수집")
            break
        df = retry(stock.get_market_ohlcv, d, market="ALL")
        if df is None:
            continue
        df = df.reset_index().rename(columns={"티커": "ticker", "종가": "close", "거래량": "volume",
                                              "거래대금": "value", "등락률": "chg"})
        df["date"] = d
        buf.append(df[["date", "ticker", "close", "volume", "value", "chg"]])
        done.add(d)
        if len(buf) >= 60 or i == len(todo) - 1:
            append_year_file(os.path.join(DATA, "daily"), pd.concat(buf))
            buf = []
            state["daily_done"] = sorted(done)
            save_state(state)
            log(f"  일별 {i + 1}/{len(todo)} 저장 ({d})")
            checkpoint(f"일별 {i + 1}/{len(todo)}")
    if buf:
        append_year_file(os.path.join(DATA, "daily"), pd.concat(buf))
        state["daily_done"] = sorted(done)
        save_state(state)


def collect_weekly(stock, wdays, state):
    # 이번 주처럼 아직 끝나지 않은 주는 날마다 마지막 날이 바뀌므로, 목록에 없는 옛 날짜는 지운다
    valid = set(wdays)
    stale = [d for d in state["weekly_done"] if d not in valid]
    if stale:
        folder = os.path.join(DATA, "weekly")
        for y in {d[:4] for d in stale}:
            p = os.path.join(folder, f"{y}.parquet")
            if os.path.exists(p):
                w = pd.read_parquet(p)
                w[~w["date"].isin(stale)].to_parquet(p, index=False)
        state["weekly_done"] = [d for d in state["weekly_done"] if d in valid]

    done = set(state["weekly_done"])
    todo = [d for d in wdays if d not in done]
    log(f"주별 자료: 남은 주 {len(todo)}주")
    names = state.get("names", {})
    buf = []
    for i, d in enumerate(todo):
        if out_of_time():
            log("시간 제한 도달 — 다음 실행 때 이어서 수집")
            break
        pos = wdays.index(d)
        frm = (datetime.strptime(wdays[pos - 1], "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d") \
            if pos > 0 else (datetime.strptime(d, "%Y%m%d") - timedelta(days=6)).strftime("%Y%m%d")

        fu = retry(stock.get_market_fundamental, d, market="ALL")
        cap = retry(stock.get_market_cap, d, market="ALL")
        fr = retry(stock.get_exhaustion_rates_of_foreign_investment, d, "ALL")
        nf = retry(stock.get_market_net_purchases_of_equities, frm, d, "ALL", "외국인")
        ni = retry(stock.get_market_net_purchases_of_equities, frm, d, "ALL", "기관합계")
        if fu is None or cap is None:
            continue
        w = fu[["BPS", "PER", "PBR", "EPS", "DIV", "DPS"]].copy()
        w["mcap"] = cap["시가총액"]
        w["shares"] = cap["상장주식수"]
        if fr is not None and "지분율" in fr:
            w["frgn_pct"] = fr["지분율"]
        if nf is not None and len(nf):
            w["frgn_net"] = nf["순매수거래대금"]
            names.update(nf["종목명"].to_dict())
        if ni is not None and len(ni):
            w["inst_net"] = ni["순매수거래대금"]
            names.update(ni["종목명"].to_dict())
        w.index.name = "ticker"
        w = w.reset_index()
        w["date"] = d
        buf.append(w)
        done.add(d)
        if len(buf) >= 10 or i == len(todo) - 1:
            append_year_file(os.path.join(DATA, "weekly"), pd.concat(buf))
            buf = []
            state["weekly_done"] = sorted(done)
            state["names"] = names
            save_state(state)
            log(f"  주별 {i + 1}/{len(todo)} 저장 ({d})")
            checkpoint(f"주별 {i + 1}/{len(todo)}")
    if buf:
        append_year_file(os.path.join(DATA, "weekly"), pd.concat(buf))
        state["weekly_done"] = sorted(done)
        state["names"] = names
        save_state(state)


def main():
    from pykrx import bond, stock

    os.makedirs(DATA, exist_ok=True)
    try:  # 로그인부터 확인 — 실패하면 몇 시간 헛돌지 않게 바로 멈춘다
        from pykrx.website.comm.auth import get_auth_session
        if get_auth_session() is None:
            raise SystemExit("거래소 로그인 실패: 금고의 KRX_ID·KRX_PW를 확인하세요")
        log("거래소 로그인 확인")
    except ImportError:
        pass
    state = load_state()
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=365 * YEARS + 400)).strftime("%Y%m%d")  # 지표 계산용 1년 여유
    days = business_days(stock, start, end)
    if len(days) < 100:
        raise SystemExit("거래일 자료를 받지 못했습니다 — 거래소 접속을 확인하세요")
    log(f"거래일 {len(days)}일 ({days[0]} ~ {days[-1]})")
    checkpoint("로그인·거래일 확인 완료", force=True)
    collect_market(stock, bond, start, end)
    collect_daily(stock, days, state)
    collect_weekly(stock, week_last_days(days), state)

    total = len(days) + len(week_last_days(days))
    have = len(state["daily_done"]) + len(state["weekly_done"])
    state["progress"] = round(100 * have / total, 1)
    state["last_day"] = days[-1]
    save_state(state)
    log(f"수집 진행률 {state['progress']}%")


if __name__ == "__main__":
    main()
