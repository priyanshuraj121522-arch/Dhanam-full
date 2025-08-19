import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from utils.data import (
    infer_market, download_prices, latest_prices, fetch_benchmark, get_fx_series,
    fetch_sector_for_tickers, is_india_ticker, fetch_series_for
)
from utils.risk import (
    value_from_positions, weights, daily_returns, portfolio_series, drawdown,
    herfindahl_hirschman_index, compute_correlation, risk_score, scenario_impact,
    variance_contributions, sharpe_ratio, tracking_error, factor_betas
)
from utils import visuals
from utils.report import build_pdf

BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="DHANAM — Full", page_icon="💹", layout="wide")

# Minimal CSS tweak for Bloomberg-like feel
st.markdown("""
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .stMetric label {color:#9BA3AF !important;}
    </style>
""", unsafe_allow_html=True)

# Header
c1,c2,c3 = st.columns([0.12,0.6,0.28])
with c1: st.image(str((BASE_DIR / "assets" / "logo.svg").resolve()))
with c2: st.markdown("### **DHANAM — Smart Portfolio Risk Suite**")
with c3: base_ccy = st.selectbox("Base Currency", ["INR","USD"], index=0)

st.caption("India + USA portfolio analytics • Bloomberg-style dark theme")
st.markdown("---")

# Sidebar
st.sidebar.markdown("## Portfolio")
up = st.sidebar.file_uploader("Upload CSV", type=["csv"])
if up is not None:
    positions = pd.read_csv(up)
else:
    if st.sidebar.button("Load sample"):
        positions = pd.read_csv((BASE_DIR / "sample_portfolio.csv").resolve())
    else:
        positions = pd.DataFrame(columns=["exchange","symbol","quantity","avg_price","sector"])

if st.sidebar.checkbox("Edit in app", value=False):
    positions = st.sidebar.data_editor(positions, num_rows="dynamic")

if positions.empty or positions["symbol"].dropna().empty:
    st.info("Upload a CSV with `symbol, quantity, [avg_price], [sector]`. Use .NS/.BO for India tickers.")
    st.stop()

# sector best-effort if missing
if "sector" not in positions.columns or positions["sector"].fillna("").eq("").any():
    st.sidebar.caption("Using your CSV sectors; unknown filled as 'Unknown'.")

period = st.sidebar.selectbox("History", ["6mo","1y","2y","5y"], index=1)

# Prices
prices = download_prices(positions["symbol"].tolist(), period=period)
if prices.empty:
    st.error("Could not fetch prices; check symbols or try again.")
    st.stop()

bench_market = infer_market(positions["symbol"].tolist())
bench = fetch_benchmark("IN" if bench_market in ("IN","MIX") and base_ccy=="INR" else "US", period=period)
bench_r = bench.pct_change().dropna()

# FX
fx = get_fx_series(period=period)
fx_latest = float(fx.ffill().iloc[-1]) if not fx.empty else None

# Valuation & weights
latest = latest_prices(prices)
values = value_from_positions(latest, positions, fx_latest, base_ccy)
w = weights(values)

# Tabs
tab_dash, tab_scen, tab_factors, tab_reb, tab_watch, tab_report = st.tabs(
    ["Dashboard","Scenario Lab","Factor Exposures","Rebalance Ideas","Watchlist","Reports"]
)

with tab_dash:
    total_value = float(values.sum(skipna=True))
    rets = daily_returns(prices)
    port_r = portfolio_series(rets, w)
    vol_d = float(port_r.std())
    idx = port_r.index.intersection(bench_r.index)
    beta = float(np.cov(port_r.loc[idx], bench_r.loc[idx])[0,1] / np.var(bench_r.loc[idx])) if len(idx)>5 and np.var(bench_r.loc[idx])>0 else 1.0
    dd = float(drawdown(port_r).min())
    hhi = float(herfindahl_hirschman_index(w))
    score = risk_score({"volatility": vol_d, "beta": beta, "max_drawdown": dd, "hhi": hhi})
    sharpe = sharpe_ratio(port_r)
    te = tracking_error(port_r, bench_r)

    a,b,c,d = st.columns([0.23,0.23,0.23,0.31])
    with a: st.metric("Portfolio Value", f"{total_value:,.2f} {base_ccy}")
    with b: st.metric("Risk Score (0–100)", score)
    with c: st.metric("Sharpe (ann.)", f"{sharpe:.2f}")
    with d: st.metric("Tracking Error (ann.)", f"{te:.2f}%")

    st.markdown("---")
    x,y = st.columns([0.5,0.5])
    with x:
        pos = positions.copy(); pos["value"] = values
        by_sector = pos.groupby(pos["sector"].replace({np.nan:"Unknown"}))["value"].sum()
        w_sector = (by_sector/by_sector.sum()).fillna(0.0)
        fig1 = visuals.donut_series(w_sector, "Exposure by Sector")
        st.pyplot(fig1, use_container_width=True)
    with y:
        corr = compute_correlation(rets)
        fig2 = visuals.heatmap_corr(corr, "Correlation Heatmap")
        st.pyplot(fig2, use_container_width=True)

    p1,p2 = st.columns([0.6,0.4])
    with p1:
        perf = pd.DataFrame({"Portfolio":(1+port_r).cumprod(),"Benchmark":(1+bench_r.reindex_like(port_r).fillna(0)).cumprod()}).dropna()
        fig3 = visuals.line_series(perf, "Performance vs Benchmark")
        st.pyplot(fig3, use_container_width=True)
    with p2:
        tbl = positions.copy()
        last_conv = []
        for s in positions["symbol"]:
            px = latest.get(s, np.nan)
            if base_ccy=="INR" and not is_india_ticker(s): px*=fx_latest
            if base_ccy=="USD" and is_india_ticker(s): px/=fx_latest if fx_latest else np.nan
            last_conv.append(px)
        tbl["last_price_base"] = last_conv
        tbl["value"] = values
        tbl["weight_%"] = (w*100).round(2)
        if "avg_price" in tbl.columns and tbl["avg_price"].notna().any():
            ap = []
            for s,avg in zip(positions["symbol"], positions.get("avg_price", [])):
                avgp = avg
                if base_ccy=="INR" and not is_india_ticker(s): avgp = (avg or np.nan) * fx_latest if fx_latest else np.nan
                if base_ccy=="USD" and is_india_ticker(s): avgp = (avg or np.nan) / fx_latest if fx_latest else np.nan
                ap.append(avgp)
            tbl["avg_price_base"] = ap
            tbl["pnl_%"] = ((tbl["last_price_base"]-tbl["avg_price_base"])/tbl["avg_price_base"]*100).round(2)
        st.dataframe(tbl, use_container_width=True)
        # CSV export
        tbl.to_csv("dhanam_holdings.csv", index=False)
        with open("dhanam_holdings.csv","rb") as f:
            st.download_button("Download holdings CSV", f, file_name="dhanam_holdings.csv")

with tab_scen:
    st.markdown("### Scenario Lab")
    pos = positions.copy(); pos["value"] = values
    by_sector = pos.groupby(pos["sector"].replace({np.nan:"Unknown"}))["value"].sum()
    w_sector = (by_sector/by_sector.sum()).fillna(0)
    c1,c2 = st.columns(2)
    with c1: scen = st.selectbox("Preset", ["Oil +10%","Rate +25 bps","Rate -25 bps","USDINR +2%"], index=0)
    with c2: mag = st.slider("Magnitude (x)", 0.5, 2.0, 1.0, 0.1)
    if scen=="USDINR +2%":
        us_weight = float(pos[~pos['symbol'].str.upper().str.endswith(('.NS','.BO'))]["value"].sum() / pos["value"].sum())
        in_weight = 1 - us_weight
        impact = (us_weight if base_ccy=="INR" else -in_weight) * 2.0 * mag
    else:
        impact = scenario_impact(w_sector, scen, magnitude=mag)
    st.metric("Estimated Portfolio Impact", f"{impact:+.2f}%")

    st.markdown("#### Custom Sector Shock")
    custom_imp = 0.0
    for sec in w_sector.index:
        val = st.slider(f"{sec}", -5.0, 5.0, 0.0, 0.1, key=f"custom_{sec}")
        custom_imp += w_sector.get(sec,0.0) * val
    st.write(f"Custom impact: **{custom_imp:+.2f}%**")

with tab_factors:
    st.markdown("### Factor Exposures")
    # Use US style proxies; for India you can swap with NSE sector ETFs later.
    factor_symbols = ["SPY","QQQ","XLF","XLE","XLK","XLV","IWM"]
    factor_prices = fetch_series_for(factor_symbols, period=period)
    rets = daily_returns(prices); port_r = portfolio_series(rets, w)
    if not factor_prices.empty:
        betas = factor_betas(port_r, factor_prices)
        if betas:
            st.dataframe(pd.DataFrame([betas]).T.rename(columns={0:"beta"}), use_container_width=True)
        else:
            st.info("Not enough data to compute betas.")
    else:
        st.info("Could not load factor data right now.")

with tab_reb:
    st.markdown("### Rebalance Ideas")
    rets = daily_returns(prices); port_r = portfolio_series(rets, w)
    contrib = variance_contributions(rets, w).sort_values(ascending=False)
    st.markdown("**Top variance contributors (positions):**")
    st.dataframe(contrib.to_frame("risk_contribution").head(10), use_container_width=True)

    # Sector contributions
    pos = positions.copy(); pos["value"] = values
    by_sector = pos.groupby(pos["sector"].replace({np.nan:"Unknown"}))["value"].sum()
    w_sector = (by_sector/by_sector.sum()).fillna(0)
    sector_map = dict(zip(positions["symbol"], positions["sector"].fillna("Unknown")))
    contrib_sector = pd.Series(0.0, index=w_sector.index)
    for sym, rc in contrib.items():
        sec = sector_map.get(sym, "Unknown"); contrib_sector[sec] = contrib_sector.get(sec,0.0) + rc
    st.markdown("**Top variance contributors (sectors):**")
    st.dataframe(contrib_sector.sort_values(ascending=False).to_frame("risk_contribution"), use_container_width=True)

    suggestions = []
    if w.max()>0.30: suggestions.append("Trim the largest position below 30% to reduce concentration risk.")
    if w_sector.max()>0.50: suggestions.append("Diversify: dominant sector >50% of portfolio.")
    if port_r.std()>bench_r.std()*1.3: suggestions.append("Volatility above benchmark: consider adding low-beta names or cash.")
    if base_ccy=="INR" and (pos['symbol'].str.upper().str.endswith(('.NS','.BO'))==False).any():
        suggestions.append("FX risk: hold some INR-hedged instruments if USD exposure is high.")
    st.markdown("#### Suggestions")
    if suggestions:
        for s in suggestions: st.write("- " + s)
    else:
        st.write("No urgent suggestions detected.")

with tab_watch:
    st.markdown("### Watchlist")
    syms = st.text_input("Enter tickers (.NS/.BO for India):", "RELIANCE.NS, TCS.NS, AAPL, MSFT")
    if st.button("Fetch Watchlist"):
        lst = [s.strip() for s in syms.split(",") if s.strip()]
        wp = download_prices(lst, period="6mo")
        if wp.empty: st.warning("No data for watchlist.")
        else:
            last = wp.ffill().iloc[-1]; chg = wp.ffill().pct_change().iloc[-1]*100
            st.dataframe(pd.DataFrame({"Last":last,"1D %":chg.round(2)}), use_container_width=True)

with tab_report:
    st.markdown("### Reports & Exports")
    # Save charts again for the PDF
    rets = daily_returns(prices); port_r = portfolio_series(rets, w)
    pos = positions.copy(); pos["value"] = values
    by_sector = pos.groupby(pos["sector"].replace({np.nan:"Unknown"}))["value"].sum()
    w_sector = (by_sector/by_sector.sum()).fillna(0.0)
    fig1 = visuals.donut_series(w_sector, "Exposure by Sector")
    corr = compute_correlation(rets)
    fig2 = visuals.heatmap_corr(corr, "Correlation Heatmap")
    perf = pd.DataFrame({"Portfolio":(1+port_r).cumprod(),"Benchmark":(1+bench_r.reindex_like(port_r).fillna(0)).cumprod()}).dropna()
    fig3 = visuals.line_series(perf, "Performance vs Benchmark")

    img1, img2, img3 = "sector.png","corr.png","perf.png"
    fig1.savefig(img1, bbox_inches="tight"); fig2.savefig(img2, bbox_inches="tight"); fig3.savefig(img3, bbox_inches="tight")
    metrics = {
        "Portfolio Value": f"{float(values.sum()):,.2f} {base_ccy}",
        "Risk Score": f"{risk_score({'volatility':float(port_r.std()),'beta':float(np.cov(port_r.loc[port_r.index.intersection(bench_r.index)], bench_r.loc[port_r.index.intersection(bench_r.index)])[0,1] / np.var(bench_r.loc[port_r.index.intersection(bench_r.index)])) if len(port_r.index.intersection(bench_r.index))>5 and np.var(bench_r.loc[port_r.index.intersection(bench_r.index)])>0 else 1.0,'max_drawdown':float(drawdown(port_r).min()),'hhi':float(herfindahl_hirschman_index(w))}):.1f}",
        "Sharpe (ann.)": f"{sharpe_ratio(port_r):.2f}",
        "Tracking Error (ann.)": f"{tracking_error(port_r, bench_r):.2f}%",
    }
    try:
        pdf_path = "dhanam_report.pdf"
        build_pdf(pdf_path, "DHANAM Risk Report", metrics, [("Exposure by Sector", img1),("Correlation Heatmap", img2),("Performance vs Benchmark", img3)])
        with open(pdf_path,"rb") as f:
            st.download_button("Download PDF Risk Report", f, file_name="dhanam_report.pdf")
    except Exception:
        st.info("PDF generation requires reportlab. If on Streamlit Cloud and install failed, remove reportlab from requirements or use the Cloud build.")

