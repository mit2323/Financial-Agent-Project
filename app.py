import os
import re
import time
import streamlit as st

from agents.dashboard_visuals import category_chart, filter_history, price_chart
from agents.market_data import load_price_history
from agents.timing import format_timing_summary
from agents.utils import currency_symbol, format_money
from state import merge_stream_update

REPORTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")

st.set_page_config(page_title="Aperture | Equity Research", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');
.stApp { background: #f5f7f7; color: #172f32; font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #102b2e; }
[data-testid="stSidebar"] * { color: #e8f2ee; }
[data-testid="stSidebar"] input { color: #152f32; background: white; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #b3c8c1; }
.block-container { max-width: 1440px; padding-top: 2.3rem; padding-bottom: 4rem; }
h1, h2, h3 { color: #173437; letter-spacing: -0.025em; }
h1 { font-family: 'DM Serif Display', Georgia, serif; font-weight: 400; }
.eyebrow { color: #3b7f71; font-size: .72rem; letter-spacing: .16em; font-weight: 700; text-transform: uppercase; margin-bottom: .35rem; }
.hero-sub { color: #667b79; font-size: 1rem; margin-top: -.4rem; }
.rule { border-top: 1px solid #d9e3df; margin: 1.4rem 0; }
[data-testid="stMetric"] { background: white; border: 1px solid #e3ebe7; border-radius: 12px; padding: 1.1rem 1.2rem; box-shadow: 0 4px 18px rgba(23,52,55,.035); }
[data-testid="stMetricLabel"] { color: #718581; font-size: .82rem; }
[data-testid="stMetricValue"] { color: #173437; font-size: 1.55rem; font-weight: 600; }
.stButton > button[kind="primary"] { background: #147861; color: white; border: 0; border-radius: 8px; font-weight: 600; }
.stButton > button { border-radius: 8px; }
[data-testid="stTabs"] [role="tablist"] { gap: 1.5rem; border-bottom: 1px solid #dbe5e1; }
[data-testid="stTabs"] [role="tab"] { font-weight: 600; color: #6f827e; padding: .75rem .1rem; }
[data-testid="stTabs"] [aria-selected="true"] { color: #147861; }
.empty-card { background: white; border: 1px solid #e0eae5; border-radius: 16px; padding: 2rem 2.3rem; margin: 1rem 0; }
.empty-title { font-family: 'DM Serif Display', Georgia, serif; font-size: 1.65rem; color: #173437; margin: .25rem 0; }
.empty-copy { color: #718581; line-height: 1.7; max-width: 44rem; }
.small-label { font-size: .75rem; font-weight: 700; letter-spacing: .12em; color: #6b827c; text-transform: uppercase; }
.stApp { background: #f3f6f4; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#112f32 0%,#0b2023 100%); }
[data-testid="stSidebar"] [data-testid="stForm"] { border: 1px solid #42615e; background: rgba(255,255,255,.035); border-radius: 14px; }
.hero { position:relative; overflow:hidden; background:linear-gradient(115deg,#123c3c 0%,#17524a 55%,#287b67 100%); border-radius:20px; padding:2.4rem 2.7rem; min-height:205px; box-shadow:0 16px 35px rgba(25,77,65,.14); }
.hero:after { content:""; position:absolute; width:330px; height:330px; border:1px solid rgba(208,248,228,.17); border-radius:50%; right:-35px; top:-120px; box-shadow:0 0 0 36px rgba(199,243,224,.045),0 0 0 76px rgba(199,243,224,.035),0 0 0 118px rgba(199,243,224,.025); }
.hero-kicker { color:#afe5d2; font-size:.7rem; letter-spacing:.18em; font-weight:700; text-transform:uppercase; }
.hero-title { color:#fff; font-family:'DM Serif Display',Georgia,serif; font-size:clamp(2rem,3vw,3rem); line-height:1.08; margin:.65rem 0; position:relative; z-index:1; }
.hero-copy { color:#c7e2d8; max-width:570px; font-size:.95rem; line-height:1.6; position:relative; z-index:1; }
.hero-tag { display:inline-block; margin-top:.8rem; color:#d8f6e7; font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; }
.empty-card { background:linear-gradient(130deg,#ffffff 65%,#e9f4ed); border:1px solid #e2ebe5; border-radius:18px; padding:2.2rem 2.5rem; }
.step-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:1.5rem; }
.step { background:#f7faf8; border:1px solid #e7eeea; border-radius:12px; padding:1rem; color:#53716a; font-size:.82rem; }
.step b { color:#1a4d43; display:block; padding-bottom:.35rem; }
@media (max-width:700px) { .hero { padding:1.8rem; } .step-grid { grid-template-columns:1fr; } }
[data-testid="stMetric"] { min-height:110px; border-radius:14px; border:1px solid #e0e9e3; box-shadow:0 6px 22px rgba(24,68,55,.04); }
[data-testid="stMetricLabel"] { text-transform:uppercase; font-size:.68rem; letter-spacing:.10em; font-weight:700; }
[data-testid="stMetricValue"] { font-size:1.6rem; letter-spacing:-.04em; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; }
[data-testid="stPlotlyChart"] { border-radius:12px; }
</style>
""", unsafe_allow_html=True)

for key, default in {
    "market_symbol": None, "market_history": None, "market_error": None,
    "research_state": None, "decision": None, "viewing_report": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _parse_stance(text):
    match = re.search(r"\*\*Stance:\s*(Favorable|Cautious|Avoid)\*\*\s*\(lean score:\s*([+-]?\d+\.\d+)\)", text or "")
    return (match.group(1), float(match.group(2))) if match else ("Pending", None)


with st.sidebar:
    st.markdown("### ◈ APERTURE")
    st.caption("EQUITY RESEARCH WORKSPACE")
    st.markdown("---")
    st.markdown("**Start with a symbol**")
    st.caption("Use the Yahoo Finance symbol and exchange suffix where needed.")
    with st.form("market_form"):
        symbol_input = st.text_input("Ticker symbol", value="AAPL", placeholder="e.g. AAPL or TCS.NS")
        load_clicked = st.form_submit_button("Load market data", type="primary", width="stretch")
    st.caption("US: AAPL, MSFT · India: TCS.NS, RELIANCE.NS")
    st.markdown("---")
    st.markdown("**Research library**")
    if os.path.isdir(REPORTS_DIR):
        reports = sorted((n for n in os.listdir(REPORTS_DIR) if n.endswith(".md")), reverse=True)
    else:
        reports = []
    if reports:
        for name in reports[:20]:
            if st.button(name, key="saved_" + name, width="stretch"):
                st.session_state.viewing_report = name
    else:
        st.caption("Approved reports will appear here.")
    st.markdown("---")
    st.caption("RESEARCH ONLY  ·  NOT INVESTMENT ADVICE")

if load_clicked:
    symbol = symbol_input.strip().upper()
    st.session_state.market_symbol = symbol
    st.session_state.market_history = None
    st.session_state.market_error = None
    st.session_state.viewing_report = None
    try:
        with st.spinner(f"Loading market data for {symbol}..."):
            st.session_state.market_history = load_price_history(symbol)
    except Exception as exc:
        st.session_state.market_error = str(exc)

st.markdown('''<div class="hero"><div class="hero-kicker">◈ &nbsp; Aperture research terminal</div>
<div class="hero-title">See the full picture.</div>
<div class="hero-copy">From market movements to investment debate, bring the signals that matter into focus.</div>
<div class="hero-tag">Financial data &nbsp; / &nbsp; News intelligence &nbsp; / &nbsp; AI research</div></div>''', unsafe_allow_html=True)
st.write("")

if st.session_state.viewing_report:
    name = st.session_state.viewing_report
    if st.button("← Back to workspace"):
        st.session_state.viewing_report = None
        st.rerun()
    st.subheader("Research library")
    st.caption(name)
    path = os.path.join(REPORTS_DIR, name)
    try:
        with open(path, encoding="utf-8") as report_file:
            content = report_file.read()
        st.markdown(content)
        st.download_button("Download report", content, file_name=name, mime="text/markdown")
    except OSError:
        st.error("This report is no longer available.")
else:
    symbol = st.session_state.market_symbol
    history = st.session_state.market_history
    state = st.session_state.research_state
    if st.session_state.market_error:
        st.error(st.session_state.market_error)
        st.info("Check the symbol and connection, then use **Load market data** to retry. Yahoo Finance may also temporarily rate-limit requests.")
    if history is None:
        st.markdown('''<div class="empty-card"><div class="small-label">Your research workspace</div><div class="empty-title">From symbol to insight.</div><p class="empty-copy">Start with a ticker in the sidebar. Explore the market, then bring the evidence together in a research brief.</p><div class="step-grid"><div class="step"><b>01 &nbsp; Explore</b>Load a company’s price history and see the bigger picture.</div><div class="step"><b>02 &nbsp; Investigate</b>Bring financials and current news into one workflow.</div><div class="step"><b>03 &nbsp; Decide</b>Review the debate, assess the evidence, and save a brief.</div></div></div>''', unsafe_allow_html=True)
        st.caption("Market data is provided by Yahoo Finance and may be delayed.")
    else:
        matching_state = state if state and state.get("ticker") == symbol and state.get("ticker_valid") else None
        financials = (matching_state or {}).get("financial_data", {})
        profile = (matching_state or {}).get("company_profile", {})
        currency = financials.get("currency")
        close = history["Close"].dropna()
        latest = float(close.iloc[-1])
        previous = float(close.iloc[-2]) if len(close) > 1 else None
        date_label = close.index[-1].strftime("%d %b %Y")
        title_col, action_col = st.columns([3, 1])
        with title_col:
            st.markdown('<div class="eyebrow">Market overview</div>', unsafe_allow_html=True)
            st.subheader(f"{profile.get('name', symbol)}  ·  {symbol}")
            st.caption(f"Last available daily close: {date_label}  ·  Yahoo Finance  ·  Prices may be delayed")
        with action_col:
            st.write("")
            run = st.button("Generate research brief →", type="primary", width="stretch")
        delta = f"{(latest / previous - 1) * 100:+.2f}% vs prior close" if previous else None
        a, b, c, d = st.columns(4)
        a.metric("LAST CLOSE", format_money(latest, currency) if currency else f"{latest:,.2f}", delta=delta)
        b.metric("MARKET CAP", format_money(financials.get("market_cap"), currency) if matching_state else "—")
        pe = financials.get("trailing_pe")
        c.metric("TRAILING P/E", f"{pe:.2f}×" if pe is not None else "—")
        stance, lean = _parse_stance((matching_state or {}).get("committee_conclusion"))
        d.metric("COMMITTEE STANCE", stance if matching_state else "—")
        if not currency:
            st.caption("Price is shown in the instrument’s trading currency; currency and company fundamentals appear after research completes.")
        st.write("")
        chart_col, insights_col = st.columns([3.2, 1], gap="medium")
        with chart_col:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">Price action</div>', unsafe_allow_html=True)
                st.subheader("Market performance")
                st.caption("Adjusted daily close and trading volume")
                period_col, type_col = st.columns([2, 1])
                with period_col:
                    period = st.radio("Time period", ["1M", "3M", "6M", "1Y"], index=3, horizontal=True, label_visibility="collapsed")
                with type_col:
                    chart_style = st.selectbox("Chart type", ["Area", "Candles"], label_visibility="collapsed")
                chart_history = filter_history(history, period)
                st.plotly_chart(price_chart(chart_history, currency, chart_style), width="stretch", config={"displayModeBar": False})
        with insights_col:
            with st.container(border=True):
                st.markdown('<div class="eyebrow">At a glance</div>', unsafe_allow_html=True)
                st.subheader("Market snapshot")
                st.caption("Based on the loaded daily history")
                lows, highs = history["Low"].dropna(), history["High"].dropna()
                low = float(lows.min()) if not lows.empty else None
                high = float(highs.max()) if not highs.empty else None
                display_price = lambda value: format_money(value, currency) if currency else f"{value:,.2f}"
                st.metric("Period high", display_price(high) if high is not None else "—")
                st.metric("Period low", display_price(low) if low is not None else "—")
                if high is not None and low is not None and high > low:
                    st.caption("Latest close in the loaded range")
                    st.progress(max(0.0, min(1.0, (latest - low) / (high - low))))
                if "Volume" in history and not history["Volume"].dropna().empty:
                    st.caption(f"Most recent reported volume: {history['Volume'].dropna().iloc[-1]:,.0f}")
                st.caption("High and low use the available adjusted daily history, up to one year.")

        if run:
            st.session_state.viewing_report = None
            try:
                # Lazy import lets market data remain usable if research configuration is missing.
                from graph import build_research_graph
                pipeline = build_research_graph()
                result = {"ticker": symbol}
                started = time.perf_counter()
                with st.status("Research in progress", expanded=True) as status:
                    st.write("Gathering financials and news, then evaluating the evidence.")
                    for update in pipeline.stream(result):
                        for node_name, output in update.items():
                            merge_stream_update(result, output or {})
                            status.write(f"✓ {node_name.replace('_', ' ').title()}")
                    status.update(label="Research complete", state="complete", expanded=False)
                result["_wall_clock_seconds"] = time.perf_counter() - started
                st.session_state.research_state = result
                st.session_state.decision = None
                st.rerun()
            except Exception as exc:
                st.error(f"Research could not be completed: {type(exc).__name__}: {exc}")
                st.caption("Check your API keys and provider availability, then try again. Market data remains available above.")

        state = st.session_state.research_state
        if state and state.get("ticker") == symbol and not state.get("ticker_valid"):
            st.error(state.get("draft_report", "The ticker could not be validated."))
        elif matching_state:
            st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">Research desk</div>', unsafe_allow_html=True)
            st.subheader("The investment brief")
            if any(matching_state.get("used_fallback_nodes", {}).get(n) for n in ("investment_committee", "report_writer")):
                st.warning("The committee or report writer used the local fallback model. Review the conclusion and key claims carefully.")
            tab1, tab2, tab3 = st.tabs(["Research report", "Evidence & confidence", "Run details"])
            with tab1:
                st.markdown(matching_state.get("draft_report", ""))
            with tab2:
                breakdown = matching_state.get("confidence_breakdown", {})
                cols = st.columns(3)
                score = matching_state.get("confidence_score")
                cols[0].metric("CONFIDENCE", f"{score:.2f}" if score is not None else "—")
                cols[1].metric("CATEGORIES", str(breakdown.get("categories_covered", "—")))
                cols[2].metric("SOURCE DOMAINS", str(breakdown.get("unique_domains", "—")))
                st.caption("Confidence reflects news coverage, source diversity and freshness; it is not a prediction of investment performance.")
                with st.container(border=True):
                    st.markdown("#### News coverage by category")
                    st.caption("Number of retrieved sources in each category")
                    st.plotly_chart(category_chart(matching_state.get("news_findings", []), matching_state.get("sector_news_findings", [])), width="stretch", config={"displayModeBar": False})
                with st.expander("View confidence details"):
                    st.json(breakdown)
            with tab3:
                st.caption("Execution timings may overlap because research branches run in parallel.")
                st.text(format_timing_summary(matching_state.get("node_timings", {})))
                st.caption(f"Elapsed time: {matching_state.get('_wall_clock_seconds', 0):.1f} seconds")
            st.markdown("### Review & save")
            st.caption("Review the brief before saving it to your research library.")
            if st.session_state.decision == "approved":
                st.success("Report approved and saved.")
                path = matching_state.get("saved_report_path", "")
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as saved:
                        st.download_button("Download report (.md)", saved.read(), file_name=os.path.basename(path), mime="text/markdown")
            elif st.session_state.decision == "rejected":
                st.warning("Report rejected. It was not saved.")
            else:
                note = st.text_input("Rejection note (optional)")
                approve, reject, _ = st.columns([1, 1, 3])
                if approve.button("Approve & save", type="primary", width="stretch"):
                    try:
                        from graph import save_report
                        matching_state.update(save_report(matching_state))
                        st.session_state.decision = "approved"
                        st.rerun()
                    except OSError as exc:
                        st.error(f"Could not save the report: {exc}")
                if reject.button("Reject", width="stretch"):
                    from graph import reject_report
                    reject_report({**matching_state, "approval_notes": note})
                    st.session_state.decision = "rejected"
                    st.rerun()
        else:
            st.info("Your market view is ready. Generate a research brief to see financials, news, risks and the bull–bear debate.")
