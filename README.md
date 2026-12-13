#  Financial Research Agent

A multi-agent LangGraph pipeline that turns a company name or ticker into an analyst-style equity research brief — real financial data, categorized news, a deterministic risk/growth analysis, a Bull-vs-Bear debate synthesized by an Investment Committee, a computed confidence score, and a human approval gate before anything is saved.

It is not a single prompt. Each stage is an independent LangGraph node with its own inputs/outputs; several stages run **in parallel**, and every LLM call automatically fails over to a local model if the primary provider's quota runs out mid-run.



---

## What it does

Given a company name or ticker (`"tata consultancy"`, `AAPL`, `TCS.NS`, ...), it:

1. Resolves the input to a real, validated ticker — disambiguating between multiple candidates rather than silently guessing (a bare name search can return unrelated companies, ETFs, or same-named entities on other exchanges).
2. Fetches live financial fundamentals (`yfinance`) and categorized recent news across 5 angles — general, initiatives, layoffs, legal, and sector (`Tavily`).
3. Runs risk analysis, growth-catalyst analysis, a Bull vs. Bear debate, and a deterministic confidence score concurrently.
4. Has the debate synthesized by an Investment Committee into a numeric lean score, which is deterministically mapped to a **Favorable / Cautious / Avoid** stance in code — not chosen by the LLM directly.
5. Assembles a full markdown brief: Executive Summary, Company Profile, News Summary, Sector Context, Financial Snapshot (with a full metrics table), Risk Flags, Growth Catalysts, Confidence, the Bull/Bear transcript, and the Conclusion.
6. Pauses for **explicit human approval** before saving anything to disk.

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | **LangGraph** (`StateGraph`, parallel fan-out/fan-in, `defer=True` nodes) |
| LLM access | **LangChain** (`langchain-groq`, `langchain-ollama`, `langchain-google-genai`) |
| Primary LLM | **Groq** — `openai/gpt-oss-120b` (configurable per role) |
| Local fallback LLM | **Ollama** — `qwen2.5:3b-instruct` (automatic, no manual switching) |
| Structured output | **Pydantic** (`RiskFlags`, `GrowthCatalysts`, `CommitteeVerdict`) |
| Retry logic | **Tenacity** (custom retry-with-backoff, logged, since LangChain's built-in `.with_retry()` has no progress hook) |
| Financial data | **yfinance** |
| News search | **Tavily** (`topic="news"`, `search_depth="advanced"`) |
| Ticker search | **yfinance.Search** |
| Web UI | **Streamlit** dashboard |
| Charts | **Plotly** (candlestick + volume) |
| Config | `.env` via `python-dotenv` — every LLM role independently routable |

---

## 🏛️ Architecture

```mermaid
graph TD
    classDef agent fill:#1e40af,stroke:#60a5fa,stroke-width:2px,color:#fff
    classDef logic fill:#065f46,stroke:#34d399,stroke-width:2px,color:#fff
    classDef gate fill:#b91c1c,stroke:#f87171,stroke-width:2px,color:#fff
    classDef action fill:#4b5563,stroke:#9ca3af,stroke-width:2px,color:#fff

    fin[financials_agent<br/>yfinance]:::agent
    news[news_agent<br/>Tavily x5 categories]:::agent

    risk[risk_agent<br/>structured output]:::agent
    cata[catalysts_agent<br/>structured output]:::agent
    conf[confidence_node<br/>deterministic]:::logic

    bull_op[bull_opening]:::agent
    bear_op[bear_opening]:::agent
    bull_reb[bull_rebuttal]:::agent
    bear_reb[bear_rebuttal]:::agent
    comm[investment_committee<br/>structured output]:::agent

    writer[report_writer<br/>defer=True]:::agent

    appr_gate{human_approval_gate<br/>CLI / Streamlit}:::gate
    save[save_report]:::action
    reject[reject_report]:::action

    fin -- Valid ticker --> news
    fin -- Invalid ticker --> writer

    news --> risk
    news --> cata
    news --> conf
    news --> bull_op
    news --> bear_op

    bull_op --> bull_reb
    bear_op --> bull_reb
    bull_op --> bear_reb
    bear_op --> bear_reb

    bull_reb --> comm
    bear_reb --> comm

    risk --> writer
    cata --> writer
    conf --> writer
    comm --> writer

    writer --> appr_gate
    appr_gate -- Approved --> save
    appr_gate -- Rejected --> reject
```

`risk_agent`, `catalysts_agent`, `confidence_node`, and the whole Bull/Bear debate branch run **concurrently** off `news_agent` — none of them depend on each other. `report_writer` is registered with `defer=True` so it waits for every pending node to finish regardless of how many hops deep the debate branch is (without this, it fired as soon as the two shallow branches landed, producing reports with the Debate/Conclusion sections missing).

### Automatic LLM failover

Every LLM-calling role defaults to **Groq**. Calls are serialized within the app process to reduce token-rate contention, and temporary rate limits honor Groq's retry delay. If the primary call fails, it is attempted once on local **Ollama**. If both fail, the app reports both causes. Ollama must be installed, running, and have the configured model pulled for fallback to work.

```mermaid
graph LR
    call[LLM call] --> primary[Groq: up to 5 attempts<br/>honor retry delay]
    primary -- failed --> fallback[Ollama: local model]
    primary -- success --> result[Result]
    fallback --> result
```

If the Investment Committee or Report Writer step had to fall back, the generated report is flagged with a visible **degraded-generation notice** (both in the saved markdown and as a Streamlit banner) — the run still completes, but the reader is told to double-check the conclusion.

---

## 📁 Project structure

```
financial-research-agent/
├── graph.py                  # LangGraph wiring, CLI entrypoint, approval gate, save/reject
├── state.py                  # ResearchState TypedDict — the shared state schema
├── app.py                    # Streamlit web UI
├── requirements.txt
├── .env                      # API keys + per-role LLM routing (not committed)
├── agents/
│   ├── financials_agent.py   # yfinance fetch, ticker validation, currency handling
│   ├── news_agent.py         # Tavily search, relevance/quality filtering
│   ├── risk_agent.py         # LLM risk-flag generation (structured output)
│   ├── catalysts_agent.py    # LLM growth-catalyst generation (structured output)
│   ├── debate_agents.py      # Bull/Bear opening + rebuttal + Investment Committee
│   ├── confidence_node.py    # Deterministic confidence scoring
│   ├── report_writer.py      # Assembles the final markdown report
│   ├── ticker_resolver.py    # Company name → ticker candidate search
│   ├── llm_provider.py       # Multi-provider routing + retry + automatic failover
│   ├── prompts.py            # Centralized prompts, anti-hallucination rules
│   ├── schemas.py            # Pydantic structured-output schemas
│   ├── timing.py             # Per-node timing instrumentation
│   └── utils.py              # Currency/ratio formatting, source filtering helpers
└── reports/                  # Saved approved reports (TICKER_DATE[_N].md)
```

---

## 🤖 Role of each agent / node

| Node | Type | Role |
|---|---|---|
| `financials_agent` | Data | Fetches fundamentals via yfinance; validates the ticker exists and is market-registered; captures **two separate currencies** (trading currency vs. financial-statement currency — some cross-listed companies, e.g. an ADR, report financials in a different currency than they trade in) |
| `news_agent` | Data | Runs 5 Tavily searches per ticker (general / initiatives / layoffs / legal / sector), each with its own lookback window; filters out junk redirect URLs, low-quality content (nav menus, citation digests), and topically irrelevant results (see [Relevance filtering](#-news-relevance-filtering) below) |
| `risk_agent` | LLM (structured) | Cross-references news against financials to produce concrete risk flags; a deterministic price-vs-analyst-target flag is always appended in code |
| `catalysts_agent` | LLM (structured) | The positive-side mirror of `risk_agent` — upcoming initiatives, partnerships, favorable trends; a deterministic upside-target flag is appended when applicable |
| `confidence_node` | Deterministic | Computes a confidence score from **checkable signals only** — category coverage, unique source domains, median news age — never an LLM self-reporting a number |
| `bull_opening` / `bear_opening` | LLM | Independent opening arguments (each written without seeing the other's, matching how a real debate starts) |
| `bull_rebuttal` / `bear_rebuttal` | LLM | Each must name a specific claim the opponent made and respond to it directly — not just restate their own opening |
| `investment_committee` | LLM (structured) | Synthesizes the full debate into a **numeric lean score** (-1.0 to +1.0); the stance word (Favorable/Cautious/Avoid) is computed from that number in code, never chosen by the model directly |
| `report_writer` | LLM + deterministic | Writes 6 prose sections (Company Profile, News Summary, Sector Context, Financial Snapshot, Risk Flags, Growth Catalysts) from the LLM; the full metrics table, Confidence section, Executive Summary, degraded-generation notice, debate transcript, conclusion, disclaimer, and sources list are all assembled **in code**, not generated |
| `human_approval_gate` | Human | Shows the full draft and requires an explicit y/n before anything is saved |
| `save_report` / `reject_report` | Action | Writes the approved report to `reports/TICKER_DATE.md` (adding a suffix if necessary), or just logs the rejection reason |

---

## 🛡️ Reliability features

This project was built by repeatedly running it against real tickers and fixing what broke — every guardrail below exists because a specific, verified failure happened first.

- **Currency-aware formatting**: separate `currency` (trading) and `financial_currency` (statement) fields, so Revenue/Free Cash Flow and Market Cap/Price never get mislabeled with the wrong symbol even for cross-listed stocks.
- **Deterministic ratio/stance labeling**: debt-to-equity, liquidity ratios, FCF margin, and the final investment stance are all computed in Python from the raw numbers, not left to the LLM's own judgment (an LLM asked to label these directly was repeatedly found calling a 3% debt-to-equity "high leverage," or defaulting to "Cautious" regardless of the underlying evidence).
- **News relevance filtering**: a single unified rule (not per-case patches) — multi-word name phrases and explicit stock-ticker citations (`TICKER.NS`, `NSE:TICKER`) are always safe to match; a bare single word is only accepted if it's both distinctive (not a short acronym) and not a known-generic filler word (a small, explicit, extensible denylist). This replaced an earlier length-based heuristic that broke in both directions on real tickers.
- **Content-quality filtering**: drops search results that are real, on-topic pages but not actual prose — site navigation menus and legal-citation digest pages — so the LLM isn't asked to "summarize" content that has nothing to summarize.
- **Automatic LLM failover**: see above — a hard provider outage degrades the run instead of crashing it, and the degradation is always disclosed.
- **Human approval gate**: no report reaches disk without an explicit yes.

---

## ⚙️ Setup

### 1. Install dependencies
Python 3.11+.
```bash
pip install -r requirements.txt
```

### 2. Local model (for the automatic fallback)
```bash
ollama pull qwen2.5:3b-instruct
```

### 3. Environment variables
Create a `.env` file in the project root:

```env
# Required
TAVILY_API_KEY=your_tavily_key
GROQ_API_KEY=your_groq_key
OLLAMA_MODEL=qwen2.5:3b-instruct

# Optional (only needed if you route a role to Gemini)
GEMINI_API_KEY=your_gemini_key

# Per-role LLM routing — every role defaults to Groq with automatic
# Ollama failover; override per-role if you want something different.
REPORT_WRITER_LLM_PROVIDER=groq
REPORT_WRITER_MODEL=openai/gpt-oss-120b
RISK_AGENT_LLM_PROVIDER=groq
RISK_AGENT_MODEL=openai/gpt-oss-120b
CATALYSTS_AGENT_LLM_PROVIDER=groq
CATALYSTS_AGENT_MODEL=openai/gpt-oss-120b
BULL_AGENT_LLM_PROVIDER=groq
BULL_AGENT_MODEL=openai/gpt-oss-120b
BEAR_AGENT_LLM_PROVIDER=groq
BEAR_AGENT_MODEL=openai/gpt-oss-120b
INVESTMENT_COMMITTEE_LLM_PROVIDER=groq
INVESTMENT_COMMITTEE_MODEL=openai/gpt-oss-120b
```

### Optional: LangSmith tracing

Create a LangSmith API key, then add the following to `.env` to enable
tracing for both the CLI and Streamlit app:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=financial-research-agent
```

Run a research brief and open the project in LangSmith's Tracing view.
The LangGraph run contains node and LangChain model traces, plus a separate
**Tavily news search** span for each query (category, search parameters,
result count, duration, and any error) and an **LLM provider attempt** span
for every primary retry and fallback attempt (provider/model, phase, attempt
number, duration, and any error). An unsuccessful search is recorded as an
error even though the pipeline continues with no results for that query.
Token usage and cost depend on what the provider reports and LangSmith supports.

Tracing is disabled by default; omit the variables or set
`LANGSMITH_TRACING=false` to disable it. Enabled traces can include graph
state, ticker, financial data, article content, prompts, model responses,
and error messages, and are sent to the configured LangSmith service. Only
enable it for data you are comfortable sending there. API keys are not added
to the custom span inputs. LangSmith tracing records execution; it does not
evaluate the accuracy of the report.

---

## 🚀 Running it

### Streamlit web UI (recommended)
```bash
streamlit run app.py
```
Enter a Yahoo Finance ticker such as `AAPL` or `TCS.NS` and select **Load market data** to see the latest available daily close and chart. Select **Generate research brief** to run the LangGraph workflow. The dashboard includes confidence and timing breakdowns, degraded-generation warnings, past reports, and an approval flow. Price history depends on a working connection to Yahoo Finance and may be delayed; if loading fails, check the ticker and exchange suffix and retry.

### CLI
```bash
python graph.py
```
Prompts for a company name or ticker, resolves/disambiguates it, runs the full pipeline, and asks for a `y`/`n` approval in the terminal before saving to `reports/`.

---

## 📖 Codebase reading guide

1. **`state.py`** — the shared state schema every node reads/writes.
2. **`graph.py`** → `_add_parallel_nodes()` — exactly how nodes fan out and fan back in.
3. **`agents/schemas.py`** + **`agents/prompts.py`** — the structured-output contracts and the instructions (including anti-hallucination rules) every LLM call receives.
4. **`agents/financials_agent.py`** + **`agents/news_agent.py`** — the data-gathering layer (no LLM reasoning here).
5. **`agents/risk_agent.py`**, **`agents/catalysts_agent.py`**, **`agents/debate_agents.py`** — the LLM reasoning nodes.
6. **`agents/confidence_node.py`** — deterministic scoring.
7. **`agents/llm_provider.py`** — provider routing, retry, and the automatic failover wrapper.
8. **`agents/report_writer.py`** — final assembly; look at how much is built in code vs. asked of the LLM.
9. **`app.py`** — the Streamlit frontend.

For the full development history — every bug found, how it was verified, and what was fixed — see **[PROJECT_REPORT.md](PROJECT_REPORT.md)**.

---

## ⚠️ Known limitations

- **Provider quotas** can slow or interrupt runs. Limits depend on your Groq account and model; local fallback output quality can also be weaker or malformed.
- **Limited automated coverage** — run `python -m unittest discover -s tests -v` for regression checks. Live provider integrations still require manual verification.
- **Single-user by design** — API keys live in a local `.env`; this isn't set up for multi-tenant or public deployment as-is.

## 🗺️ Possible next steps

Executive Summary, Growth Catalysts, and per-field currency handling started as ideas in this list and are now shipped. Still open: peer/competitor comparison, persistent "what changed since last report" tracking, embedded chart images in the saved markdown, and a bounded agentic re-search loop for thin news categories.

---

*This project is for educational and research purposes only. The AI-generated reports, risk flags, growth catalysts, and investment committee conclusions do not constitute financial advice. Always conduct your own due diligence before making investment decisions.*
