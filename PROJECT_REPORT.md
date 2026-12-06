# Financial Research Agent — Project Report

## What this project does

Given a company name or ticker, the system produces an analyst-style
research brief: an executive summary, company profile, categorized
recent news, sector context, a full financial metrics table, LLM-derived
risk flags, LLM-derived growth catalysts, a Bull-vs-Bear debate
synthesized by an Investment Committee into a final stance, a
deterministic confidence score, and a list of every source used — then
asks a human to approve before saving it to `reports/TICKER_DATE.md`.

It is a LangGraph multi-agent pipeline, not a single prompt: each stage
is a separate node with its own inputs/outputs, wired into a graph that
runs several stages in parallel, with automatic failover to a local LLM
if the primary hosted provider's quota is exhausted mid-run.

## Architecture

```
financials_agent (yfinance)
        │
    news_agent (Tavily: general / initiatives / layoffs / legal / sector)
        │
        ├── risk_agent ─────────────────┐
        ├── catalysts_agent             │
        ├── confidence_node             │
        └── bull_opening ─┬─ bull_rebuttal ─┐
            bear_opening ─┴─ bear_rebuttal ─┴── investment_committee ─┘
                                                         │
                                                  report_writer (defer=True)
                                                         │
                                            human_approval_gate (CLI / Streamlit)
                                                         │
                                              save_report  or  reject_report
```

`risk_agent`, `catalysts_agent`, `confidence_node`, and the whole
Bull/Bear debate branch run concurrently (independent of each other);
`report_writer` is a deferred fan-in node that waits for all four
regardless of how many hops deep each branch is.

Every LLM call in every node above is wrapped in: (1) logged
retry-with-backoff against the primary provider (Groq), then (2)
automatic one-shot failover to local Ollama if all retries are
exhausted. See "Automatic LLM failover" below.

### Files

| File | Role |
|---|---|
| `graph.py` | Graph construction (CLI + Streamlit variants), human approval gate, save/reject, ticker disambiguation |
| `state.py` | Shared `TypedDict` state schema, incl. `Annotated[..., operator.or_]` reducers for parallel-safe timing/fallback-flag merges |
| `agents/financials_agent.py` | yfinance fetch, ticker validation, dual-currency capture (trading vs. financial-statement currency) |
| `agents/news_agent.py` | Tavily search across 5 categories, per-category recency windows, junk-URL/low-quality-content/relevance filtering |
| `agents/risk_agent.py` | LLM risk-flag generation (structured output) + deterministic price-vs-target flag |
| `agents/catalysts_agent.py` | LLM growth-catalyst generation (structured output) + deterministic upside-target flag |
| `agents/debate_agents.py` | Bull/Bear opening + rebuttal + Investment Committee (5 nodes, parallelized) |
| `agents/confidence_node.py` | Deterministic confidence score (category coverage + domain diversity + median news age) |
| `agents/report_writer.py` | Assembles the final markdown; Executive Summary, full metrics table, Confidence section, debate transcript, conclusion, disclaimer, sources, and the degraded-generation notice are all built in code, not via LLM |
| `agents/llm_provider.py` | Multi-provider routing (Ollama/Groq/Gemini) via `.env`, logged retry-with-backoff, automatic Groq→Ollama failover |
| `agents/prompts.py` | Centralized prompts: anti-hallucination rules, ratio-interpretation guide, debate style guide |
| `agents/schemas.py` | Pydantic `RiskFlags`, `GrowthCatalysts`, `CommitteeVerdict` for structured LLM output |
| `agents/ticker_resolver.py` | Company-name → ticker candidate search (yfinance.Search), used by both the CLI prompt and the Streamlit live-typeahead searchbox |
| `agents/timing.py` | Per-node timing decorator + grouped summary; also resets/reads the per-node fallback-usage flag |
| `agents/utils.py` | Currency formatting (dual-currency aware), ratio labeling, stance derivation, source formatting/filtering helpers |
| `app.py` | Streamlit UI: live ticker search, candlestick+volume chart, confidence/stance badges, degraded-generation banner, clickable past-report history, approval buttons |

## Build phases completed (vs. original spec)

- **Phase 0** (plumbing) → done
- **Phase 1** (real data, no LLM) → done
- **Phase 2** (LLM reasoning: Risk Agent + Report Writer) → done
- **Phase 3** (real confidence scoring) → done
- **Phase 4** (human approval + save) → done — original v1 milestone
- **Beyond spec**: Streamlit UI with interactive candlestick/volume chart and live ticker typeahead; Bull/Bear debate + Investment Committee with parallel graph execution; Pydantic structured output throughout; per-node timing instrumentation; multi-provider LLM routing with logged retries; **automatic Groq→Ollama failover**; a Growth Catalysts agent (the positive mirror of Risk Flags); an Executive Summary and a deterministic Confidence section built entirely in code; a unified, single-rule news-relevance filter; content-quality (nav-menu/citation-digest) filtering; dual-currency handling for cross-listed stocks; frontend polish (stance badge, degraded-generation warning, clickable report history, graceful error handling)

## Bugs found and fixed during development

Roughly chronological. Every entry was found by actually running the
pipeline against real tickers and reading the output critically, then
verified against live data (yfinance/Tavily calls) before being called a
bug — not fixed on suspicion alone.

| # | Bug | Fix |
|---|---|---|
| 1 | Dividend yield showed 32%/93% instead of 0.32%/0.93% (yfinance returns it pre-multiplied, not a 0-1 fraction) | Dedicated `pct_already()` formatter |
| 2 | Fabricated historical figures ("margin declined from X% last year") — no prior-year data exists in the fetched snapshot | Explicit anti-hallucination rule forbidding invented historical comparisons |
| 3 | Ratio-direction errors (e.g. current ratio 1.07 called "below 1.0") on local Ollama | Risk Agent moved to Groq + `RATIO_INTERPRETATION_GUIDE` added to all relevant prompts |
| 4 | Report missing required `## Confidence` section entirely | Missing-section safety net: detects gaps, makes a targeted follow-up call (later replaced — see #20) |
| 5 | `UnicodeEncodeError` crash on Windows console from LLM-generated smart punctuation | Forced UTF-8 stdout |
| 6 | Report missing `## Bull vs Bear Debate` / `## Conclusion` after parallelizing the graph — `report_writer` fired before the deeper debate branch finished | `defer=True` on `report_writer`'s node registration |
| 7 | Fabricated "16% workforce reduction" for AMZN despite the Layoffs news category returning **zero** results | Explicit rule: empty category ≠ license to invent a figure |
| 8 | `RunnableRetry` (from `.with_retry()`) doesn't expose `.with_structured_output()` | Apply structured output before wrapping in the retry layer |
| 9 | `.with_retry()` has no hook to log an in-progress retry — a 30s+ delay looked like unexplained slowness | Replaced with a custom `tenacity`-based wrapper with a `before_sleep` logging callback |
| 10 | ITC.NS market cap shown as "$764.88B" (should be ₹) — currency assumed USD unconditionally | Capture yfinance's `currency` field, route all money formatting through `currency_symbol()`/`format_money()` |
| 11 | "ITC" news search returned US International Trade Commission and Indian GST "Input Tax Credit" fraud cases — acronym collision | `_is_relevant()` filter requiring the full company name (later generalized — see #17) |
| 12 | Debt-to-equity of 3.29% (ITC, genuinely conservative) labeled "high leverage" — model read the raw percentage as if it were a multiple | Deterministic `_debt_to_equity_label()` bands computed in code, not judged by the LLM |
| 13 | Investment Committee concluded "Cautious" on **every single ticker tested (8/8)** regardless of underlying evidence — a default-hedge pattern, not a genuine judgment | `CommitteeVerdict.lean_score` (a number, not a word) + `stance_from_lean()` computing the label deterministically |
| 14 | Streamlit crash: `use_container_width` deprecated in the installed Streamlit version | Migrated all 3 occurrences to `width="stretch"` |
| 15 | Bajaj Finserv ticker resolution: user picked a mutual-fund/ETF product (`BANKBETF.BO`) from the candidate list instead of the actual operating company, because `BAJAJFINSV.NS` never appeared in the top-5 search results for a bare "bajaj" query | Documented as a resolver-ranking limitation for conglomerate/group names; the news vs. financials mismatch this caused (real operating-company news paired with an empty-fundamentals fund) was the clearest symptom |
| 16 | HCLTECH.NS Financial Snapshot showed "Revenue: ₹14.77B" next to "Market Cap: ₹3.67T" — a physically implausible ratio | Root-caused via live yfinance check: `currency` (INR, trading) and `financialCurrency` (USD, statements) are separate fields; `financial_currency` now captured and used specifically for Revenue/Free Cash Flow |
| 17 | News relevance filter broke in **both directions** on real tickers: rejected a genuine ONGC.NS article that said "(ONGC.NS)" instead of ONGC's full legal name (short-name branch too strict); accepted a completely unrelated Gautam Adani article for "Indian Oil Corporation Limited" because its lead contained the generic word "Indian" (long-name branch too loose) | Replaced the length-based branching with one unified rule: multi-word name phrases and explicit stock-ticker citations (`TICKER.NS`, `NSE:TICKER`) are always safe; a bare single word is only accepted if it's both non-acronym-length and not in a small, explicit denylist of generic filler words |
| 18 | News Summary/Sector Context read as thin/generic for several tickers — traced to genuine page content, not model laziness: a legal-citation digest page (`livelawbiz.com`) with zero real case description, and a stock-ticker navigation sidebar (`scanx.trade`) with zero article text | `_is_low_quality_content()` — detects nav-menu (many short lines) and citation-digest (repeated "X v. Y, `<year>`" pattern) signatures on the lead, drops them before they reach the LLM |
| 19 | The same content-quality filter then produced a false positive: a genuine TCS press release (Euroclear partnership) has real substantive prose up front followed by a multi-region press-contact directory, which tipped the whole-content short-line ratio past the threshold | Restricted the check to the lead (~500 chars) instead of the whole content, matching the same lead-only pattern already used for relevance |
| 20 | Confidence section text was hallucinated: the LLM labeled "Unique Domains: 4" with fabricated domain names actually lifted from the Company Profile's business segments | Confidence section removed from the LLM's prompt entirely; built deterministically in code from the raw score/breakdown dict, same pattern as the financials table |
| 21 | Debate rebuttals mostly restated their own opening near-verbatim instead of engaging the opponent's specific point | Rebuttal prompt now requires naming one specific opposing claim before responding to it |
| 22 | Whole-pipeline crash (unhandled `RateLimitError`) when Groq's daily token cap was hit — all upstream work (financials, news, risk, catalysts) was discarded even though it had already succeeded | `_FailoverRunnable` in `llm_provider.py`: on retry exhaustion, the exact same call is retried once on local Ollama instead of raising |
| 23 | Gemini failover attempt failed with `google_api_key=None` | `.env` stores the key as `GEMINI_API_KEY`; code was reading `GOOGLE_API_KEY` — fixed to match |
| 24 | `— None` literal shown as a source's date when `published_date` was present but `None` (not missing) | `.get(key, default)` only substitutes on a missing key, not a `None` value — fixed to `.get(key) or default` in both call sites |
| 25 | Redirect/wrapper links (`google.com/goto?url=...`) cluttering the Sources section with zero article content | `_is_junk_url()` drops known redirect-URL patterns before they enter the pipeline |
| 26 | Ollama-fallback report body contained a garbled duplicate preamble (ad-hoc headers, a meta-comment about its own output) before the real six required sections, tripling some Growth Catalyst items | Documented as an inherent local-model instruction-following limitation; degraded-generation notice (see below) makes this visible rather than silently shipping a broken document |
| 27 | Ollama-fallback debate rebuttal replayed the entire prior transcript verbatim with mislabeled nested speaker tags, instead of writing a new rebuttal | Same — flagged via the degraded-generation notice; deterministic post-processing for this specific signature identified as a next step, not yet implemented |
| 28 | Investment Committee's `reasoning` field cut off mid-sentence twice on the Ollama fallback | Investigated directly (`num_ctx`/`num_predict` overrides tested against realistically-sized prompts) — could not reproduce deterministically, so not a simple context-window fix; left as a known local-model quality limitation |
| 29 | Streamlit's Trailing P/E tile showed the literal string **"None"** whenever yfinance had no value | Same `.get(key, default)` vs `.get(key) or default` bug as #24, fixed at this call site too |
| 30 | Streamlit's "Past Reports" sidebar showed only 1 of 8 actually-saved reports | `REPORTS_DIR = "reports"` is a relative path — the Streamlit launch config starts the process from a different working directory than the CLI, so it silently resolved to a different, stale folder. Fixed by anchoring `REPORTS_DIR` to each file's own location (`os.path.dirname(os.path.abspath(__file__))`) in both `app.py` and `graph.py` |

## Known / open issues (not yet fixed)

- **Local-fallback output quality**: when Groq's quota is exhausted and a role fails over to Ollama (`qwen2.5:3b-instruct`), the debate and conclusion can be genuinely malformed — duplicated transcript content, mislabeled speaker tags, mid-sentence truncation — not just "lower quality" prose. The degraded-generation notice makes this visible, but doesn't fix it. Deterministic post-processing (detect transcript-duplication, detect missing terminal punctuation) is the identified next step, not yet built.
- **Groq free-tier quota (100K tokens/day)** is easily exhausted under single-user same-day testing, which is what triggers the above. Mitigated (retried, then failed over) but not eliminated.
- **No automated test suite.** Every fix in this report was verified by hand against live runs. There is nothing to automatically catch a regression if this code is touched again later.
- **Ticker-resolver ranking**: for conglomerate/group company names spanning many separately-listed entities (e.g. "Bajaj"), the most likely-intended operating company can fail to appear in the default top-5 search results at all — a different failure mode from picking the wrong top result, and not yet addressed.
- **No peer/competitor comparison, no persistent cross-session "what changed since last report" tracking, no embedded chart images in the saved markdown** — all discussed and deliberately deferred as v2 scope, not oversights.

## Model routing

| Role | Primary | Automatic fallback | Why |
|---|---|---|---|
| Financials / News / Confidence | — (no LLM) | — | Deterministic / API-only |
| Risk Agent | Groq `llama-3.3-70b-versatile` | Ollama `qwen2.5:3b-instruct` | Local model repeatedly misjudged ratio direction/magnitude |
| Growth Catalysts Agent | Groq `llama-3.3-70b-versatile` | Ollama `qwen2.5:3b-instruct` | Mirrors Risk Agent |
| Bull / Bear / Investment Committee | Groq `llama-3.3-70b-versatile` | Ollama `qwen2.5:3b-instruct` | Same quota-driven default; debate quality most affected by fallback |
| Report Writer | Groq `llama-3.3-70b-versatile` | Ollama `qwen2.5:3b-instruct` | Same |

Every LLM call is wrapped in logged retry-with-backoff (5 attempts,
2-20s exponential jitter) against the primary provider; on exhaustion,
`_FailoverRunnable` retries the identical call once against Ollama
before giving up. A per-node flag records whether fallback was used
(`state["used_fallback_nodes"]`), surfaced as a visible warning in both
the saved report and the Streamlit UI.

## Accuracy, groundedness, and hallucination findings

Based on manual review of test runs across ~20 tickers (AAPL, MSFT,
NVDA, AMZN, GOOGL, TSLA, ITC, TCS, Bajaj Finserv, HCLTECH, Adani
Enterprises, Samsung, HUL, ONGC, IOC, Sony, and others) over the course
of development — not a formal benchmark.

**Groundedness:**
- Legal/lawsuit citations checked against the Sources list were
  consistently real and correctly attributed on Groq — no fabricated
  case names or settlement figures found in any Groq-generated run
  reviewed.
- Confirmed numeric hallucinations occurred only on local Ollama, either
  as the (then-manual) primary choice early on, or later as the
  automatic fallback — never on Groq once the anti-hallucination rules
  and ratio-interpretation guide were in place.
- One confirmed hallucination *did* occur on Groq: a fabricated "16%
  workforce reduction" for Amazon despite the Layoffs category returning
  zero results — fixed via an explicit rule (#7 above) and not
  reproduced since.

**Ratio-direction correctness:**
- Multiple confirmed direction errors on local Ollama early in
  development (current ratio, debt-to-equity).
- Zero direction errors found on Groq since the ratio-interpretation
  guide was added. A related **magnitude-labeling** bug (debt-to-equity
  of 3.29% called "high leverage") was found and fixed by moving the
  label computation into code entirely (#12).
- One confirmed **factual-direction error on the Ollama fallback**: the
  Bear called a forward P/E of 3.44 a "high valuation" (a P/E of 3.44 is
  extremely low/cheap) — verified the underlying number was genuine
  yfinance data, not a bug; the misinterpretation was the fallback
  model's, not the pipeline's.

**Confidence score behavior** (deterministic, not self-reported):
observed range 0.38-0.95 across test runs. Low scores were consistently
explainable after inspection — e.g. a 0.38 score for TCS was traced
directly to the content-quality filter (before its lead-only fix, #19)
over-dropping genuine press releases and leaving 2 of 5 categories
empty — not an unexplained scoring anomaly.

**Deterministic-by-design guarantees** (not subject to LLM error): the
analyst-target-vs-current-price comparison, all ratio/currency
formatting, the stance derivation, the Confidence section, the
Executive Summary, the Sources list, and the disclaimer are all computed
or assembled in Python, specifically to eliminate entire classes of
hallucination/formatting bugs found above.

## Is this ready for deployment?

**As a personal/single-user tool: yes.** The core pipeline uses real
data throughout (no mocked responses), essentially every reliability bug
found during development was independently verified against live data
and fixed rather than patched on guesswork, and the retry/failover
system has survived real Groq quota exhaustion multiple times without
crashing. Known limitations are surfaced to the user (N/A data reported
honestly, degraded-generation notice shown explicitly) rather than
hidden.

**As a public/multi-user deployment: not yet**, for two structural
reasons:
1. Groq's free-tier daily cap is hit under light *single-user* testing;
   concurrent users would push most runs onto the lower-quality Ollama
   fallback, which can produce genuinely malformed output (see Known
   Issues above) — acceptable as an occasional safety net, not as the
   default experience for real visitors.
2. There is no automated test suite — fine for solo iteration, risky for
   something other people depend on without a way to catch regressions.

Everything else (additional report sections, peer comparison,
persistent history) is optional polish, not a blocker.

## Summary

The original v1 spec (Phases 0-4) has been complete since early in
development. Everything since has been (a) genuinely new capability —
the Bull/Bear debate with Investment Committee synthesis, a Growth
Catalysts agent mirroring Risk Flags, an Executive Summary, automatic
LLM failover — and (b) a long, evidence-driven hardening process: nearly
every fix in this report was found by actually running the pipeline
against real tickers, reading the output critically or checking a
surprising number against a live API call, and only then writing a fix
— several times catching that a plausible-sounding external review or
my own first hypothesis was wrong before the real root cause was found.
The system's remaining weaknesses (local-fallback quality, Groq quota
ceiling, no test suite) are specific and known rather than vague, which
is a reasonable place for a v1 to be.
