import os
import re
from dotenv import load_dotenv
from tavily import TavilyClient
from langsmith import traceable
from agents.utils import filter_recent

# Load TAVILY_API_KEY from .env into the environment.
load_dotenv()
_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# Redirect/wrapper links Tavily occasionally returns instead of the actual
# article page — e.g. a Google SERP "goto" link. These have no real article
# content of their own (just a redirect target), so they add noise to the
# Sources section without ever giving the LLM anything to read. Checked
# against the URL's host+path, not the full query string.
JUNK_URL_PATTERNS = ("google.com/goto", "google.com/url", "news.google.com/rss")

# Matches a legal-citation-style line: "<Party> v. <Party>, <year> ...".
_CITATION_PATTERN = re.compile(r"\bv\.?\s+[A-Z].{0,60},?\s*20\d{2}", re.IGNORECASE)

# Single-word company-name leads that are common English words rather than
# distinctive identifiers — a bare match on these is essentially free noise
# (verified live: "Indian Oil Corporation Limited" news search returned an
# unrelated Gautam Adani article whose only connection was the sentence
# "...payments to Indian government officials"). Extend this list as new
# collision-prone leading words turn up — that's meant to be the only kind
# of edit this filter should ever need again, not a new branch of logic.
GENERIC_LEADING_WORDS = {
    "indian", "national", "general", "united", "global", "state", "central",
    "royal", "public", "international", "oil", "the", "new",
}


def _is_junk_url(url: str) -> bool:
    url_lower = (url or "").lower()
    return any(pattern in url_lower for pattern in JUNK_URL_PATTERNS)


def _is_low_quality_content(content: str) -> bool:
    """
    Filters out results that are real, on-topic pages but whose extracted
    "content" isn't actually prose an LLM can summarize — site navigation
    menus and citation-list digest pages. Verified against real
    HCLTECH.NS search results: scanx.trade returned a stock-ticker
    sidebar ("Federal Bank\nBank of Baroda\nIndusInd Bank\n...") for two
    separate queries, and livelawbiz.com returned a weekly digest of
    one-line case citations from many unrelated companies — neither has
    any actual article text to summarize, which is why those sections of
    the report read as thin/generic rather than the model being lazy.

    Heuristic: real paragraphs are dominated by long lines; nav
    menus/citation lists are dominated by many short ones. Requires at
    least a few lines before judging — a single-paragraph article
    naturally has few newlines and shouldn't be penalized for that.

    Only checked against the LEAD (~first 500 chars), not the whole
    content — a real TCS press release was seen with genuine substantive
    prose up front followed by a multi-region press-contact directory
    ("### Latin America\nalma.leal@tcs.com\n+521...") in the middle,
    which tipped the whole-content short-line ratio past 60% even though
    the actual substance was real and plentiful. Both verified true
    positives (scanx.trade's nav sidebar, livelawbiz.com's citation
    digest) have their junk signature right at the start, so restricting
    to the lead doesn't let those back in.
    """
    lead = (content or "")[:500]
    lines = [line.strip() for line in lead.split("\n") if line.strip()]
    if len(lines) < 4:
        return False
    short_lines = sum(1 for line in lines if len(line.split()) <= 6)
    if (short_lines / len(lines)) > 0.6:
        return True

    # Second signature: a case-citation digest. Individual citation lines
    # aren't "short" (8-12 words), so the nav-menu check above misses
    # them — verified against livelawbiz.com's weekly digest, where each
    # line is a full "X v. Y, <year> <court citation>" entry for a
    # DIFFERENT, unrelated company, with no actual case description.
    if len(lines) >= 3:
        citation_lines = sum(1 for line in lines if _CITATION_PATTERN.search(line))
        if (citation_lines / len(lines)) > 0.5:
            return True

    return False


@traceable(
    name="Tavily news search",
    run_type="tool",
    process_outputs=lambda result: {"result_count": len(result.get("results", []))} if result is not None else {},
)
def _tavily_search(query: str, days: int, max_results: int, category: str) -> dict:
    # Keep provider exceptions inside this span; the caller handles them so
    # the research graph can still continue with an empty result.
    return _client.search(
        query=query, topic="news", search_depth="advanced",
        max_results=max_results, days=days,
    )


def _search_news(query: str, days: int = 180, max_results: int = 8, category: str = "general") -> list:
    """
    Runs one Tavily search and normalizes results into our Source shape:
    {name, url, published_date, content, category}. `days` is enforced
    twice — once as a hint to Tavily, and again ourselves via
    filter_recent, since Tavily's own day filter can let stale content
    through on aggregator/digest pages.

    max_results raised from 5 to 8: after the junk-URL, low-quality-
    content, and relevance filters all run, 5 raw candidates per category
    was sometimes leaving almost nothing behind — a wider net gives the
    filters more to actually choose from.
    """
    try:
        response = _tavily_search(query, days, max_results, category)
    except Exception as e:
        print(f"[News Agent] query '{query}' failed ({e})")
        return []

    results = []
    dropped_junk = 0
    dropped_low_quality = 0
    for r in response.get("results", []):
        url = r.get("url", "")
        content = r.get("content", "")
        if _is_junk_url(url):
            dropped_junk += 1
            continue
        if _is_low_quality_content(content):
            dropped_low_quality += 1
            continue
        results.append({
            "name": url.split("/")[2] if url else "unknown",
            "url": url,
            "published_date": r.get("published_date", ""),
            "content": content,
            "category": category,  # tags which angle this came from, used downstream for grouping
        })
    if dropped_junk:
        print(f"[News Agent] dropped {dropped_junk} junk redirect URL(s) for '{category}'")
    if dropped_low_quality:
        print(f"[News Agent] dropped {dropped_low_quality} low-quality (nav/citation-list) result(s) for '{category}'")
    return filter_recent(results, max_age_days=days)


def _dedupe(sources: list) -> list:
    """Same article can surface under multiple queries — drop repeats by URL."""
    seen = set()
    unique = []
    for s in sources:
        if s["url"] and s["url"] not in seen:
            seen.add(s["url"])
            unique.append(s)
    return unique


def _stock_citation_pattern(ticker: str) -> re.Pattern:
    """
    Matches how real financial news actually cites a SPECIFIC listed
    stock: "ONGC.NS", "(NSE: TCS)", "BSE:532540"-style mentions — never
    just the bare ticker word floating in prose. This is what separates a
    genuine stock reference from a coincidental acronym collision (ITC
    Limited vs. the US International Trade Commission, both "ITC"):
    nothing else on earth has that ticker on that exchange, so a
    collision essentially never reproduces this exact citation format,
    even though it might reuse the bare acronym.
    """
    base = re.escape(ticker.split(".")[0])
    return re.compile(rf"\b{base}\.(ns|bo)\b|\b(nse|bse)[\s:]+{base}\b", re.IGNORECASE)


def _is_relevant(content: str, target_name: str, ticker: str = None) -> bool:
    """
    Single rule for both company-level and sector-level relevance
    (sector calls just omit `ticker`) — replaces an earlier version that
    branched on the company name's first-word length (short name = strict
    full-name check, long name = loose single-word check). That branch
    was reverse-engineered from one case (ITC) and broke in both
    directions on others: it wrongly REJECTED a genuine ONGC article that
    said "Oil and Natural Gas Corporation (ONGC.NS)" instead of the full
    "...Limited" (short-name branch demanded the literal full name), and
    wrongly ACCEPTED an unrelated Gautam Adani article for "Indian Oil
    Corporation Limited" because its lead happened to contain the
    generic word "Indian" (long-name branch accepted any single word).

    The actual governing rule: an identifier is safe to bare-match only
    if it's inherently distinctive on its own.
    - Multi-word phrases (the full name, Ltd/Limited swapped, or the name
      with that suffix stripped) are always safe — a multi-word phrase
      essentially never appears by coincidence. The stripped name is only
      added as a candidate when stripping the suffix still leaves 2+
      words ("Oil and Natural Gas Corporation"), not when a name
      collapses to a single word ("ITC Limited" -> "ITC") — otherwise
      this would reintroduce the ITC collision through a side door.
    - A single first word is safe to bare-match on its own ONLY if it's
      both longer than a short acronym (>4 chars — "Apple", "Tesla",
      "Adani" all clear this) AND not a generic English word (see
      GENERIC_LEADING_WORDS) — this is what keeps well-known one-word
      brand names working exactly as permissively as before while still
      excluding "Indian"/"Oil"-style filler words.
    - Short acronym-style first words (<=4 chars, e.g. "ITC", "ONGC") and
      generic-word names never get a bare-word path at all — they can
      only pass via the multi-word phrase above or an explicit stock-
      ticker citation (see _stock_citation_pattern), which is how real
      financial news actually cites a SPECIFIC listed stock and which a
      coincidental acronym collision essentially never reproduces.
    """
    lead = (content or "").lower()[:250]
    name = (target_name or "").lower().strip()
    if not name:
        return True

    words = name.split()
    first_word = words[0] if words else ""

    candidates = {name, name.replace("limited", "ltd")}
    stripped = name.replace(" limited", "").replace(" ltd", "").strip()
    if stripped and len(stripped.split()) >= 2:
        candidates.add(stripped)
    if any(c and c in lead for c in candidates):
        return True

    if len(first_word) > 4 and first_word not in GENERIC_LEADING_WORDS and first_word in lead:
        return True

    if ticker and _stock_citation_pattern(ticker).search(lead):
        return True

    return False


def news_agent(state: dict) -> dict:
    """
    Fetches company-level news across several angles (general, new
    initiatives, layoffs, legal/financial trouble) plus one sector-level
    query, so the Risk Agent has real material across every category —
    not just whatever query happened to return the most results.
    """
    ticker = state["ticker"]
    profile = state.get("company_profile", {})
    company_name = profile.get("name", ticker)
    # industry ("Auto Manufacturers") is far more specific than sector
    # ("Consumer Cyclical") — using the broad sector was pulling in
    # unrelated companies (e.g. Home Depot news in a Tesla report).
    industry = profile.get("industry", "")
    sector = profile.get("sector", "")

    # Each angle pairs a query with how far back it should look.
    # "Current state" angles stay recent; legal issues can stay relevant
    # for years, so they get a much longer lookback window.
    query_angles = {
        "general": (f"latest news about {company_name}", 180),
        "initiatives": (f"{company_name} new product launches, partnerships, or expansions", 180),
        "layoffs": (f"{company_name} layoffs or workforce restructuring", 180),
        "legal": (f"{company_name} lawsuits, investigations, or fraud allegations", 730),
    }

    all_news = []
    for label, (query, days) in query_angles.items():
        print(f"[News Agent] searching '{label}' news for: {company_name} (last {days} days)")
        results = _search_news(query, days=days, category=label)
        filtered = [r for r in results if _is_relevant(r.get("content", ""), company_name, ticker=ticker)]
        dropped = len(results) - len(filtered)
        if dropped:
            print(f"[News Agent] dropped {dropped} irrelevant '{label}' result(s) (name/acronym mismatch)")
        all_news.extend(filtered)

    news_findings = _dedupe(all_news)

    sector_news_findings = []
    sector_query_target = industry if industry and industry != "unknown" else sector
    if sector_query_target and sector_query_target != "unknown":
        print(f"[News Agent] searching sector news for: {sector_query_target}")
        results = _search_news(
            f"latest news in the {sector_query_target} industry", days=180, category="sector"
        )
        sector_news_findings = [r for r in results if _is_relevant(r.get("content", ""), sector_query_target)]
        dropped = len(results) - len(sector_news_findings)
        if dropped:
            print(f"[News Agent] dropped {dropped} irrelevant 'sector' result(s) (off-topic)")

    return {
        "news_findings": news_findings,
        "sector_news_findings": sector_news_findings,
    }
