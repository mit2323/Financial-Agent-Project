from datetime import datetime, timezone
from statistics import median
from agents.utils import parse_source_date

# Legal/investigation news is deliberately allowed a much longer lookback
# window (see news_agent.py) — an old-but-active lawsuit isn't "stale
# data," so it's excluded from the freshness calculation to avoid
# unfairly penalizing companies with long-running litigation.
FRESHNESS_EXCLUDED_CATEGORIES = {"legal"}
FRESHNESS_WINDOW_DAYS = 180

# How many distinct news domains counts as "well corroborated" — chosen
# from what a solid multi-category fetch typically returns in practice.
FULL_DIVERSITY_DOMAIN_COUNT = 8

# general, initiatives, layoffs, legal, sector
TOTAL_NEWS_CATEGORIES = 5


def confidence_node(state: dict) -> dict:
    """
    Computes a confidence score from checkable signals — source agreement
    (breadth of independent coverage) and data freshness (how recent the
    fetched news is) — rather than an LLM self-reporting a number. Pure
    deterministic logic, no model call.
    """
    print("[Confidence Node] computing score from source agreement + data freshness")

    news = state.get("news_findings", [])
    sector_news = state.get("sector_news_findings", [])
    all_sources = news + sector_news

    # --- Source agreement: category coverage + domain diversity ---
    categories_present = {s.get("category") for s in all_sources if s.get("category") in {"general", "initiatives", "layoffs", "legal", "sector"}}
    category_coverage = len(categories_present) / TOTAL_NEWS_CATEGORIES

    unique_domains = {s.get("name") for s in all_sources if s.get("name")}
    domain_diversity = min(1.0, len(unique_domains) / FULL_DIVERSITY_DOMAIN_COUNT)

    source_agreement = round((category_coverage + domain_diversity) / 2, 2)

    # --- Data freshness: median age of non-legal news ---
    # Median rather than mean — a handful of old evergreen/background
    # articles (e.g. an explainer page or a macro sector story that
    # happens to surface under a query) can drag a mean age up a lot even
    # when most of the actual news is recent. Median is far less sensitive
    # to those outliers.
    now = datetime.now(timezone.utc)
    ages_days = []
    for s in all_sources:
        if s.get("category") in FRESHNESS_EXCLUDED_CATEGORIES:
            continue
        dt = parse_source_date(s.get("published_date", ""))
        if dt is None:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt > now:
            continue
        ages_days.append((now - dt).days)

    if ages_days:
        median_age_days = median(ages_days)
        data_freshness = round(max(0.0, 1 - median_age_days / FRESHNESS_WINDOW_DAYS), 2)
    else:
        median_age_days = None
        data_freshness = 0.5  # neutral fallback if no dated sources were found at all

    confidence_score = round((source_agreement + data_freshness) / 2, 2)

    confidence_breakdown = {
        "source_agreement": source_agreement,
        "data_freshness": data_freshness,
        "categories_covered": f"{len(categories_present)}/{TOTAL_NEWS_CATEGORIES}",
        "unique_domains": len(unique_domains),
        "median_news_age_days": round(median_age_days, 1) if median_age_days is not None else "N/A",
    }

    return {
        "confidence_score": confidence_score,
        "confidence_breakdown": confidence_breakdown,
    }
