"""
Pydantic schemas for agents using structured LLM output — enforces the
shape at the API level instead of parsing free-text responses (e.g.
splitting on "- ", which breaks silently if a model switches list
styles).
"""

from pydantic import BaseModel, Field


class RiskFlags(BaseModel):
    flags: list[str] = Field(
        description=(
            "Concrete, specific risk flags an investor should know about, each as one string. "
            "Reference actual data (case names, dates, category labels, numbers) rather than "
            "generic statements. If no real risks are found in a category, omit it — do not "
            "invent one to fill the list."
        )
    )


class GrowthCatalysts(BaseModel):
    catalysts: list[str] = Field(
        description=(
            "Concrete, specific positive catalysts an investor should know about — upcoming "
            "product launches, expansions, partnerships, favorable sector/macro trends, or "
            "strong growth/margin figures. Reference actual data (names, dates, numbers) rather "
            "than generic statements. If no real catalysts are found in a category, omit it — "
            "do not invent one to fill the list."
        )
    )


class CommitteeVerdict(BaseModel):
    """
    The Investment Committee's synthesis. Deliberately does NOT include a
    stance word (Favorable/Cautious/Avoid) as a field — every ticker
    tested (AAPL, MSFT, NVDA, AMZN, GOOGL, TSLA, ITC, TCS) landed on
    "Cautious" when the model chose that word itself, the same
    safe-hedge-word pattern already seen with debt-to-equity labeling.
    Instead the model gives a numeric lean, and Python code (see
    agents/utils.py stance_from_lean()) computes the label deterministically.
    """
    reasoning: str = Field(
        description=(
            "3-5 sentence synthesis of the debate, weighing both sides against the underlying "
            "data — not just which side sounded more confident."
        )
    )
    lean_score: float = Field(
        description=(
            "A number from -1.0 (the bearish case is clearly stronger) to +1.0 (the bullish case "
            "is clearly stronger). A score near 0.0 (between -0.2 and 0.2) should be RARE — reserve "
            "it for cases where the evidence is genuinely contradictory or balanced, not just "
            "because both sides made articulate arguments. If one side's case rests on strong, "
            "specific fundamentals (revenue growth, margins, cash flow) and the other's rests "
            "mainly on generic valuation caution or sector-wide risk, that is NOT a toss-up — lean "
            "toward whichever side's argument is more specific and better evidenced by the actual "
            "numbers and news given."
        )
    )
