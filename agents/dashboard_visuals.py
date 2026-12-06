"""Pure chart builders for the Streamlit research dashboard."""
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta


def filter_history(history, window):
    """Limit the chart to a window ending at the last available trading day."""
    days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}.get(window)
    if days is None or history.empty:
        return history
    return history.loc[history.index >= history.index.max() - timedelta(days=days)]


def price_chart(history, currency=None, style="Area"):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.78, 0.22])
    if style == "Candles":
        fig.add_trace(go.Candlestick(x=history.index, open=history["Open"], high=history["High"], low=history["Low"], close=history["Close"], increasing_line_color="#0f8a6c", decreasing_line_color="#db7066", name="Price"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=history.index, y=history["Close"], mode="lines", line=dict(color="#168b72", width=3), fill="tozeroy", fillcolor="rgba(22,139,114,0.10)", name="Close", hovertemplate="%{x|%d %b %Y}<br>Close: %{y:,.2f}<extra></extra>"), row=1, col=1)
    if "Volume" in history:
        colors = ["#a4d7c9" if c >= o else "#efc0b9" for o, c in zip(history["Open"], history["Close"])]
        fig.add_trace(go.Bar(x=history.index, y=history["Volume"], marker_color=colors, name="Volume", hovertemplate="%{x|%d %b %Y}<br>Volume: %{y:,}<extra></extra>"), row=2, col=1)
    fig.update_layout(height=440, margin=dict(l=8, r=8, t=15, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Arial", color="#7c8e89", size=11), showlegend=False, xaxis_rangeslider_visible=False, hovermode="x unified", bargap=0.15)
    fig.update_xaxes(showgrid=False, rangeslider_visible=False, showline=False)
    fig.update_yaxes(gridcolor="#eaf0ed", zeroline=False, ticks="", fixedrange=False)
    if style == "Area":
        values = history["Close"].dropna()
        if not values.empty:
            low, high = float(values.min()), float(values.max())
            padding = max((high - low) * 0.08, abs(high) * 0.005, 0.01)
            fig.update_yaxes(range=[low - padding, high + padding], row=1, col=1)
    if currency:
        fig.update_yaxes(title_text=currency, row=1, col=1)
    return fig


def category_chart(news, sector_news):
    categories = {"General": 0, "Initiatives": 0, "Layoffs": 0, "Legal": 0, "Sector": 0}
    for source in (news or []) + (sector_news or []):
        label = str(source.get("category", "")).title()
        if label in categories:
            categories[label] += 1
    fig = go.Figure(go.Bar(x=list(categories.values()), y=list(categories.keys()), orientation="h", marker_color=["#198c73", "#72b6a5", "#b6d9cf", "#d7c4a6", "#aebfd1"], text=list(categories.values()), textposition="outside", hovertemplate="%{y}: %{x} sources<extra></extra>"))
    fig.update_layout(height=250, margin=dict(l=0, r=30, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#728681"), xaxis=dict(showgrid=False, showticklabels=False, zeroline=False), yaxis=dict(showgrid=False, autorange="reversed"), showlegend=False)
    return fig
