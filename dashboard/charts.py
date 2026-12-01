"""Plotly charts for sentiment analytics and model comparison."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLORS = {"negative": "#b85c65", "neutral": "#71849a", "positive": "#3c8b73"}


def sentiment_chart(counts: dict[str, int]):
    frame = pd.DataFrame({"sentiment": list(counts), "prediction events": list(counts.values())})
    return px.bar(frame, x="sentiment", y="prediction events", color="sentiment",
                  color_discrete_map=COLORS, text_auto=True, labels={"sentiment": "Sentiment"})


def score_chart(scores: dict[str, float]):
    frame = pd.DataFrame({"sentiment": list(scores), "score": list(scores.values())})
    fig = px.bar(frame, x="sentiment", y="score", color="sentiment", color_discrete_map=COLORS,
                 labels={"sentiment": "Sentiment", "score": "Uncalibrated score"})
    fig.update_yaxes(range=[0, 1])
    return fig


def breakdown_chart(items: list[dict], dimension: str):
    frame = pd.DataFrame(items)
    frame[dimension] = frame[dimension].fillna("Unknown")
    return px.bar(frame, x=dimension, y="count", color="sentiment", color_discrete_map=COLORS,
                  barmode="group", labels={"count": "Prediction events", dimension: dimension.replace('_', ' ').title()})


def metric_chart(rows: list[dict]):
    frame = pd.DataFrame(rows)
    figure = px.bar(frame, x="metric", y="score", color="model", barmode="group", text_auto=".3f",
                    color_discrete_sequence=["#345d8a", "#55a18a"])
    figure.update_yaxes(range=[0, 1], title="Score")
    return figure


def keyword_chart(items: list[dict]):
    frame = pd.DataFrame(items).sort_values("frequency")
    return px.bar(frame, x="frequency", y="token", orientation="h", labels={"frequency": "Occurrences", "token": "Token"},
                  color_discrete_sequence=["#416f96"])


def confusion_chart(matrix: list[list[int]], labels: list[str]):
    fig = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, colorscale="Blues", text=matrix,
                               texttemplate="%{text}", showscale=True))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", margin={"l": 30, "r": 20, "t": 20, "b": 30})
    fig.update_yaxes(autorange="reversed")
    return fig


def numeric_comparison(rows: list[dict], metric: str):
    return px.bar(pd.DataFrame(rows), x="model", y=metric, color="model", text_auto=".2f",
                  color_discrete_sequence=["#345d8a", "#55a18a"])


def latency_chart(rows: list[dict]):
    frame = pd.DataFrame(rows)
    frame["setup"] = frame["device"] + " · batch " + frame["batch size"].astype(str)
    return px.bar(frame, x="setup", y="median ms/post", color="model", barmode="group", text_auto=".2f",
                  color_discrete_sequence=["#345d8a", "#55a18a"],
                  labels={"median ms/post": "Median ms per post", "setup": "Device and batch size"})
