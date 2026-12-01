"""Streamlit page components using only the HTTP API."""
import math

import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.client import APIClient, APIError
from dashboard.data import LABELS, batch_frame, distribution, parse_csv, safe_csv, validate_texts

MODEL_NAMES = {"DistilBERT": "distilbert", "Logistic regression": "logistic_regression"}


def show_error(error: Exception) -> None:
    st.error(str(error))


def title(text: str, explanation: str) -> None:
    st.title(text)
    st.caption(explanation)


def overview(api: APIClient) -> None:
    title("Overview", "Stored posts and prediction events are counted separately.")
    try:
        with st.spinner("Loading database analytics..."):
            total = api.post_count().total_stored_posts
            stats = api.overview()
            sentiments = api.sentiment()
            models, models_truncated = api.model_breakdown()
            splits, splits_truncated = api.split_breakdown()
            sources, sources_truncated = api.source_breakdown()
            stored_sources, stored_sources_truncated = api.sources()
    except APIError as exc:
        show_error(exc)
        st.info("Configure PostgreSQL and ingest posts to enable analytics. Prediction and model comparison remain available without PostgreSQL.")
        return
    counts, percentages = distribution(sentiments.items)
    a, b, c = st.columns(3)
    a.metric("Stored posts", f"{total:,}")
    b.metric("Prediction events", f"{stats.total_predictions:,}")
    c.metric("Distinct analyzed posts", f"{stats.total_analyzed_posts:,}")
    st.caption("A post analyzed more than once creates multiple prediction events but counts once as an analyzed post.")
    cols = st.columns(3)
    for col, label in zip(cols, ("positive", "negative", "neutral"), strict=True):
        col.metric(f"{label.title()} events", f"{percentages[label]:.1f}%" if stats.total_predictions else "—")
    if not stats.total_predictions:
        st.info("No saved predictions yet. Analyze a stored post explicitly to populate these charts.")
        st.subheader("Stored sources")
        if stored_sources:
            st.dataframe(pd.DataFrame([x.model_dump(mode="json") for x in stored_sources]).drop(columns=["id"]),
                         width="stretch", hide_index=True)
        else:
            st.info("No sources have been ingested.")
        if stored_sources_truncated:
            st.warning("The source list is limited to 1,000 entries.")
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment distribution")
        st.plotly_chart(charts.sentiment_chart(counts), width="stretch")
    with right:
        st.subheader("By model")
        if models:
            st.plotly_chart(charts.breakdown_chart([x.model_dump(mode="json") for x in models], "model_id"), width="stretch")
        else:
            st.info("No model breakdown available.")
    st.subheader("By dataset split")
    if splits:
        st.plotly_chart(charts.breakdown_chart([x.model_dump(mode="json") for x in splits], "split"), width="stretch")
    else:
        st.info("No split information available.")
    st.subheader("Source summary")
    if sources:
        st.dataframe(pd.DataFrame([x.model_dump(mode="json") for x in sources]).drop(columns=["source_id"]),
                     width="stretch", hide_index=True)
    if models_truncated or splits_truncated or sources_truncated or stored_sources_truncated:
        st.warning("Some grouped results exceed the display limit; totals above still reflect all matching events.")


def prediction(api: APIClient) -> None:
    title("Sentiment prediction", "Try either model without saving submitted text to the database.")
    text = st.text_area("Post text", max_chars=5000, height=140, placeholder="Enter a post to analyze")
    label = st.selectbox("Model", list(MODEL_NAMES))
    compare = st.checkbox("Compare both models")
    st.caption("Scores are uncalibrated model outputs, not calibrated confidence probabilities. DistilBERT truncates text beyond 128 tokens.")
    if st.button("Predict", type="primary"):
        try:
            validate_texts([text])
        except ValueError as exc:
            show_error(exc)
            return
        choices = list(MODEL_NAMES.items()) if compare else [(label, MODEL_NAMES[label])]
        for display, identifier in choices:
            try:
                with st.spinner(f"Running {display}..."):
                    result = api.predict(text, identifier)
                st.subheader(display)
                st.metric("Predicted sentiment", result.sentiment.title())
                st.caption(f"Inference time: {result.inference_duration_ms:.2f} ms (loading and HTTP excluded)")
                st.plotly_chart(charts.score_chart(result.scores.model_dump()), width="stretch")
            except APIError as exc:
                show_error(exc)


def batch(api: APIClient) -> None:
    title("Batch analysis", "Analyze up to 32 texts at once; inputs are not saved to PostgreSQL.")
    mode = st.radio("Input method", ["One text per line", "CSV upload"], horizontal=True)
    raw = st.text_area("Texts", height=170, placeholder="One post per line") if mode == "One text per line" else None
    upload = st.file_uploader("UTF-8 CSV with a text column", type=["csv"]) if mode == "CSV upload" else None
    label = st.selectbox("Model", list(MODEL_NAMES), key="batch_model")
    st.caption("Maximum 32 rows, 5,000 characters per text, and 1 MB per CSV. Scores are uncalibrated.")
    if st.button("Analyze batch", type="primary"):
        try:
            texts = parse_csv(upload.getvalue()) if upload else validate_texts(
                [line for line in (raw or "").splitlines() if line.strip()])
            with st.spinner("Analyzing batch..."):
                result = api.predict_batch(texts, MODEL_NAMES[label])
            st.session_state["batch_result"] = (batch_frame(texts, result), result.inference_duration_ms)
        except (ValueError, APIError) as exc:
            st.session_state.pop("batch_result", None)
            show_error(exc)
    if "batch_result" in st.session_state:
        frame, elapsed = st.session_state["batch_result"]
        st.caption(f"Total batch inference time: {elapsed:.2f} ms; loading and HTTP excluded.")
        st.table(frame)
        st.download_button("Download results CSV", safe_csv(frame), file_name="sentiment_predictions.csv", mime="text/csv")
        st.caption("Formula-like text is prefixed with an apostrophe in the downloadable CSV for spreadsheet safety.")
        if st.button("Clear batch results"):
            st.session_state.pop("batch_result", None)
            st.rerun()


def comparison(api: APIClient) -> None:
    title("Model comparison", "Frozen evaluation results and previously measured inference benchmarks.")
    try:
        with st.spinner("Loading saved evaluation results..."):
            report = api.comparison()
    except APIError as exc:
        show_error(exc)
        return
    selection = st.radio("Evaluation split", ["Test", "Validation"], horizontal=True)
    row_count = report.test_rows if selection == "Test" else report.validation_rows
    count_description = f"{row_count:,} {selection.lower()} posts" if row_count is not None else f"{selection} split"
    st.caption(f"TweetEval sentiment · {count_description} · revision {report.dataset_revision[:12]}")
    st.info(report.test_disclosure)
    chosen = [(m, m.test_metrics if selection == "Test" else m.validation_metrics) for m in report.models]
    available = [(m, metrics) for m, metrics in chosen if metrics is not None]
    if not available:
        st.warning("The requested evaluation metrics are unavailable in the saved reports.")
        return
    rows = [{"model": m.model, "metric": metric, "score": getattr(metrics, metric)}
            for m, metrics in available for metric in ("accuracy", "macro_f1", "weighted_f1")]
    st.subheader(f"{selection} performance")
    st.plotly_chart(charts.metric_chart(rows), width="stretch")
    per_class = [{"model": m.model, "metric": label, "score": value.f1}
                 for m, metrics in available for label, value in (metrics.per_class or {}).items()]
    if per_class:
        st.subheader(f"{selection} F1 by class")
        st.plotly_chart(charts.metric_chart(per_class), width="stretch")
    else:
        st.info("Per-class metrics are unavailable in these reports.")
    st.subheader(f"{selection} confusion matrices")
    columns = st.columns(len(available))
    for col, (model, metrics) in zip(columns, available, strict=True):
        with col:
            st.markdown(f"**{model.model}**")
            if metrics.confusion_matrix and metrics.label_order:
                st.plotly_chart(charts.confusion_chart(metrics.confusion_matrix, metrics.label_order), width="stretch")
            else:
                st.info("Confusion matrix unavailable.")
    st.subheader("Model size and inference latency")
    size_rows = [{"model": m.model, "artifact size (MiB)": round(m.artifact_size_bytes / 1024**2, 2)} for m in report.models]
    st.plotly_chart(charts.numeric_comparison(size_rows, "artifact size (MiB)"), width="stretch")
    st.dataframe(pd.DataFrame(size_rows), width="stretch", hide_index=True)
    latency = [{"model": m.model, "device": x.device, "batch size": x.batch_size,
                "median ms/post": round(x.median_ms_per_post, 3), "posts/second": round(x.posts_per_second, 1)}
               for m in report.models for x in m.validation_latency]
    if latency:
        st.plotly_chart(charts.latency_chart(latency), width="stretch")
    st.dataframe(pd.DataFrame(latency), width="stretch", hide_index=True)
    st.caption("Latency uses validation examples; batch values are throughput averages, not single-request latency. " + report.latency_conditions)


def _sources(api: APIClient) -> tuple[dict[str, str | None], bool]:
    rows, truncated = api.sources()
    result = {"All sources": None}
    for source in rows:
        result[f"{source.name} · {source.dataset_version[:10]} · {str(source.id)[:8]}"] = str(source.id)
    return result, truncated


def explorer(api: APIClient) -> None:
    title("Post explorer", "Stored post text is displayed here; use this page only with trusted access.")
    try:
        sources, truncated = _sources(api)
    except APIError as exc:
        show_error(exc)
        return
    if truncated:
        st.warning("The source selector is limited to the first 1,000 sources.")
    if "explorer_page" not in st.session_state:
        st.session_state.explorer_page = 0
    def reset_page():
        st.session_state.explorer_page = 0
    query = st.text_input("Search stored post text", max_chars=100, on_change=reset_page)
    first, second, third, fourth = st.columns(4)
    source = first.selectbox("Source", list(sources), on_change=reset_page)
    split = second.selectbox("Dataset split", ["All", "train", "validation", "test"], on_change=reset_page)
    model = third.selectbox("Predicted by", ["All", *MODEL_NAMES.values()], on_change=reset_page)
    sentiment = fourth.selectbox("Prediction", ["All", *LABELS], on_change=reset_page)
    page_size = 20
    payload = {"q": query or None, "source_id": sources[source], "split": None if split == "All" else split,
               "model": None if model == "All" else model, "sentiment": None if sentiment == "All" else sentiment,
               "limit": page_size, "offset": st.session_state.explorer_page * page_size}
    try:
        with st.spinner("Searching posts..."):
            result = api.search(payload)
    except APIError as exc:
        show_error(exc)
        return
    if not result.total:
        st.info("No stored posts match these filters.")
        return
    pages = max(1, math.ceil(result.total / page_size))
    if st.session_state.explorer_page >= pages:
        st.session_state.explorer_page = pages - 1
        st.rerun()
    st.caption(f"{result.total:,} matching posts · page {st.session_state.explorer_page + 1} of {pages}. A matching model and sentiment refer to the same prediction event.")
    frame = pd.DataFrame([item.model_dump(mode="json") for item in result.items])
    st.dataframe(frame[["text", "source_name", "dataset_split", "model", "sentiment", "original_timestamp", "id"]],
                 width="stretch", hide_index=True)
    left, right, _ = st.columns([1, 1, 6])
    if left.button("Previous", disabled=st.session_state.explorer_page == 0):
        st.session_state.explorer_page -= 1
        st.rerun()
    if right.button("Next", disabled=st.session_state.explorer_page + 1 >= pages):
        st.session_state.explorer_page += 1
        st.rerun()
    st.caption("The displayed prediction is the latest one matching the selected filters, when available.")


def keywords(api: APIClient) -> None:
    title("Keywords and hashtags", "Simple token frequency, not semantic topic modeling.")
    st.info("TweetEval does not include original timestamps. Ingestion time is not used to create historical sentiment trends.")
    try:
        sources, truncated = _sources(api)
    except APIError as exc:
        show_error(exc)
        return
    if truncated:
        st.warning("The source selector is limited to the first 1,000 sources.")
    a, b, c, d = st.columns(4)
    kind = a.selectbox("Token type", ["word", "hashtag"])
    sentiment = b.selectbox("Predicted sentiment", ["All", *LABELS])
    model = c.selectbox("Model", ["All", *MODEL_NAMES.values()], key="keyword_model")
    source = d.selectbox("Source", list(sources), key="keyword_source")
    params = {"kind": kind, "limit": 20}
    if sentiment != "All": params["sentiment"] = sentiment
    if model != "All": params["model"] = model
    if sources[source]: params["source_id"] = sources[source]
    try:
        with st.spinner("Counting tokens..."):
            result = api.keywords(params)
    except APIError as exc:
        show_error(exc)
        return
    if not result.items:
        st.info("No matching words or hashtags are available.")
        return
    st.caption("Occurrences are counted across distinct posts; URLs, mentions, and a small function-word list are excluded. With a sentiment or model filter, each post must have a matching prediction; repeated predictions do not duplicate the post.")
    st.plotly_chart(charts.keyword_chart([item.model_dump() for item in result.items]), width="stretch")
