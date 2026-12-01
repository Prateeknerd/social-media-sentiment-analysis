"""Interactive sentiment analytics using the FastAPI service."""
import os

import streamlit as st

from dashboard import views
from dashboard.client import APIClient, APIError

st.set_page_config(page_title="Social Media Sentiment Analysis", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {max-width: 1350px; padding-top: 2rem;}
[data-testid="stMetric"] {border: 1px solid #e4e8ed; border-radius: 0.55rem; padding: 0.8rem 1rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_api(base_url: str) -> APIClient:
    return APIClient(base_url)


st.sidebar.header("Sentiment analysis")
page = st.sidebar.radio("Navigation", ["Overview", "Sentiment prediction", "Batch analysis", "Model comparison", "Post explorer", "Keywords and hashtags"])
base_url = os.getenv("SENTIMENT_API_URL", "http://127.0.0.1:8000")
st.sidebar.caption("API: internal service" if os.getenv("SENTIMENT_PUBLIC_MODE") == "1" else "API: " + base_url)
try:
    api = get_api(base_url)
    api.health()
    st.sidebar.success("API connected")
except (APIError, ValueError) as exc:
    st.sidebar.error("API unavailable")
    st.title(page)
    st.error(str(exc))
    st.info("Start FastAPI and check SENTIMENT_API_URL. Database analytics also require PostgreSQL.")
    st.stop()

PAGES = {"Overview": views.overview, "Sentiment prediction": views.prediction, "Batch analysis": views.batch,
         "Model comparison": views.comparison, "Post explorer": views.explorer,
         "Keywords and hashtags": views.keywords}
if os.getenv("SENTIMENT_PUBLIC_MODE") == "1" and page in {"Overview", "Post explorer", "Keywords and hashtags"}:
    st.title(page)
    st.info("Database storage and analytics are disabled in this public demonstration. Prediction and model comparison remain available.")
    st.stop()
PAGES[page](api)
