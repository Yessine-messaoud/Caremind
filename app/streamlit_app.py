"""CareMind demo UI.

    uv sync --extra dev --extra demo
    uv run streamlit run app/streamlit_app.py

Runs the agent in-process (same code path as `POST /ask`). Needs PostgreSQL
(`docker compose up -d`) and Ollama with the configured models.
"""

import base64
import time

import httpx
import psycopg
import streamlit as st

from caremind.agent import CareAgent, LabelReadingUnavailableError, build_agent
from caremind.config import Settings, get_settings
from caremind.demo import (
    EXAMPLES,
    ROUTE_LABELS,
    answer_body,
    pipeline_description,
    provider_rows,
    total_tokens,
    trace_rows,
)
from caremind.generation.llm import get_llm_client
from caremind.retrieval.factory import build_retriever
from caremind.vision.reader import InvalidImageError, get_label_reader

st.set_page_config(page_title="CareMind", page_icon="🧵", layout="wide")


@st.cache_resource
def load_agent() -> tuple[CareAgent, Settings]:
    settings = get_settings()
    reader = get_label_reader(settings) if settings.vision_enabled else None
    agent = build_agent(
        build_retriever(settings), get_llm_client(settings), settings, label_reader=reader
    )
    return agent, settings


agent, settings = load_agent()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Configuration")
    for name, value in pipeline_description(settings):
        st.markdown(f"**{name}** — `{value}`")
    st.divider()
    st.subheader("Examples")
    for question, city in EXAMPLES:
        if st.button(question, width="stretch"):
            st.session_state["question"] = question
            st.session_state["city"] = city or ""
    st.divider()
    providers_note = (
        "Providers: © OpenStreetMap contributors (ODbL)."
        if settings.providers_source == "osm"
        else "Providers are fictional demo data."
    )
    st.caption(f"{providers_note} Free models only (Ollama, local).")

# ---------------------------------------------------------------- form
st.title("🧵 CareMind")
st.write(
    "Garment care and repair assistant: answers **only from indexed sources**, cites them, "
    "and points you to a (fictional) provider when a repair is needed."
)

question = st.text_area(
    "Your question / Votre question",
    key="question",
    height=90,
    placeholder="Comment laver mon pull en mérinos ?",
)
city = st.text_input("City / Ville (optional, for repairs)", key="city")

if settings.vision_enabled:
    photo = st.file_uploader("Care label photo (optional)", type=["png", "jpg", "jpeg", "webp"])
else:
    photo = None
    st.info(
        "📷 Label photo reading is temporarily unavailable. "
        "La lecture des photos d'étiquettes est momentanément indisponible."
    )

ask = st.button("Ask / Demander", key="ask", type="primary", disabled=not question.strip())

# ---------------------------------------------------------------- answer
if ask:
    image = base64.b64encode(photo.getvalue()).decode() if photo is not None else None
    start = time.perf_counter()
    try:
        with st.spinner("Thinking… (local 7B model, ~5–15 s)"):
            result = agent.ask(question.strip(), city=city.strip() or None, image=image)
    except (LabelReadingUnavailableError, InvalidImageError) as exc:
        st.warning(str(exc))
        st.stop()
    except psycopg.OperationalError:
        st.error("Database unreachable. Start it with `docker compose up -d`.")
        st.stop()
    except httpx.HTTPError as exc:
        st.error(f"Ollama unreachable or failed ({exc}). Is `ollama serve` running?")
        st.stop()
    elapsed = time.perf_counter() - start

    route = ROUTE_LABELS.get(result.route or "", result.route or "—")
    cols = st.columns(4)
    cols[0].metric("Route", route)
    cols[1].metric("Grounded", "no (refused)" if result.refused else "yes")
    cols[2].metric("Latency", f"{elapsed:.1f} s")
    cols[3].metric("Tokens", f"{total_tokens(result.trace):,}")

    st.subheader("Answer")
    st.markdown(answer_body(result, drop_providers=bool(result.providers)))

    if result.citations:
        st.subheader("Sources")
        for c in result.citations:
            st.markdown(f"**[{c.number}]** {c.title} — *{c.section}*  \n`{c.source}`")

    rows = provider_rows(result)
    if rows:
        st.subheader("Providers (fictional)")
        st.dataframe(rows, hide_index=True, width="stretch")

    with st.expander("Trace (tools, arguments, latency, tokens)"):
        st.dataframe(trace_rows(result.trace), hide_index=True, width="stretch")
        st.json([s.model_dump() for s in result.trace], expanded=False)
