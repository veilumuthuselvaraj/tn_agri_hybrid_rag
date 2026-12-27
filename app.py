import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from scraper import scrape_tnau_schemes, OUTPUT_PATH
from hybrid_rag import HybridRAGPipeline

# Load variables from .env in the project folder
load_dotenv()

st.set_page_config(
    page_title="TN Agri Schemes Chatbot (Hybrid RAG)",
    page_icon="🌾",
    layout="wide",
)


@st.cache_resource
def load_pipeline() -> HybridRAGPipeline:
    if not os.path.exists(OUTPUT_PATH):
        scrape_tnau_schemes()
    return HybridRAGPipeline(md_path=OUTPUT_PATH)


def generate_answer(query: str, context: str, api_key: str, model: str) -> str:
    if not api_key:
        return (
            "Missing `OPENAI_API_KEY`. Add it to your `.env` file in the project folder "
            "and restart Streamlit. In the meantime, you can inspect the retrieved Hybrid RAG "
            "context below."
        )

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful agricultural assistant specializing in Tamil Nadu paddy schemes "
                    "from the TNAU Agritech Portal. Answer the user's question accurately using ONLY "
                    "the provided context. If the answer is not in the context, say you do not have "
                    "that detail in the retrieved data."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# --- Sidebar Controls ---
api_key = os.getenv("OPENAI_API_KEY", "")

st.sidebar.title("Hybrid RAG Controls")
model_name = st.sidebar.text_input("OpenAI Model", value="gpt-4o-mini")

st.sidebar.subheader("Retrieval Toggles")
use_vector = st.sidebar.toggle("Enable Vector Retrieval (RAG)", value=True)
use_kg = st.sidebar.toggle("Enable Knowledge Graph Enrichment", value=True)
show_sources = st.sidebar.toggle("Show Retrieved Sources & Graph Triples", value=True)
top_k = st.sidebar.slider("Vector Top-K Chunks", min_value=1, max_value=8, value=4)

if st.sidebar.button("Re-scrape TNAU Website"):
    with st.spinner("Scraping TNAU Agritech Portal..."):
        scrape_tnau_schemes()
        st.cache_resource.clear()
    st.sidebar.success("Updated data/schemes.md and rebuilt index!")

# --- Main UI ---
st.title("🌾 Tamil Nadu Paddy Schemes Chatbot")
st.caption(
    "Powered by Hybrid RAG (FAISS Vector Search + NetworkX Knowledge Graph) over TNAU Agritech Portal"
)

if not api_key:
    st.warning("`OPENAI_API_KEY` was not found in `.env`. Answers will not generate until it is set.")

pipeline = load_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_sources and msg.get("retrieval"):
            with st.expander("Inspect Hybrid RAG Retrieval"):
                if msg["retrieval"]["kg_facts"]:
                    st.markdown("**Knowledge Graph Facts:**")
                    for fact in msg["retrieval"]["kg_facts"]:
                        st.markdown(f"- `{fact}`")
                if msg["retrieval"]["vector_hits"]:
                    st.markdown("**Vector Search Chunks:**")
                    for hit in msg["retrieval"]["vector_hits"]:
                        st.markdown(f"**Chunk {hit['chunk_id']}** (score: `{hit['score']:.3f}`)")
                        st.info(hit["content"])

if prompt := st.chat_input("Ask about TN paddy schemes, subsidies, eligibility, or officials..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving & generating..."):
            retrieval = pipeline.retrieve(
                prompt,
                use_vector=use_vector,
                use_kg=use_kg,
                top_k=top_k,
            )
            answer = generate_answer(prompt, retrieval["context"], api_key, model_name)
            st.markdown(answer)

            if show_sources:
                with st.expander("Inspect Hybrid RAG Retrieval"):
                    if retrieval["kg_facts"]:
                        st.markdown("**Knowledge Graph Facts:**")
                        for fact in retrieval["kg_facts"]:
                            st.markdown(f"- `{fact}`")
                    if retrieval["vector_hits"]:
                        st.markdown("**Vector Search Chunks:**")
                        for hit in retrieval["vector_hits"]:
                            st.markdown(f"**Chunk {hit['chunk_id']}** (score: `{hit['score']:.3f}`)")
                            st.info(hit["content"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "retrieval": retrieval,
    })