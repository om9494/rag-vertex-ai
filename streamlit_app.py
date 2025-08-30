import streamlit as st
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai

# ---------------- Project Setup ----------------
PROJECT_ID = "rag-genai-470313"
LOCATION = "us-east4"
DISPLAY_NAME = f"{PROJECT_ID}_rag_corpus"
CORPUS_NAME = None  # will be set later
PATHS = ["gs://rag-demo-bucket-123/legaldoc.pdf"]

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=LOCATION)

# ---------------- Corpus Setup ----------------
@st.cache_resource
def setup_rag():
    embedding_model_config = rag.RagEmbeddingModelConfig(
        vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
            publisher_model="publishers/google/models/text-embedding-004"
        )
    )
    backend_config = rag.RagVectorDbConfig(rag_embedding_model_config=embedding_model_config)

    # Try to get existing corpus or create one
    try:
        corpus = rag.get_corpus(display_name=DISPLAY_NAME)
    except Exception:
        corpus = rag.create_corpus(display_name=DISPLAY_NAME, backend_config=backend_config)
        rag.import_files(
            corpus.name,
            PATHS,
            transformation_config=rag.TransformationConfig(
                chunking_config=rag.ChunkingConfig(chunk_size=512, chunk_overlap=100),
            ),
            max_embedding_requests_per_min=1000,
        )
    return corpus

corpus = setup_rag()

# ---------------- Retrieval Tool ----------------
rag_retrieval_tool = Tool.from_retrieval(
    retrieval=rag.Retrieval(
        source=rag.VertexRagStore(
            rag_resources=[rag.RagResource(rag_corpus=corpus.name)],
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=3)
        ),
    )
)

rag_model = GenerativeModel(
    model_name="gemini-2.0-flash-001",
    tools=[rag_retrieval_tool]
)

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

st.title("💬 PDF RAG Chatbot")
st.write("Ask me anything about your uploaded PDF!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Type your question here..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get bot response
    try:
        response = rag_model.generate_content(prompt)
        if hasattr(response, "text"):
            bot_reply = response.text
        else:
            bot_reply = response.candidates[0].content.parts[0].text
    except Exception as e:
        bot_reply = f"⚠️ Error: {e}"

    # Add bot reply
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})
    with st.chat_message("assistant"):
        st.markdown(bot_reply)
