from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
import vertexai
import logging
import sys
from datetime import datetime

# ---------------- Logging Setup ----------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("vertex_ai_rag.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("vertex-ai-rag")

# ---------------- Project Setup ----------------
PROJECT_ID = "rag-genai-470313"
LOCATION = "us-east4"
display_name = f"{PROJECT_ID}_rag_corpus"
paths = ["gs://rag-demo-bucket-123/legaldoc.pdf"]

logger.info("Initializing Vertex AI...")
vertexai.init(project=PROJECT_ID, location=LOCATION)

# ---------------- Corpus Setup ----------------
logger.info("Creating RAG Corpus...")

embedding_model_config = rag.RagEmbeddingModelConfig(
    vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
        publisher_model="publishers/google/models/text-embedding-004"
    )
)
backend_config = rag.RagVectorDbConfig(rag_embedding_model_config=embedding_model_config)

rag_corpus = rag.create_corpus(
    display_name=display_name,
    backend_config=backend_config,
)
corpus_name = rag_corpus.name
logger.info(f"✓ Corpus created: {corpus_name}")

logger.info("Importing PDF file...")
rag.import_files(
    corpus_name,
    paths,
    transformation_config=rag.TransformationConfig(
        chunking_config=rag.ChunkingConfig(chunk_size=512, chunk_overlap=100),
    ),
    max_embedding_requests_per_min=1000,
)
logger.info("✓ File imported")

# ---------------- Retrieval Tool ----------------
rag_retrieval_tool = Tool.from_retrieval(
    retrieval=rag.Retrieval(
        source=rag.VertexRagStore(
            rag_resources=[rag.RagResource(rag_corpus=corpus_name)],
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=3)
        ),
    )
)

# ---------------- Chat Loop ----------------
rag_model = GenerativeModel(
    model_name="gemini-2.0-flash-001",
    tools=[rag_retrieval_tool]
)

print("\n💬 RAG Chatbot is ready! Ask me questions about your PDF.")
print("Type 'exit' anytime to quit.\n")

while True:
    user_query = input("You: ")
    if user_query.lower() in ["exit", "quit", "q"]:
        print("👋 Exiting chat. Goodbye!")
        break
    
    try:
        # Retrieval + Generation
        response = rag_model.generate_content(user_query)
        print(f"Bot: {response.text if hasattr(response, 'text') else 'No response'}\n")
    except Exception as e:
        print(f"⚠️ Error: {e}\n")

# ---------------- Cleanup ----------------
logger.info("Cleaning up corpus...")
rag.delete_corpus(corpus_name)
logger.info("✓ Corpus deleted")
