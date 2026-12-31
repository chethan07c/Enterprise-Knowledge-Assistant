
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

project_dir = Path(__file__).resolve().parent

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to existing ChromaDB
vector_store = Chroma(
    collection_name="employee_handbook",
    embedding_function=embeddings,
    persist_directory=str(project_dir / "chroma_db")
)

# Ask a question
query = "casual leave entitlement number of days"

# Retrieve relevant chunks
results = vector_store.similarity_search(
    query,
    k=3
)

# Display results
for i, result in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print(result.page_content)
    print("Metadata:", result.metadata)
