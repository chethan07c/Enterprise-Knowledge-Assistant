
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# 1. Load PDF
project_dir = Path(__file__).resolve().parent
documents_dir = project_dir / "documents"

documents = []

for pdf_file in documents_dir.glob("*.pdf"):
    reader = PdfReader(str(pdf_file))

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file.name,
                        "page": page_number
                    }
                )
            )

# 2. Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

# 3. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 4. Generate embeddings
texts = [chunk.page_content for chunk in chunks]

embeddings = model.encode(texts)

# 5. Display results
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0][:10])
