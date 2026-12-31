
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Locate PDF files
project_dir = Path(__file__).resolve().parent
documents_dir = project_dir / "documents"

pdf_files = list(documents_dir.glob("*.pdf"))

# 2. Load PDF documents
documents = []

for pdf_file in pdf_files:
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

print("Total pages loaded:", len(documents))

# 3. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

# 4. Display results
print("Total chunks created:", len(chunks))

for i, chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i + 1}:")
    print(chunk.page_content[:300])
    print("Metadata:", chunk.metadata)
