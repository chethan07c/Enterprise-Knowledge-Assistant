
# Enterprise Knowledge Assistant

A document-based question-answering application that uses **Retrieval-Augmented Generation (RAG)** to answer questions from an employee handbook.

The application retrieves relevant information from a PDF, generates answers using an LLM through the Groq API, and displays the supporting source document and page numbers.

## Key Features

- **PDF Processing:** Extracts text from employee handbook PDF documents.
- **Text Chunking:** Splits documents into smaller overlapping chunks for retrieval.
- **Semantic Embeddings:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to generate document embeddings.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Context-Aware Responses:** Retrieves relevant document content before generating an answer.
- **Query Expansion:** Improves retrieval for selected policy-related terms.
- **LLM Integration:** Uses the Groq API for answer generation.
- **Workflow Orchestration:** Uses LangGraph to coordinate retrieval and answer generation.
- **Structured Output Validation:** Uses Pydantic to validate the generated response structure.
- **Source Tracking:** Displays the source document and relevant page numbers.
- **Out-of-Scope Handling:** Responds when the handbook does not contain sufficient information.

## Architecture

```mermaid
flowchart TD
    subgraph INGESTION["Document Ingestion"]
        A["Employee Handbook PDF"]
        B["PDF Text Extraction"]
        C["LangChain Document Handling and Text Splitting"]
        D["HuggingFace Embeddings"]
        E[("ChromaDB Vector Store")]

        A --> B --> C --> D --> E
    end

    subgraph RUNTIME["Question Answering"]
        F["User Question"]
        G["Streamlit Interface"]
        H["LangGraph Workflow"]
        I["Retrieval Node"]
        J["LangChain Retriever"]
        K["Retrieve Relevant Chunks"]
        L["Generation Node"]
        M["LangChain ChatGroq"]
        N["Groq LLM"]
        O["Pydantic Validation"]
        P["Answer and Source Pages"]

        F --> G --> H
        H --> I
        I --> J
        J --> K
        E --> J
        K --> L
        L --> M --> N --> O --> P
        P --> G
    end


## How It Works

### 1. Document Ingestion
- Loads the employee handbook PDF.
- Extracts text and page metadata using PyPDF.
- Splits extracted text into overlapping chunks.

### 2. Embedding Generation
- Uses the `all-MiniLM-L6-v2` Sentence Transformer model.
- Converts document chunks into numerical vector embeddings.

### 3. Vector Storage and Retrieval
- Stores embeddings and document metadata in ChromaDB.
- Uses semantic similarity search to retrieve relevant content for a user question.

### 4. Answer Generation
- LangGraph orchestrates the retrieval and generation workflow.
- Retrieved content is passed to the Groq-hosted LLM.
- The model is instructed to answer using the available handbook context.
- Pydantic validates the generated response structure.

### 5. User Interface
- Streamlit provides an interactive question-answering interface.
- Displays the generated answer, source document, page numbers, and response time.
- Handles questions that cannot be answered from the handbook.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangChain | Document and LLM integration |
| LangGraph | Workflow orchestration |
| ChromaDB | Vector storage and retrieval |
| Sentence Transformers | Text embeddings |
| Groq API | LLM inference |
| Pydantic | Structured output validation |
| Streamlit | Web application interface |
| PyPDF | PDF text extraction |

## Project Structure

```text
Enterprise-Knowledge-Assistant/
│
├── documents/          # Add your PDF handbook here
├── chroma_db/          # Generated vector database
│
├── agent.py            # LangGraph retrieval and generation workflow
├── app.py              # Streamlit application
├── embeddings.py       # Embedding generation
├── evaluation.py       # Basic RAG evaluation
├── ingest.py           # PDF loading and text chunking
├── schemas.py          # Pydantic response schemas
├── pydantic_test.py    # Pydantic validation example
├── search_test.py      # Vector search testing
├── vector_store.py     # ChromaDB indexing
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The `documents/` and `chroma_db/` folders are created or populated locally. They are not included in this GitHub repository.

## Getting Started

### Prerequisites

- Python 3.10 or later
- A Groq API key
- An employee handbook PDF

### 1. Clone the Repository

```bash
git clone https://github.com/chethan07c/Enterprise-Knowledge-Assistant.git
cd Enterprise-Knowledge-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it in Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API Key

Create a `.env` file in the **parent directory of the project folder**.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your API key or `.env` file to GitHub.

### 5. Add Your PDF Document

Create a `documents` folder inside the project directory.

Place your employee handbook PDF inside it using the expected filename:

```text
documents/
└── Employee-Handbook.pdf
```

### 6. Build the Vector Database

Run:

```bash
python vector_store.py
```

This processes the PDF, generates embeddings, and stores them in ChromaDB.

Run this when creating or rebuilding the vector database. Avoid running it repeatedly on an existing database unless you intend to rebuild it.

### 7. Start the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Evaluation

Run the evaluation script:

```bash
python evaluation.py
```

The evaluation script checks five example scenarios:

- Annual leave policy
- Sick leave policy
- Working hours
- Work-from-home policy
- An unrelated question that should be rejected

The current evaluation uses basic keyword-based checks. It is intended as a simple functional test, not a comprehensive RAG evaluation benchmark.

## Limitations

- Answers depend on the quality and content of the uploaded PDF.
- Retrieval quality depends on document chunking and embedding similarity.
- The application requires a valid Groq API key for answer generation.
- The evaluation script uses basic checks and does not measure all aspects of answer quality.
- The sample employee handbook is a template. Its policy values are placeholders and must not be treated as verified company policies.

## Future Improvements

- Hybrid search combining semantic and keyword retrieval.
- Reranking retrieved document chunks.
- More comprehensive RAG evaluation.
- Improved document support and metadata filtering.
- Deployment with appropriate security and access controls.

---

**Built as a hands-on project to explore Retrieval-Augmented Generation, vector databases, LLM integration, structured outputs, and workflow orchestration.**
