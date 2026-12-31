# Enterprise Knowledge Assistant

A document-based question-answering application that uses Retrieval-Augmented Generation (RAG) to answer questions from an employee handbook.

## Features

- Loads and extracts text from PDF documents.
- Splits documents into smaller chunks.
- Generates embeddings using Sentence Transformers.
- Stores document embeddings in ChromaDB.
- Retrieves relevant information using semantic search.
- Generates answers using the Groq API.
- Uses LangGraph to orchestrate retrieval and answer generation.
- Validates generated responses using Pydantic.
- Displays answers and source information through Streamlit.
- Rejects questions that cannot be answered from the handbook.

## Technologies Used

- Python
- LangChain
- LangGraph
- ChromaDB
- Sentence Transformers
- Groq API
- Pydantic
- Streamlit
- PyPDF

## Project Structure

```text
Enterprise_Knowledge_Assistant/
│
├── documents/
│   └── Employee-Handbook.pdf
│
├── chroma_db/
│
├── agent.py
├── app.py
├── embeddings.py
├── evaluation.py
├── ingest.py
├── pydantic_test.py
├── schemas.py
├── search_test.py
├── vector_store.py
├── requirements.txt
└── README.md


## Setup Instructions

### 1. Clone the repository

git clone <your-repository-url>
cd Enterprise_Knowledge_Assistant

### 2. Create a virtual environment

python -m venv venv

### 3. Activate the environment

Windows PowerShell:

.\venv\Scripts\Activate.ps1

### 4. Install dependencies

pip install -r requirements.txt

### 5. Configure the API key

Create a .env file in the parent directory of the project.

Add:

GROQ_API_KEY=your_groq_api_key

Never commit your .env file or expose your API key.

### 6. Add the PDF document

Create a documents folder inside the project directory.

Place your employee handbook PDF inside it.

### 7. Build the vector database

python vector_store.py

Run this only when creating or rebuilding the database.

### 8. Start the application

streamlit run app.py

Open the local URL displayed in the terminal.

## Evaluation

Run the evaluation script:

python evaluation.py

The tests cover annual leave, sick leave, working hours, work-from-home policy, and rejection of unrelated questions.

## Important Note

The employee handbook used in this project is a sample template. Some policy values are placeholders and should not be treated as verified company policies.