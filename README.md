# 📄 Document Q&A Assistant – RAG Based AI Chatbot

A Retrieval-Augmented Generation (RAG) based AI application that allows users to upload PDF documents and ask questions about their content. The system retrieves relevant document sections using semantic search and generates answers using Claude AI, with source citations for transparency.

## 🚀 Project Overview

Reading and searching through lengthy documents manually can be time-consuming. This project provides an intelligent document assistant that helps users find information quickly by asking questions in natural language.

Instead of relying on general AI knowledge, the application retrieves relevant information from uploaded documents and generates answers based only on the available document content.

## ✨ Features

- **PDF Document Processing:** Extract text from PDF documents page by page.
- **Smart Text Chunking:** Split documents into smaller overlapping chunks using Recursive Character Text Splitting.
- **Semantic Search:** Retrieve relevant information using vector embeddings and ChromaDB.
- **AI-Powered Answers:** Generate concise answers using Claude AI.
- **Source Citations:** Display document names, page numbers, retrieved text, and similarity scores.
- **Hallucination Control:** Instruct the LLM to answer only from retrieved document excerpts.
- **Relevance Filtering:** Ignore weak search results using a configurable minimum similarity score.
- **Interactive Web Application:** Upload PDFs and ask questions through a Streamlit interface.
- **Command-Line Interface:** Build a knowledge base and ask questions directly through the terminal.
- **Chunk Size Evaluation:** Compare different chunk sizes to identify retrieval settings that work best for sample questions.
- **Offline Testing:** Run automated pipeline tests without an API key or live AI calls.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[Extract Text using PyPDF]
    B --> C[Split Text into Chunks]
    C --> D[Generate Embeddings]
    D --> E[Store Vectors in ChromaDB]

    F[User Question] --> G[Generate Question Embedding]
    G --> H[Semantic Similarity Search]
    E --> H

    H --> I[Retrieve Relevant Chunks]
    I --> J{Relevant Results Found?}
    J -->|No| K[Return Not Found Message]
    J -->|Yes| L[Build Context with Source References]
    L --> M[Claude AI]
    M --> N[Generate Document-Based Answer]
    N --> O[Display Answer and Sources]
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| LangChain | Document processing, text splitting, and RAG pipeline |
| Sentence Transformers | Generate semantic text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector storage and similarity search |
| Claude AI | Context-based answer generation |
| LangChain Anthropic | Claude model integration |
| PyPDF | Extract text from PDF files |
| Streamlit | Interactive web application |
| Pytest | Automated testing |
| Python-dotenv | Environment variable management |

## 📂 Project Structure

```text
doc-qa-assistant/
│
├── app.py                    # Streamlit web application
├── ingest.py                 # Build knowledge base from PDFs
├── ask.py                    # Command-line question answering
├── evaluate.py               # Evaluate retrieval performance
├── config.py                 # Application configuration
├── requirements.txt          # Python dependencies
├── .env.example              # Environment configuration template
├── .gitignore                # Git ignored files
│
├── rag/
│   ├── __init__.py
│   ├── ingest.py             # PDF loading and text chunking
│   ├── store.py              # Embeddings and vector database
│   └── qa.py                 # Retrieval and Claude answer generation
│
├── data/
│   ├── eval_questions.json   # Retrieval evaluation questions
│   └── sample_docs/
│       └── employee_handbook_sample.pdf
│
└── tests/
    └── test_pipeline.py      # Offline pipeline tests
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/doc-qa-assistant.git
cd doc-qa-assistant
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a Virtual Environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API Key

Copy the example environment file.

**Windows**

```bash
copy .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Open `.env` and add your Anthropic API key:

```env
ANTHROPIC_API_KEY=your_anthropic_api_key
```

Do not commit your actual API key to GitHub.

## ▶️ Running the Application

### Option 1: Streamlit Web Application

```bash
streamlit run app.py
```

Steps:

1. Open the Streamlit application in your browser.
2. Upload one or more PDF documents using the sidebar.
3. Click **Build** to process the documents and create the knowledge base.
4. Alternatively, click **Use sample** to load the sample employee handbook.
5. Ask questions about the document content.
6. View the generated answer along with the supporting source references.

Example questions:

- How many earned leave days do I get?
- What is the hotel limit in metro cities?
- What is the notice period after confirmation?
- What is the CEO's favourite food?

The system should return a not-found response when the answer cannot be supported by the retrieved document excerpts.

### Option 2: Command-Line Interface

Build the knowledge base using the sample PDFs:

```bash
python ingest.py
```

Build the knowledge base from your own PDF folder:

```bash
python ingest.py path/to/your/pdfs
```

Ask questions interactively:

```bash
python ask.py
```

Ask a single question:

```bash
python ask.py "How many earned leave days do I get?"
```

## 🔍 RAG Pipeline

The application follows a Retrieval-Augmented Generation workflow.

**1. Document Ingestion**

PDF files are loaded using PyPDF. Text is extracted page by page, and metadata such as document name and page number is retained.

**2. Text Chunking**

Extracted text is divided into smaller chunks using LangChain's RecursiveCharacterTextSplitter.

Chunk overlap helps preserve context between adjacent text sections.

**3. Embedding Generation**

The Sentence Transformers model `all-MiniLM-L6-v2` converts text chunks into numerical vector representations.

**4. Vector Storage**

Generated embeddings and their associated text chunks are stored in ChromaDB for semantic similarity search.

**5. Retrieval**

When a user asks a question, the system searches ChromaDB and retrieves the most relevant chunks based on similarity scores.

**6. Context Construction**

Retrieved excerpts are organized into a context with numbered source references, including document names and page numbers.

**7. Answer Generation**

Claude receives the question and retrieved excerpts and is instructed to generate a short answer using only the supplied document information.

**8. Source Display**

The final answer and supporting source information are displayed to the user.

## 🧪 Evaluation

The project includes a retrieval evaluation script to compare different chunk sizes.

Run:

```bash
python evaluate.py
```

Test custom chunk sizes:

```bash
python evaluate.py --sizes 300 500 800 1200 --k 3
```

The evaluation process:

- Loads the sample PDF documents.
- Retrieves chunks for predefined questions.
- Checks whether expected keywords appear in the retrieved content.
- Calculates the retrieval hit rate for each chunk size.
- Identifies the best-performing chunk size for the evaluation dataset.

This evaluation does not call Claude and can be used to experiment with retrieval settings without additional LLM API costs.

## 🧰 Configuration

The application settings can be customized through the `.env` file.

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Required | API key for Claude |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Claude model used for answer generation |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHROMA_DIR` | `chroma_db` | Local vector database directory |
| `CHUNK_SIZE` | `800` | Number of characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlapping characters between chunks |
| `TOP_K` | `4` | Number of chunks retrieved for a question |
| `MIN_SCORE` | `0.2` | Minimum relevance score for retrieved chunks |

## 🧪 Running Tests

Run the automated tests using:

```bash
pytest -q
```

The tests use lightweight mock implementations for embeddings and the LLM, allowing the pipeline to be tested without external API calls.

## 🎯 Use Cases

- Employee handbook question answering
- Company policy document search
- PDF-based knowledge assistants
- Internal documentation Q&A
- Business document information retrieval
- Research paper exploration

## 🔮 Future Improvements

- Support additional document formats such as DOCX and TXT.
- Improve retrieval with hybrid search combining semantic and keyword search.
- Add reranking to improve the relevance of retrieved chunks.
- Implement conversation memory for follow-up questions.
- Support multiple document collections and user-specific knowledge bases.
- Add authentication and document access control.
- Improve handling of scanned PDFs using OCR.
- Expand evaluation with more questions and retrieval metrics.

## 👨‍💻 Author

**Sharath**

Computer Science Graduate | AI & Automation | RAG and Generative AI

## 📄 License

Add a suitable open-source license, such as the MIT License, if you intend to make this project freely reusable.
