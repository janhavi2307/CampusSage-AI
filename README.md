# 🎓 CampusSage AI

**A Private, On-Device Academic Knowledge Assistant powered by Local LLMs and Retrieval-Augmented Generation (RAG).**

CampusSage AI allows students to upload academic documents and ask questions in natural language. It retrieves relevant information from the uploaded document and generates answers using a locally running language model.

The goal is to provide a privacy-conscious academic assistant without sending institutional documents to external AI APIs.

## 🚀 Key Features

- **Local AI inference:** Uses Qwen 2.5 1.5B through Ollama.
- **Document processing:** Extracts text and page information from PDF documents.
- **Semantic search:** Uses Sentence Transformers and FAISS to retrieve relevant passages.
- **Hybrid retrieval:** Combines semantic similarity and keyword-based retrieval.
- **Page-aware responses:** Designed to provide supporting page references.
- **Evidence-based answering:** Includes an insufficient-evidence response when relevant information cannot be found.
- **Interactive interface:** Built using Streamlit.
- **Local processing:** Document processing, embeddings and model inference run locally.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| User interface | Streamlit |
| Local LLM | Qwen2.5 1.5B |
| Model runtime | Ollama |
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| PDF extraction | PyMuPDF |
| Data processing | NumPy, Pandas |
| Evaluation | Python, CSV, psutil |

## 🏗️ System Architecture

```text
          Academic PDF Upload
                  |
                  v
          PDF Text Extraction
              (PyMuPDF)
                  |
                  v
          Text Chunking
                  |
                  v
       Sentence Transformer
          (Embeddings)
                  |
                  v
           FAISS Index
                  |
                  v
          Student Question
                  |
                  v
        Hybrid Retrieval
       (Semantic + Keyword)
                  |
                  v
          Relevant Context
                  |
                  v
       Local Qwen2.5 1.5B
             (Ollama)
                  |
                  v
        Grounded Answer
       with Page References
                  |
                  v
          Streamlit Interface
```

## 💻 Installation and Setup

### Prerequisites

- Windows 10/11
- Python 3.12
- Git
- Ollama

### 1. Clone the repository

```bash
git clone https://github.com/janhavi2307/CampusSage-AI.git
cd CampusSage-AI
```

### 2. Create and activate virtual environment

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Download the local language model

```powershell
ollama pull qwen2.5:1.5b
```

### 5. Start Ollama

Make sure the Ollama service is running.

### 6. Launch CampusSage AI

```powershell
streamlit run app.py --server.port 8501
```

Open:

`http://localhost:8501`

## 📄 Document Used

The project was tested with an AI and Data Science syllabus document.

- Total pages: 79
- Pages containing extracted text: 79
- Extracted characters: approximately 300,816
- Searchable chunks: 220

## 📊 Evaluation

A test set of 25 questions was prepared:

- 10 easy questions
- 10 hard questions
- 5 unanswerable questions

### Baseline measurements

| Metric | Observed result |
|---|---:|
| Total questions | 25 |
| Average response time | 18.58 seconds |
| Total response time | 464.49 seconds |
| Baseline process memory | 411.73 MB |
| Peak process memory | 550.73 MB |
| Searchable chunks | 220 |
| Strict automated accuracy | 0% |
| Automated unanswerable hallucination flags | 5/5 |

**Evaluation note:** The strict automated evaluator did not award correct answers because of retrieval, keyword-matching and citation issues. Manual inspection also identified incorrect retrievals and unsupported generated content. Three of the five unanswerable responses were semantically appropriate refusals but were incorrectly flagged by the automated abstention detector. Therefore, the automated hallucination result should not be interpreted as a verified manual hallucination rate.

## ⚠️ Current Limitations and Future Improvements

- Improve retrieval accuracy for questions about specific syllabus units.
- Improve page-level citation coverage.
- Improve detection of unsupported information.
- Refine the evaluation system to distinguish correct abstentions from hallucinations.
- Compare retrieval configurations through controlled before-and-after testing.
- Expand testing across different academic documents and subjects.
- Improve response speed and memory efficiency.

## 🔐 Privacy Approach

CampusSage AI is designed for local processing. Uploaded documents, embeddings and inference are processed on the user's laptop. The application does not require a paid external LLM API.

Initial downloads of Ollama models and embedding models require internet access. This project is not independently security-audited, and local execution alone does not guarantee complete data security.

## 🎯 Project Objective

The project explores how small open-source language models and Retrieval-Augmented Generation can support academic learning while reducing the need to send sensitive educational documents to external AI services.

## 👩‍💻 Developer

**Janhavi**

AI and Data Science

GitHub: https://github.com/janhavi2307

---

*Developed as part of the AI and Data Science Internship Assignment.*