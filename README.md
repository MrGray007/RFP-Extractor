# 🧠 RFP Data Extraction using Retrieval-Augmented Generation (RAG)

## 📘 Overview
This project implements a **Retrieval-Augmented Generation (RAG)** pipeline designed to **automatically extract structured data from RFP (Request for Proposal) documents**. It combines document parsing, semantic search, and large language model (LLM) inference to deliver precise, structured outputs in JSON format.

### 🔍 What It Does
1. **Loads Documents** – Supports both PDF and HTML files using loaders like `PDFPlumberLoader` and `BeautifulSoup`.  
2. **Embeds and Indexes Data** – Converts text into vector embeddings using **HuggingFace (`all-MiniLM-L6-v2`)**, and builds a **FAISS vector store** for fast semantic retrieval.  
3. **Retrieves Relevant Context** – Uses **Maximum Marginal Relevance (MMR)** search to fetch the most relevant, diverse document chunks.  
4. **Extracts Structured Data** – Prompts an LLM to extract key fields defined in `fields_details`, returning a well-structured **JSON object**.  
5. **Saves Results** – Exports the extracted data to JSON files for downstream use.

---

## 🧰 Tech Stack

| Category | Technology Used |
|-----------|------------------|
| Programming Language | Python 3.11+ |
| NLP/LLM Framework | LangChain |
| Embeddings | HuggingFace Transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS |
| PDF Parsing | PDFPlumber |
| HTML Parsing | BeautifulSoup |
| JSON Handling | Python JSON module |
| Environment Management | Python-dotenv |
| Notebook Runtime | Jupyter Notebook |

---

## ⚙️ Project Workflow

1. Load documents (PDF/HTML)
2. Generate embeddings with HuggingFace
3. Build FAISS vector store
4. Retrieve context using MMR search
5. Extract structured data with LLM
6. Save JSON output

---

## 🧩 Folder Structure

```
project_root/
│
├── final_version.ipynb     # Main Jupyter Notebook
├── requirements.txt         # Dependency file
├── Bid1 and Bid2/            # Folder for PDF/HTML input files
├── output/                  # Folder for extracted JSON outputs
└── .env                     # Environment variables (API keys, etc.)
```

---

## 💻 Requirements

Before running the notebook or script, make sure you have:

- Python 3.11 or higher  
- Groq API key or equivalent LLM provider credentials  
- FAISS and HuggingFace libraries installed
- HuggingFace API key  

### 📦 Install Dependencies
```bash
pip install -r requirements.txt
```

Typical dependencies:
```txt
langchain
faiss-cpu
transformers
pdfplumber
beautifulsoup4
python-dotenv
tqdm
```

---

## 🚀 How to Run


### 1️⃣ Prepare Your Environment
Create a `.env` file and add your API key:
```
HF_TOKEN=your_huggingface_api_key
LANGSMITH_API_KEY=your_langsmith_api_key
GROQ_API_KEY=your_groq_api_key
```

### 2️ Add Input Files
Place your PDF or HTML documents in the `data/` folder.

### 3️ Run the Notebook or Script
```bash
jupyter notebook final_version.ipynb
```
Execute all cells in order — the final cell will generate structured JSON outputs in the `output/` directory.
```bash
Script final_version_data_extractor.py

```
Run the Script - the Script will generate structured JSON outputs in the `output/` directory


---

## 📊 Output Format

```json
{
"Bid Number": "JA-207652/168884",
"Title": "Student and Staff Computing Devices",
"Due Date": "2024-07-09T15:00:00-04:00",
"Bid Submission Type": "Email to DGORACLEFDTEAM@DALLASISD.ORG (no fax or manual delivery)",
"Term of Bid": "5-year term",
"Pre Bid Meeting": {
    "Prebid Conference": "2024-06-10T15:00:00-04:00",
    "Questions Due": "2024-06-11T17:00:00-04:00"
}
```
- Output for both the BID is stored in `output_json_files/` directory

---

## 🧠 Future Enhancements
- Integrate additional document types (DOCX, TXT)
- Add support for vector store persistence
- Implement streamlit UI for user-friendly interaction

---

## 👨‍💻 Author
**Mahesh R**  
📧 [mahesh0072004@example.com]

