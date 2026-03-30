# RegulaBot — AI-Powered Regulatory Compliance Gap Analyser

> RAG-based compliance tool that ingests financial regulatory documents, indexes them using vector embeddings, and answers natural language queries identifying compliance gaps between internal policies and regulatory requirements.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![GPT-4o](https://img.shields.io/badge/Model-GPT--4o-412991)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![Regulations](https://img.shields.io/badge/Regulations-GDPR%20%7C%20MiFID%20II%20%7C%20FCA%20%7C%20PCI--DSS%20%7C%20NIST-green)

---

## What It Does

Compliance teams at financial institutions must continuously cross-reference internal security policies against evolving regulatory frameworks. This process is manual, time-consuming, and error-prone. A single missed gap can result in regulatory fines.

RegulaBot automates the gap identification step using **Retrieval-Augmented Generation (RAG)**:

1. Ingests regulatory PDFs and chunks them into overlapping 500-token segments
2. Generates vector embeddings using OpenAI `text-embedding-3-small`
3. Stores embeddings in a local FAISS index (pre-built — queries hit disk, not API)
4. Accepts a natural language compliance query from the user
5. Retrieves the 5 most semantically relevant regulation clauses
6. Passes retrieved clauses + policy text to GPT-4o for structured analysis
7. Returns: **Compliant Areas / Non-Compliant Areas / Recommended Actions**

---

## Demo

![RegulaBot Demo](docs/demo_screenshot.png)

**Query:** *"Does our password policy comply with PCI-DSS authentication requirements?"*

**Policy:** *"Our organisation uses 8-character minimum passwords changed every 90 days. All data in transit uses TLS 1.2."*

**Response:**
```
1. COMPLIANT AREAS
   - TLS 1.2 for data in transit satisfies PCI-DSS v4.0 Requirement 4.2.1
   - Password complexity requirements align with Requirement 8.3.6

2. NON-COMPLIANT AREAS
   - Requirement 8.2.4: Passwords must be changed at least every 90 days (not met)
   - Requirement 8.2.5: Password history (last 4 passwords) not mentioned
   - Requirement 8.2.6: Account lockout after 6 failed attempts not addressed

3. RECOMMENDED ACTIONS
   - [Critical] Implement password history policy — retain last 4 passwords
   - [High] Add account lockout mechanism after 6 failed login attempts
   - [Medium] Document session timeout policy (Requirement 8.2.8)
```

---

## Architecture

```
RegulaBot/
├── ingestion.py      # PDF loading + LangChain chunking (500 tokens, 50 overlap)
├── vectorstore.py    # OpenAI embeddings → FAISS IndexFlatL2 → saved to disk
├── query_engine.py   # RAG pipeline — retrieve → prompt → GPT-4o → structured response
├── app.py            # Streamlit web UI
├── regulations/      # Source PDFs (5 regulations)
└── indexes/          # Pre-built FAISS indexes (one per regulation)
```

**Four-stage pipeline: Ingest → Embed → Retrieve → Generate**

---

## Regulations Indexed

| Regulation | Coverage |
|---|---|
| GDPR (2018) | 99 articles — data protection and privacy obligations |
| MiFID II | Markets in Financial Instruments — investor protection, reporting |
| FCA SYSC 13 | Senior Management Arrangements — operational risk and IT security |
| PCI-DSS v4.0 | Payment Card Industry — 12 security requirements |
| NIST CSF v2.0 | Cybersecurity Framework — Identify, Protect, Detect, Respond, Recover |

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF Processing | `PyPDF2` |
| Text Chunking | `LangChain RecursiveCharacterTextSplitter` |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims) |
| Vector Search | `FAISS` IndexFlatL2 — exact nearest-neighbour |
| LLM Analysis | `GPT-4o` (temperature=0.2 for consistent output) |
| Web Interface | `Streamlit` |
| Key Management | `python-dotenv` — never hardcoded |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/RegulaBot.git
cd RegulaBot

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your OpenAI API key
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-your-key-here
```

---

## Usage

**Step 1 — Place regulation PDFs in the `regulations/` folder:**
```
regulations/
├── gdpr.pdf
├── mifid_ii.pdf
├── fca_sysc_13.pdf
├── pci_dss_v4.pdf
└── nist_csf_v2.pdf
```

**Step 2 — Build indexes (one-time, ~$0.08 total API cost):**
```bash
python vectorstore.py pci_dss_v4
python vectorstore.py gdpr
python vectorstore.py mifid_ii
python vectorstore.py fca_sysc_13
python vectorstore.py nist_csf_v2
```

**Step 3 — Launch the web app:**
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Cost

| Action | Cost |
|---|---|
| Index all 5 regulations (one-time) | ~$0.08 |
| Each compliance query | ~$0.01–$0.03 |
| Full demo session (20 queries) | ~$0.40 |

Indexes are built once and saved to disk. Subsequent queries only call GPT-4o.

---

## Compliance Standards

- GDPR (EU) 2016/679
- MiFID II Directive 2014/65/EU
- FCA Senior Management Arrangements (SYSC 13)
- PCI-DSS v4.0
- NIST Cybersecurity Framework v2.0

---

## Author

**MSc Computer Networking & Cybersecurity**
London Metropolitan University

---

*Part of a 5-project cybersecurity portfolio targeting financial institution security roles.*
