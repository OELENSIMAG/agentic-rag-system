# Agentic RAG System

An **Agentic Retrieval-Augmented Generation** system that combines a Gemini LLM with a vector knowledge base to answer questions about big-tech companies and AI. The agent autonomously decides when to search the knowledge base using **function calling**, retrieves relevant document chunks, and generates grounded answers with source citations.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Core Abstractions](#core-abstractions)
- [Ingestion Pipeline](#ingestion-pipeline)
- [RAG Agent Pipeline](#rag-agent-pipeline)
- [Setup & Usage](#setup--usage)
- [Configuration](#configuration)
- [Knowledge Base](#knowledge-base)

---

## Architecture Overview

### High-Level System Architecture

```mermaid
graph TB
    subgraph User
        CLI["CLI Interface<br/>(agent/main.py)"]
    end

    subgraph Agent Layer
        AGENT["GeminiRAGAgent"]
        MEM["Conversation Memory"]
        SYS["System Prompt"]
    end

    subgraph External APIs
        GEMINI["Gemini 2.5 Flash<br/>(Google AI)"]
        VOYAGE["VoyageAI<br/>(Embeddings)"]
    end

    subgraph Core Layer
        EMB["EmbeddingInterface"]
        VDB["VectorDBInterface"]
        SPL["SplitterInterface"]
    end

    subgraph Storage
        CHROMA["ChromaDB<br/>(Persistent)"]
        DOCS["Markdown Documents<br/>(big_tech_docs/)"]
    end

    CLI --> AGENT
    AGENT --> MEM
    AGENT --> SYS
    AGENT -->|LLM calls| GEMINI
    AGENT -->|embed query| VOYAGE
    AGENT -->|search| CHROMA
    GEMINI -->|function call| AGENT

    EMB -.->|implemented by| VOYAGE
    VDB -.->|implemented by| CHROMA
    SPL -.->|used by| DOCS
```

### Component Interaction Flow

```mermaid
sequenceDiagram
    participant U as User
    participant A as GeminiRAGAgent
    participant G as Gemini LLM
    participant V as VoyageAI
    participant C as ChromaDB

    U->>A: send_message("How much funding did OpenAI raise?")
    A->>A: Append to memory
    A->>G: generate_content(memory + tools)
    G-->>A: function_call: search_knowledge_base(query)
    A->>V: embed(query)
    V-->>A: query_embedding
    A->>C: search(query_embedding, n=5)
    C-->>A: top-5 chunks + metadata
    A->>A: Format results, append to memory
    A->>G: generate_content(memory + tool_result)
    G-->>A: Final text answer
    A-->>U: Answer + Sources
```

---

## Project Structure

```
agentic-rag-system/
├── .env                          # API keys & model config
├── requirements.txt              # Python dependencies
├── README.md
│
├── core/                         # Abstract interfaces + implementations
│   ├── embedding/
│   │   ├── embedding_interface.py    # ABC for embedding engines
│   │   └── voyageai_engine.py        # VoyageAI implementation
│   ├── splitter/
│   │   ├── splitter_interface.py     # ABC for text splitters
│   │   └── markdown_splitter_engine.py  # Markdown header-based splitter
│   └── vectordb/
│       ├── vectordb_interface.py     # ABC for vector databases
│       └── chromadb_engine.py        # ChromaDB implementation
│
├── big_tech_docs/                # Knowledge base (21 markdown files)
│   ├── doc1_openai_funding.md
│   ├── doc2_anthropic_amazon.md
│   ├── ...
│   └── doc21_enterprise_adoption.md
│
├── ingestion/                    # Document ingestion pipeline
│   ├── ingest_docs.py               # Splits, embeds, and stores docs
│   └── chroma_db/                   # Persistent ChromaDB storage
│
├── agent/                        # RAG agent
│   ├── agent_interface.py           # ABC for agents
│   ├── gemini_rag_agent.py          # Gemini-based RAG agent
│   └── main.py                      # CLI entry point
│
└── test/                         # Tests & demos
    ├── test_rag_agent.py
    ├── test_chromadb_engine.py
    ├── test_voyageai_engine.py
    └── ...
```

---

## Core Abstractions

The project follows an **interface-driven design** where each component is defined by an abstract base class, making it easy to swap implementations.

```mermaid
classDiagram
    class SplitterInterface {
        <<abstract>>
        +split(text: str) list
    }

    class EmbeddingInterface {
        <<abstract>>
        +embed(text: str) list~float~
        +embed_batch(texts: list~str~) list~list~float~~
        +get_embedding_dimension() int
        +get_model_info() dict
    }

    class VectorDBInterface {
        <<abstract>>
        +create_collection(name: str)
        +drop_collection(name: str)
        +has_collection(name: str) bool
        +list_collections() list~str~
        +insert(collection_name, ids, embeddings, ...)
        +search(collection_name, query_embeddings, ...) list~dict~
    }

    class AgentInterface {
        <<abstract>>
        +search_knowledge_base(query: str) str
        +send_message(user_input: str) str
        +reset_memory()
        +get_memory() list
    }

    SplitterInterface <|-- MarkdownSplitterEngine
    EmbeddingInterface <|-- VoyageAIEmbedding
    VectorDBInterface <|-- ChromaDBEngine
    AgentInterface <|-- GeminiRAGAgent
```

| Interface | Implementation | Purpose |
|---|---|---|
| `SplitterInterface` | `MarkdownSplitterEngine` | Split markdown by headers (H1/H2/H3) into chunks with metadata |
| `EmbeddingInterface` | `VoyageAIEmbedding` | Generate vector embeddings via VoyageAI API |
| `VectorDBInterface` | `ChromaDBEngine` | Store and search vectors in ChromaDB (persistent or in-memory) |
| `AgentInterface` | `GeminiRAGAgent` | Conversational RAG agent with tool calling and memory |

---

## Ingestion Pipeline

The ingestion pipeline (`ingestion/ingest_docs.py`) processes raw markdown documents into searchable vector embeddings.

```mermaid
flowchart LR
    A["📄 Markdown Files<br/>(big_tech_docs/)"] -->|read| B["✂️ MarkdownSplitterEngine<br/>Split by H1/H2/H3"]
    B -->|chunks + metadata| C["🔢 VoyageAI<br/>embed_batch()"]
    C -->|embedding vectors| D["💾 ChromaDB<br/>upsert()"]

    style A fill:#e1f5fe
    style B fill:#fff3e0
    style C fill:#f3e5f5
    style D fill:#e8f5e9
```

### Steps

1. **Read** — Scan all `.md` files from `big_tech_docs/`
2. **Split** — `MarkdownSplitterEngine` splits each file by header hierarchy (`#`, `##`, `###`), producing chunks that retain header metadata (e.g., `{"Header 1": "OpenAI", "Header 2": "Funding Round"}`)
3. **Embed** — `VoyageAIEmbedding.embed_batch()` generates dense vectors for each chunk (batched to respect API limits)
4. **Store** — `ChromaDBEngine.insert()` upserts chunks with their embeddings, raw text, and metadata into a persistent ChromaDB collection

### Running Ingestion

```bash
python ingestion/ingest_docs.py
```

---

## RAG Agent Pipeline

The agent (`agent/gemini_rag_agent.py`) implements an **agentic loop** where the LLM autonomously decides when to search the knowledge base.

```mermaid
flowchart TD
    START(["User sends message"]) --> APPEND["Append to conversation memory"]
    APPEND --> LLM["Call Gemini LLM<br/>(with tool declarations)"]
    LLM --> CHECK{"Response contains<br/>function_call?"}

    CHECK -->|Yes| EXEC["Execute search_knowledge_base()"]
    EXEC --> EMBED["Embed query via VoyageAI"]
    EMBED --> SEARCH["Search ChromaDB (top-K)"]
    SEARCH --> FORMAT["Format results"]
    FORMAT --> MEM["Append tool call + result to memory"]
    MEM --> LLM

    CHECK -->|No| ANSWER["Extract final text answer"]
    ANSWER --> STORE["Append answer to memory"]
    STORE --> RETURN(["Return answer to user"])

    style START fill:#e8eaf6
    style RETURN fill:#e8f5e9
    style EXEC fill:#fff3e0
    style LLM fill:#fce4ec
```

### Key Features

- **Function Calling** — The LLM receives a `search_knowledge_base` tool declaration. When a factual question is asked, Gemini autonomously calls the tool instead of guessing.
- **Conversation Memory** — Full history is maintained across turns, enabling follow-up questions and contextual answers.
- **Tool Loop** — The agent loops until the LLM produces a final text answer (no more tool calls), supporting multi-step retrieval if needed.
- **Source Citations** — The system prompt instructs the model to list sources on a separate line after each answer.

---

## Setup & Usage

### 1. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install google-genai
```

### 2. Configure Environment

Create a `.env` file at the project root:

```env
VOYAGE_API_KEY="your-voyage-api-key"
EMBEDDING_MODEL="voyage-3.5-lite"
GEMINI_API_KEY="your-gemini-api-key"
GEMINI_MODEL="gemini-2.5-flash"
```

### 3. Ingest Documents

```bash
python ingestion/ingest_docs.py
```

### 4. Run the Agent

```bash
python agent/main.py
```

```
============================================================
  RAG AGENT — gemini-2.5-flash + ChromaDB
  Type 'quit' to exit, 'reset' to clear memory.
============================================================

> How much funding did OpenAI raise?

Agent: OpenAI raised $6.6 billion in its latest funding round, which closed
in October. This round was led by Thrive Capital and included participation
from Microsoft, NVIDIA, SoftBank, and Abu Dhabi's sovereign wealth fund MGX.
The company's post-money valuation after this round reached $157 billion.

Sources: doc1_openai_funding.md, doc11_investment_funding_trends.md
```

### Commands

| Command | Action |
|---|---|
| `reset` | Clear conversation memory |
| `quit` / `exit` / `q` | Exit the agent |

---

## Configuration

| Env Variable | Description | Example |
|---|---|---|
| `GEMINI_API_KEY` | Google AI API key for Gemini | `AIza...` |
| `GEMINI_MODEL` | Gemini model identifier | `gemini-2.5-flash` |
| `VOYAGE_API_KEY` | VoyageAI API key for embeddings | `pa-...` |
| `EMBEDDING_MODEL` | VoyageAI embedding model | `voyage-3.5-lite` |

### Compatible Models

| Model | Function Calling | Text Output |
|---|---|---|
| `gemini-2.5-flash` | ✅ | ✅ |
| `gemini-2.5-pro` | ✅ | ✅ |
| `gemini-2.0-flash` | ✅ | ✅ |
| `gemini-2.0-flash-lite` | ✅ | ✅ |
| `gemma-3-27b-it` | ❌ | ✅ |

> **Note:** Only Gemini models support function calling. Gemma models cannot be used with this agent.

---

## Knowledge Base

The `big_tech_docs/` folder contains 21 markdown articles covering:

| Document | Topic |
|---|---|
| `doc1_openai_funding.md` | OpenAI's funding rounds |
| `doc2_anthropic_amazon.md` | Anthropic & Amazon partnership |
| `doc3_meta_scale_acquisition.md` | Meta's Scale AI acquisition |
| `doc4_databricks_funding.md` | Databricks funding |
| `doc5_microsoft_openai_tensions.md` | Microsoft-OpenAI relationship |
| `doc6_google_ai_strategy.md` | Google's AI strategy |
| `doc7_sam_altman_profile.md` | Sam Altman profile |
| `doc8_nvidia_dominance.md` | NVIDIA GPU market dominance |
| `doc9_ai_market_analysis.md` | AI market analysis |
| `doc10_apple_ai_struggles.md` | Apple's AI challenges |
| `doc11_investment_funding_trends.md` | Investment & funding trends |
| `doc12_executive_moves.md` | Executive movements |
| `doc13_regulatory_landscape.md` | AI regulatory landscape |
| `doc14_patent_innovation.md` | Patent & innovation |
| `doc15_competitive_analysis.md` | Competitive analysis |
| `doc16_startup_ecosystem.md` | AI startup ecosystem |
| `doc17_cloud_wars.md` | Cloud platform competition |
| `doc18_future_predictions.md` | Future AI predictions |
| `doc19_acquisition_targets.md` | Acquisition targets |
| `doc20_international_competition.md` | International AI competition |
| `doc21_enterprise_adoption.md` | Enterprise AI adoption |
