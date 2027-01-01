# RAG Pipeline for HR & IT Query Routing

An agentic retrieval-augmented generation (RAG) system that routes HR and IT
queries through a five-step loop: route, plan, act, remember, respond.

Built by [Vineeth Krishna V R](https://github.com/vineeth-krishna-vr), a
B.E. Computer Science and Engineering (Data Science) student at PESCE Mandya.

## How it works

`agent_core.py` contains the full orchestration core — no LangChain, just
explicit Python routing:

1. **Input Router** — classifies the incoming query's intent.
2. **Planner** — decides which tool (if any) should handle it, and why.
3. **Tool Executor** — runs one of the available tools:
   - `semantic_retrieval` — searches company policy documents in ChromaDB
   - `support_ticket` — raises a support ticket with a priority
   - `calculator` — safely evaluates simple math expressions
4. **Memory Manager** — recalls relevant past episodes from ChromaDB and
   stores each new exchange.
5. **Response Synthesizer** — writes the final answer grounded in the
   retrieved documents and tool output.

Every run returns an `AgentResult` with the response, a step-by-step
reasoning trace, per-step latencies, and quality KPIs (retrieval confidence,
groundedness, hallucination risk).

## Tech stack

- **Embeddings:** SentenceTransformers `all-MiniLM-L6-v2`
- **Vector store:** ChromaDB (persistent, cosine similarity)
- **LLM:** Groq Llama-3.3-70b, with Google Gemini as an alternative engine
- **Ingestion:** PDF (via pypdf) and CSV (via pandas) chunking into ChromaDB
- **UI:** Streamlit, with an animated RAG flow visualizer, live KPI panel,
  reasoning trace sidebar and PDF/CSV ingestion with progress
- **Language:** Python

## Getting started

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your GROQ_API_KEY (or GEMINI_API_KEY)
python data_setup.py   # one-time: seed ChromaDB with sample HR/IT policies
streamlit run app.py
```

You will need an API key for Groq (or Google Gemini). The Streamlit app reads
it from your `.env` file. To use the core directly, pass it to the
orchestrator — never hard-code it:

```python
import os
from agent_core import AgentOrchestrator

agent = AgentOrchestrator(grok_api_key=os.environ["GROQ_API_KEY"])
result = agent.run("How many casual leaves do I get in a year?")
print(result.response)
print(result.intent, result.tool_used)
```

To add your own policy documents, use the ingestion helpers:

```python
from agent_core import ingest_pdf_content, ingest_csv_content

# collection is a ChromaDB collection; file_bytes is the raw file content
ingest_pdf_content("hr-policy.pdf", pdf_bytes, collection)
ingest_csv_content("it-faqs.csv", csv_bytes, collection)
```

The local ChromaDB database is created in a `chroma_db/` folder next to
`agent_core.py` and is not committed to this repository.

## Project structure

```text
app.py             # Streamlit UI: chat, flow visualizer, KPIs, ingestion
agent_core.py      # Router, planner, tools, memory, synthesizer, ingestion
data_setup.py      # One-time ChromaDB seed: sample policies + episodic memory
requirements.txt   # Python dependencies
.env.example       # Template for your API key (copy to .env)
docs/example-queries.md  # Sample HR/IT queries to try, and what to check
docs/troubleshooting.md  # Common setup issues and fixes
docs/architecture.md     # Request flow, components and data flow
```
