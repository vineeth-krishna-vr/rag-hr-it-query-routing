# Architecture

How a query moves through the system, and where each piece lives.

## Request flow

```text
User query
   |
   v
Input Router ---- classifies intent (HR, IT, calculation, general)
   |
   v
Planner --------- decides which tool should handle it, and why
   |
   v
Tool Executor --- semantic_retrieval | support_ticket | calculator
   |
   v
Memory Manager -- recalls past episodes, stores this exchange
   |
   v
Response Synthesizer -- final answer, grounded in retrieved documents
   |
   v
AgentResult ----- response + reasoning trace + latencies + quality KPIs
```

## Components

| Component | Responsibility |
| --- | --- |
| Input Router | Classifies the incoming query's intent |
| Planner | Chooses the tool (if any) and records the reason |
| Tool Executor | Runs `semantic_retrieval`, `support_ticket`, or `calculator` |
| Memory Manager | Recalls relevant past episodes from ChromaDB; stores each new exchange |
| Response Synthesizer | Writes the final answer from retrieved documents and tool output |

All orchestration lives in `agent_core.py` — explicit Python routing, no
LangChain. `app.py` is the Streamlit UI on top of it (chat, flow visualizer,
KPI panel, reasoning trace sidebar, PDF/CSV ingestion).

## Data flow

- **Ingestion:** PDF (via pypdf) and CSV (via pandas) files are chunked,
  embedded with SentenceTransformers `all-MiniLM-L6-v2`, and stored in a
  persistent ChromaDB collection (cosine similarity) in a local
  `chroma_db/` folder.
- **Seeding:** `data_setup.py` loads the sample HR/IT policies and episodic
  memory so retrieval works out of the box.
- **Retrieval:** `semantic_retrieval` embeds the query with the same model
  and returns the closest policy chunks for the synthesizer to ground on.
- **LLM:** Groq Llama-3.3-70b by default, with Google Gemini as an
  alternative engine. The key comes from `.env` — never hard-code it.

## Observability

Every run returns an `AgentResult` with:

- the final response,
- a step-by-step reasoning trace (what each component decided),
- per-step latencies,
- quality KPIs: retrieval confidence, groundedness, and hallucination risk.

When an answer looks wrong, check the trace first — it shows whether the
router, planner, retrieval, or synthesizer is the step to fix. See
`docs/example-queries.md` for sample queries and what to check, and
`docs/troubleshooting.md` for common setup issues.
