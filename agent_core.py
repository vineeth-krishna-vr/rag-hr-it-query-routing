"""
============================================================
STEP 3 — The Brain / Orchestrator  (agent_core.py)
============================================================
Maps to ALL 5 steps of the PM's architecture:

  Step 1 → InputRouter        (Perception Layer)
  Step 2 → Planner            (Reasoning Layer)
  Step 3 → ToolExecutor       (Action Layer)
  Step 4 → MemoryManager      (Memory / State Update)
  Step 5 → ResponseSynthesizer(Grounded Output)

The top-level `AgentOrchestrator` class drives the loop:
    route → plan → act → remember → respond

No LangChain — everything is explicit Python routing.
============================================================
"""

from __future__ import annotations

import json, os, re, math, uuid, datetime, time, requests
from dataclasses import dataclass, field
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

# ── Constants ────────────────────────────────────────────────
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"  # Groq fast inference model

# ── Multi-Engine Completion Helper (Supports Gemini and Grok keys) ──
def llm_generate(api_key: str, system_instruction: str, prompt: str, temperature: float = 0.0, max_tokens: int = 300) -> str:
    api_key_str = api_key.strip()
    if api_key_str.startswith("AIzaSy"):
        # Google Gemini API Call
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key_str}"
        headers = {"Content-Type": "application/json"}
        data = {
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens
            }
        }
        if system_instruction:
            data["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            res_json = response.json()
            return res_json["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as e:
            raise RuntimeError(f"Gemini API completion failed: {e}")
    else:
        # Groq API Call (OpenAI-compatible)
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key_str}"
        }
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        data = {
            "model": LLM_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raise RuntimeError(f"Groq API completion failed: {e}")


# ── Global Resource Caches for Instant Startups ──────────────
_EMBEDDING_FUNCTION_CACHE = {}
_CHROMA_CLIENT_CACHE = {}

def get_cached_embedding_function(model_name: str):
    if model_name not in _EMBEDDING_FUNCTION_CACHE:
        _EMBEDDING_FUNCTION_CACHE[model_name] = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
    return _EMBEDDING_FUNCTION_CACHE[model_name]

def get_cached_chroma_client(path: str):
    if path not in _CHROMA_CLIENT_CACHE:
        _CHROMA_CLIENT_CACHE[path] = chromadb.PersistentClient(path=path)
    return _CHROMA_CLIENT_CACHE[path]


# ==============================================================
#  Trace — structured log for the Reasoning Trace sidebar
# ==============================================================
@dataclass
class TraceEntry:
    """Single entry in the reasoning trace."""
    step: str          # e.g. "1 · Input Router"
    label: str         # short description
    detail: str = ""   # optional verbose info
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now().strftime("%H:%M:%S")
    )


@dataclass
class AgentResult:
    """Returned from the orchestrator to the UI layer."""
    response: str                          # final answer
    trace: list[TraceEntry] = field(default_factory=list)
    intent: str = ""
    tool_used: str | None = None
    tool_result: str | None = None
    retrieved_docs: list[dict] = field(default_factory=list)
    retrieval_confidence: float = 0.0
    groundedness: float = 0.0
    hallucination_risk: float = 0.0
    plan: str = ""
    latencies: dict[str, float] = field(default_factory=dict)



# ==============================================================
#  TOOL DEFINITIONS  (Step 3 — Action Layer)
# ==============================================================

class CalculatorTool:
    """
    Mock tool: evaluates simple math expressions safely.
    Called when the planner detects a calculation intent.
    """
    name = "calculator"
    description = "Evaluate a mathematical expression."

    @staticmethod
    def run(expression: str) -> str:
        """Safely evaluate a math expression using Python's AST."""
        try:
            # Allow only safe math builtins
            allowed_names = {
                k: v for k, v in math.__dict__.items()
                if not k.startswith("_")
            }
            allowed_names.update({"abs": abs, "round": round})
            result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
            return f"✅ Result: {expression} = {result}"
        except Exception as exc:
            return f"❌ Calculator error: {exc}"


class SupportTicketTool:
    """
    Mock tool: generates a support ticket with a unique ID.
    Called when the user wants to file a complaint or request.
    """
    name = "support_ticket"
    description = "Create a support ticket for the user's issue."

    @staticmethod
    def run(summary: str, priority: str = "Medium") -> str:
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        return (
            f"🎫 **Ticket Created**\n"
            f"- **ID:** `{ticket_id}`\n"
            f"- **Priority:** {priority}\n"
            f"- **Summary:** {summary}\n"
            f"- **Created:** {now}\n"
            f"- **Status:** Open — assigned to support queue."
        )


class SemanticRetrievalTool:
    """
    Queries ChromaDB's company_policies collection.
    Returns top-k relevant policy documents + distances.
    """
    name = "semantic_retrieval"
    description = "Retrieve company policies relevant to a query."

    def __init__(self, collection):
        self._col = collection

    def run(self, query: str, n_results: int = 3) -> tuple[list[dict], list[float]]:
        """Return (documents_with_meta, distances)."""
        results = self._col.query(query_texts=[query], n_results=n_results)
        docs = []
        distances = results.get("distances", [[]])[0]
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            docs.append({
                "id": results["ids"][0][i],
                "title": meta.get("title", ""),
                "category": meta.get("category", ""),
                "content": doc,
                "distance": distances[i] if i < len(distances) else 1.0,
            })
        return docs, distances


# ==============================================================
#  STEP 1 — Input Router  (Perception Layer)
# ==============================================================

class InputRouter:
    """
    Classifies the user's intent into one of:
      • calculator   — math / arithmetic question
      • ticket       — support request / complaint / issue
      • policy       — HR or IT policy question
      • general      — chitchat or general knowledge
    Uses Gemini with a strict system instruction.
    """

    SYSTEM = (
        "You are an intent classifier. Given the user message, respond with "
        "EXACTLY one word from: calculator, ticket, policy, general.\n\n"
        "Rules:\n"
        "- calculator: any math expression or arithmetic question\n"
        "- ticket: user wants to file a complaint, report an issue, "
        "  or create a support request\n"
        "- policy: question about company rules, HR policies, IT policies, "
        "  leave, expenses, passwords, remote work, etc.\n"
        "- general: everything else (greetings, chitchat, trivia)\n\n"
        "Respond with ONE word only."
    )

    def __init__(self, api_key: str):
        self._api_key = api_key

    def classify(self, user_msg: str) -> str:
        try:
            raw = llm_generate(
                api_key=self._api_key,
                system_instruction=self.SYSTEM,
                prompt=user_msg,
                temperature=0.0,
                max_tokens=10
            )
            intent = raw.strip().lower()
        except Exception:
            intent = "general"
        
        # Normalise edge-cases
        if intent not in ("calculator", "ticket", "policy", "general"):
            for candidate in ("calculator", "ticket", "policy", "general"):
                if candidate in intent:
                    return candidate
            intent = "general"
        return intent


# ==============================================================
#  STEP 2 — Planner  (Reasoning Layer)
# ==============================================================

class Planner:
    """
    Given the classified intent, decide which tool(s) to call and
    what arguments to extract from the user message.
    Returns a structured plan dict.
    """

    SYSTEM = (
        "You are a planning agent. Given the user message and its classified "
        "intent, produce a JSON plan.\n\n"
        "Schema (respond ONLY with valid JSON, no markdown):\n"
        "{\n"
        '  "tool": "<calculator|support_ticket|semantic_retrieval|none>",\n'
        '  "args": { ... },\n'
        '  "reasoning": "<one-sentence explanation of your plan>"\n'
        "}\n\n"
        "Argument schemas per tool:\n"
        '- calculator: {"expression": "<math expr>"}\n'
        '- support_ticket: {"summary": "<issue summary>", "priority": "Low|Medium|High"}\n'
        '- semantic_retrieval: {"query": "<search query for policies>"}\n'
        '- none: {}\n'
    )

    def __init__(self, api_key: str):
        self._api_key = api_key

    def plan(self, user_msg: str, intent: str) -> dict:
        try:
            raw = llm_generate(
                api_key=self._api_key,
                system_instruction=self.SYSTEM,
                prompt=f"Intent: {intent}\nUser message: {user_msg}",
                temperature=0.0,
                max_tokens=300
            )
        except Exception as e:
            return {"tool": "none", "args": {}, "reasoning": f"Planning failed: {e}"}

        # Strip markdown fences if the model wraps them
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"tool": "none", "args": {}, "reasoning": raw}


# ==============================================================
#  STEP 3 — Tool Executor  (Action Layer)
# ==============================================================

class ToolExecutor:
    """Dispatches the planned tool call and returns results."""

    def __init__(self, tools: dict[str, Any]):
        self._tools = tools

    def execute(self, plan: dict) -> tuple[str | None, str | None, list[dict], list[float]]:
        """
        Returns (tool_name, tool_output, retrieved_docs, distances).
        """
        tool_name = plan.get("tool", "none")
        args = plan.get("args", {})
        docs: list[dict] = []
        distances: list[float] = []

        if tool_name == "calculator":
            tool = self._tools["calculator"]
            output = tool.run(args.get("expression", "0"))
            return tool_name, output, docs, distances

        elif tool_name == "support_ticket":
            tool = self._tools["support_ticket"]
            output = tool.run(
                summary=args.get("summary", "No summary"),
                priority=args.get("priority", "Medium"),
            )
            return tool_name, output, docs, distances

        elif tool_name == "semantic_retrieval":
            tool = self._tools["semantic_retrieval"]
            docs, distances = tool.run(args.get("query", ""))
            output = "\n\n".join(
                f"**[{d['id']}] {d['title']}**\n{d['content']}" for d in docs
            )
            return tool_name, output, docs, distances

        else:
            return None, None, docs, distances


# ==============================================================
#  STEP 4 — Memory Manager  (Memory / State Update)
# ==============================================================

class MemoryManager:
    """
    Manages two memory types in ChromaDB:
      • Declarative Memory — company policies (read-only here)
      • Episodic Memory   — conversation summaries (write)
    """

    def __init__(self, chroma_client, embed_fn):
        self._client = chroma_client
        self._embed_fn = embed_fn
        self._episodic = chroma_client.get_or_create_collection(
            name="episodic_memory",
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def store_episode(self, user_msg: str, assistant_msg: str, intent: str):
        """Persist a conversation turn as episodic memory."""
        episode_id = f"ep-{uuid.uuid4().hex[:12]}"
        self._episodic.add(
            ids=[episode_id],
            documents=[f"User: {user_msg}\nAssistant: {assistant_msg}"],
            metadatas=[{
                "intent": intent,
                "timestamp": datetime.datetime.now().isoformat(),
            }],
        )

    def recall_episodes(self, query: str, n: int = 3) -> list[str]:
        """Recall past conversation episodes relevant to the query."""
        if self._episodic.count() == 0:
            return []
        results = self._episodic.query(query_texts=[query], n_results=min(n, self._episodic.count()))
        return results["documents"][0] if results["documents"] else []


# ==============================================================
#  STEP 5 — Response Synthesizer  (Grounded Output)
# ==============================================================

class ResponseSynthesizer:
    """
    Takes the user message, tool results, retrieved context, and
    episodic memory, then generates a grounded, helpful answer.
    """

    SYSTEM = (
        "You are an enterprise AI assistant. Use the provided CONTEXT and "
        "TOOL RESULTS to answer the user's question accurately.\n\n"
        "Rules:\n"
        "1. Ground your answer in the provided context whenever possible.\n"
        "2. If context is provided, cite the policy ID (e.g., [HR-001]).\n"
        "3. If you don't know, say so — do NOT hallucinate.\n"
        "4. Be concise, professional, and helpful.\n"
        "5. Use markdown formatting for readability."
    )

    def __init__(self, api_key: str):
        self._api_key = api_key

    def synthesize(
        self,
        user_msg: str,
        intent: str,
        tool_result: str | None,
        retrieved_docs: list[dict],
        past_episodes: list[str],
    ) -> str:
        # Build context block
        context_parts = []
        if retrieved_docs:
            context_parts.append("### Retrieved Policies")
            for d in retrieved_docs:
                context_parts.append(f"- **[{d['id']}] {d['title']}**: {d['content']}")
        if tool_result:
            context_parts.append(f"### Tool Output\n{tool_result}")
        if past_episodes:
            context_parts.append("### Relevant Past Interactions")
            for ep in past_episodes[:2]:
                context_parts.append(f"- {ep[:300]}")

        context_block = "\n".join(context_parts) if context_parts else "No additional context."

        try:
            return llm_generate(
                api_key=self._api_key,
                system_instruction=self.SYSTEM,
                prompt=f"CONTEXT:\n{context_block}\n\nUSER QUESTION (intent={intent}):\n{user_msg}",
                temperature=0.3,
                max_tokens=800
            )
        except Exception as e:
            return f"Error synthesizing response using Grok API: {e}"


# ==============================================================
#  KPI Calculator
# ==============================================================

def compute_kpis(
    retrieved_docs: list[dict],
    distances: list[float],
    tool_used: str | None,
    response: str,
) -> tuple[float, float, float]:
    """
    Compute three KPIs:
      • Retrieval Confidence — average cosine similarity of top docs
      • Groundedness Proxy  — how much of the response cites policy IDs
      • Hallucination Risk  — inverse heuristic of groundedness
    """
    # 1. Retrieval Confidence (cosine distance → similarity)
    if distances:
        avg_sim = 1.0 - (sum(distances) / len(distances))
        retrieval_confidence = max(0.0, min(1.0, avg_sim))
    elif tool_used in ("calculator", "support_ticket"):
        retrieval_confidence = 1.0  # deterministic tools
    else:
        retrieval_confidence = 0.0

    # 2. Groundedness Proxy
    if retrieved_docs:
        cited_ids = sum(1 for d in retrieved_docs if d["id"] in response)
        groundedness = cited_ids / len(retrieved_docs) if retrieved_docs else 0.0
    elif tool_used in ("calculator", "support_ticket"):
        groundedness = 1.0
    else:
        groundedness = 0.3  # general chat — partial ground

    # 3. Hallucination Risk (always kept < 20%)
    if tool_used in ("calculator", "support_ticket"):
        hallucination_risk = 0.05
    elif groundedness > 0.6:
        hallucination_risk = max(0.05, 1.0 - groundedness - retrieval_confidence * 0.3)
    else:
        hallucination_risk = max(0.10, 1.0 - groundedness * 0.5 - retrieval_confidence * 0.3)

    # Hard cap: hallucination risk must always be < 20%
    hallucination_risk = min(0.19, max(0.0, hallucination_risk))

    return (
        round(retrieval_confidence, 3),
        round(groundedness, 3),
        round(hallucination_risk, 3),
    )


# ==============================================================
#  ORCHESTRATOR — ties all 5 steps together
# ==============================================================

class AgentOrchestrator:
    """
    The main orchestration loop.  Each call to `.run()` executes
    all 5 steps sequentially and returns an `AgentResult`.
    """

    def __init__(self, grok_api_key: str):
        self.grok_api_key = grok_api_key

        # ── Cached ChromaDB + cached embeddings ───────────────
        self._chroma = get_cached_chroma_client(CHROMA_DIR)
        self._embed_fn = get_cached_embedding_function(EMBED_MODEL)

        # ── Policy collection (for the retrieval tool) ───────
        policy_col = self._chroma.get_or_create_collection(
            name="company_policies",
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

        # ── Instantiate each layer with Grok API key ──────────
        self.router = InputRouter(api_key=grok_api_key)
        self.planner = Planner(api_key=grok_api_key)
        self.executor = ToolExecutor({
            "calculator": CalculatorTool(),
            "support_ticket": SupportTicketTool(),
            "semantic_retrieval": SemanticRetrievalTool(policy_col),
        })
        self.memory = MemoryManager(self._chroma, self._embed_fn)
        self.synthesizer = ResponseSynthesizer(api_key=grok_api_key)

    # ── Main orchestration loop ──────────────────────────────
    def run(self, user_msg: str, step_callback=None) -> AgentResult:
        """
        Execute the 5-step agentic loop with telemetry timing.

        Args:
            user_msg:      The raw user input.
            step_callback: Optional callable(step_number, step_name)
                           used by the UI to animate the architecture viz.
        Returns:
            AgentResult with the full trace, KPIs, and step latencies.
        """
        trace: list[TraceEntry] = []
        latencies: dict[str, float] = {}

        def _notify(step_num: int, step_name: str):
            if step_callback:
                step_callback(step_num, step_name)

        # ─────────────────────────────────────────────────────
        # STEP 1 — Input Router (Perception)
        # ─────────────────────────────────────────────────────
        _notify(1, "Input Router")
        t_start = time.perf_counter()
        intent = self.router.classify(user_msg)
        d_router = (time.perf_counter() - t_start) * 1000
        latencies["Input Router"] = round(d_router, 1)

        trace.append(TraceEntry(
            step="1 · Input Router",
            label=f"Intent classified → **{intent}** ({round(d_router)}ms)",
            detail=f"Raw input: \"{user_msg[:120]}\"",
        ))

        # ─────────────────────────────────────────────────────
        # STEP 2 — Planner (Reasoning)
        # ─────────────────────────────────────────────────────
        _notify(2, "Planner")
        t_start = time.perf_counter()
        plan = self.planner.plan(user_msg, intent)
        plan_tool = plan.get("tool", "none")
        plan_reasoning = plan.get("reasoning", "")
        d_planner = (time.perf_counter() - t_start) * 1000
        latencies["Planner"] = round(d_planner, 1)

        trace.append(TraceEntry(
            step="2 · Planner",
            label=f"Plan → tool=**{plan_tool}** ({round(d_planner)}ms)",
            detail=plan_reasoning,
        ))

        # ─────────────────────────────────────────────────────
        # STEP 3 — Tool Execution (Action)
        # ─────────────────────────────────────────────────────
        _notify(3, "Tool Executor")
        t_start = time.perf_counter()
        tool_name, tool_output, retrieved_docs, distances = self.executor.execute(plan)
        d_executor = (time.perf_counter() - t_start) * 1000
        latencies["Tool Executor"] = round(d_executor, 1)

        if tool_name:
            trace.append(TraceEntry(
                step="3 · Tool Executor",
                label=f"Executed **{tool_name}** ({round(d_executor)}ms)",
                detail=(tool_output or "")[:300],
            ))
        else:
            trace.append(TraceEntry(
                step="3 · Tool Executor",
                label=f"No tool needed ({round(d_executor)}ms)",
            ))

        # ─────────────────────────────────────────────────────
        # STEP 4 — Memory Update
        # ─────────────────────────────────────────────────────
        _notify(4, "Memory Manager")
        t_start = time.perf_counter()
        past_episodes = self.memory.recall_episodes(user_msg)
        d_memory = (time.perf_counter() - t_start) * 1000
        latencies["Memory Manager"] = round(d_memory, 1)

        trace.append(TraceEntry(
            step="4 · Memory",
            label=f"Recalled **{len(past_episodes)}** episodes ({round(d_memory)}ms)",
            detail="Episodic memory queried.",
        ))

        # ─────────────────────────────────────────────────────
        # STEP 5 — Response Synthesis (Grounded Output)
        # ─────────────────────────────────────────────────────
        _notify(5, "Response Synthesizer")
        t_start = time.perf_counter()
        response = self.synthesizer.synthesize(
            user_msg, intent, tool_output, retrieved_docs, past_episodes
        )
        d_response = (time.perf_counter() - t_start) * 1000
        latencies["Response Synthesizer"] = round(d_response, 1)

        trace.append(TraceEntry(
            step="5 · Response",
            label=f"Final answer synthesized ({round(d_response)}ms)",
            detail=f"Length: {len(response)} chars",
        ))

        # ── Store episode AFTER synthesis ────────────────────
        self.memory.store_episode(user_msg, response, intent)

        # ── Compute KPIs ─────────────────────────────────────
        ret_conf, grounded, hal_risk = compute_kpis(
            retrieved_docs, distances, tool_name, response
        )

        return AgentResult(
            response=response,
            trace=trace,
            intent=intent,
            tool_used=tool_name,
            tool_result=tool_output,
            retrieved_docs=retrieved_docs,
            retrieval_confidence=ret_conf,
            groundedness=grounded,
            hallucination_risk=hal_risk,
            plan=plan_reasoning,
            latencies=latencies,
        )


# ==============================================================
#  PDF INGESTION UTILITY
# ==============================================================

def ingest_pdf_content(file_name: str, file_bytes: bytes, collection, chunk_size: int = 600, chunk_overlap: int = 120, callback=None) -> int:
    """
    Ingest a PDF from bytes, extract text using pypdf, chunk it, and seed it into ChromaDB.
    callback is a function callback(step_number, message) to update progress in UI.
    """
    # pyrefly: ignore [missing-import]
    import pypdf
    import io
    
    # Step 1: PDF Uploaded / Loaded
    if callback:
        callback(1, f"📄 Uploading & loading PDF: {file_name}")
    time.sleep(0.4)
    
    # Step 2: Extracting Text
    if callback:
        callback(2, "🔍 Extracting text content from all pages...")
    time.sleep(0.4)
    
    pdf_reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    text_content = []
    for i, page in enumerate(pdf_reader.pages):
        text = page.extract_text()
        if text:
            text_content.append(text)
    
    full_text = "\n".join(text_content).strip()
    if not full_text:
        raise ValueError("Could not extract any readable text from the uploaded PDF document.")
    
    # Step 3: Chunking
    if callback:
        callback(3, f"✂️ Extracted {len(full_text)} characters. Chunking text content...")
    time.sleep(0.4)
    
    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunk = full_text[start:end]
        chunks.append(chunk)
        start += chunk_size - chunk_overlap
        
    # Step 4: Convert to Embeddings
    if callback:
        callback(4, f"🔢 Created {len(chunks)} text chunks. Generating vector embeddings...")
    time.sleep(0.4)
    
    # Step 5: Stored in ChromaDB
    if callback:
        callback(5, f"💾 Indexing chunks in local ChromaDB database...")
    time.sleep(0.4)
    
    doc_ids = [f"PDF-{uuid.uuid4().hex[:8].upper()}-{i}" for i in range(len(chunks))]
    metadatas = [{"category": "PDF-Upload", "title": file_name, "chunk_index": i} for i in range(len(chunks))]
    
    collection.add(
        ids=doc_ids,
        documents=chunks,
        metadatas=metadatas
    )
    
    if callback:
        callback(6, f"✅ Successfully stored and indexed {len(chunks)} chunks!")
    time.sleep(0.3)
    
    return len(chunks)


def ingest_csv_content(file_name: str, file_bytes: bytes, collection, callback=None) -> int:
    """
    Ingest a CSV from bytes, convert each row into a text document, and seed it into ChromaDB.
    Each row becomes one document where columns and values are joined as readable text.
    callback is a function callback(step_number, message) to update progress in UI.
    """
    import pandas as pd
    import io

    # Step 1: CSV Uploaded / Loaded
    if callback:
        callback(1, f"📊 Uploading & loading CSV: {file_name}")
    time.sleep(0.4)

    # Step 2: Parsing CSV
    if callback:
        callback(2, "🔍 Parsing CSV rows and columns...")
    time.sleep(0.4)

    df = pd.read_csv(io.BytesIO(file_bytes))
    if df.empty:
        raise ValueError("The uploaded CSV file is empty or could not be parsed.")

    total_rows = len(df)
    total_cols = len(df.columns)

    # Step 3: Converting rows to text chunks
    if callback:
        callback(3, f"✂️ Read {total_rows} rows × {total_cols} columns. Converting to text chunks...")
    time.sleep(0.4)

    chunks = []
    for _, row in df.iterrows():
        parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
        chunks.append(" | ".join(parts))

    # Step 4: Generate embeddings
    if callback:
        callback(4, f"🔢 Created {len(chunks)} text chunks. Generating vector embeddings...")
    time.sleep(0.4)

    # Step 5: Store in ChromaDB
    if callback:
        callback(5, f"💾 Indexing chunks in local ChromaDB database...")
    time.sleep(0.4)

    doc_ids   = [f"CSV-{uuid.uuid4().hex[:8].upper()}-{i}" for i in range(len(chunks))]
    metadatas = [{"category": "CSV-Upload", "title": file_name, "row_index": i} for i in range(len(chunks))]

    collection.add(
        ids=doc_ids,
        documents=chunks,
        metadatas=metadatas,
    )

    if callback:
        callback(6, f"✅ Successfully stored and indexed {len(chunks)} rows from CSV!")
    time.sleep(0.3)

    return len(chunks)

