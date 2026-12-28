# Example queries

A few queries that exercise each path in the agent loop. Run them in the
Streamlit UI (`streamlit run app.py`) or through `AgentOrchestrator.run()`,
then check the reasoning trace and KPI panel to see how the router and
planner handled each one.

## HR policy retrieval

These should route to `semantic_retrieval` and answer from the ingested
policy documents:

- "How many casual leaves do I get in a year?"
- "What is the work-from-home policy?"
- "How do I claim medical reimbursement?"

## IT support

Policy-style IT questions also retrieve from the documents, while a broken
device or access problem should raise a `support_ticket` with a priority:

- "How do I reset my VPN password?"
- "My laptop will not boot — please raise a ticket."
- "I need access to the finance shared drive."

## Calculator

Simple math should go to the `calculator` tool instead of the LLM:

- "What is 18% of 45000?"
- "If I take 3 leaves a month, how many is that in a year?"

## Memory

Ask a follow-up after any answer above — for example "And how many of those
can I carry forward?" — and the Memory Manager should recall the earlier
exchange from ChromaDB when composing the reply.

## What to look at in the result

Every run returns an `AgentResult`. The fields worth checking while testing:

- `intent` and `tool_used` — did the router and planner pick the right path?
- `trace` — the step-by-step reasoning for route, plan, act, remember, respond
- `latencies` — per-step timing, useful for spotting a slow retrieval or LLM call
- quality KPIs — retrieval confidence, groundedness and hallucination risk
