"""
============================================================
STEP 2 — Memory Layer  (data_setup.py)
============================================================
Maps to the PM's architecture:
  → Step 4 (Memory / State Update) — seeds the *Declarative Memory*
    (company policies) that the Semantic Retrieval Tool queries at
    run-time.

Run once:
    python data_setup.py

What it does:
  1. Creates (or re-creates) a persistent ChromaDB instance at ./chroma_db
  2. Seeds a "company_policies" collection with 12 dummy HR / IT policies
     using the all-MiniLM-L6-v2 sentence-transformer for embeddings.
  3. Creates an empty "episodic_memory" collection that the orchestrator
     will populate with conversation summaries at run-time.
============================================================
"""


# pyrefly: ignore [missing-import]
import chromadb
from chromadb.utils import embedding_functions
import shutil, os, sys

# ── ChromaDB Persistent Directory ────────────────────────────
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

# ── Embedding Function (local, zero-cost) ────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"


# ==============================================================
#  Seed Data — Company Policies  (Declarative Memory)
# ==============================================================
POLICIES = [
    # ── HR Policies ──────────────────────────────────────────
    {
        "id": "HR-001",
        "category": "HR",
        "title": "Annual Leave Policy",
        "content": (
            "All full-time employees are entitled to 24 days of paid annual "
            "leave per calendar year. Leave must be requested at least 5 "
            "business days in advance through the HR portal. Carry-over of "
            "unused leave is capped at 5 days into the next year."
        ),
    },
    {
        "id": "HR-002",
        "category": "HR",
        "title": "Sick Leave Policy",
        "content": (
            "Employees receive 12 days of paid sick leave per year. A "
            "medical certificate is required for absences exceeding 2 "
            "consecutive days. Unused sick leave does not carry over."
        ),
    },
    {
        "id": "HR-003",
        "category": "HR",
        "title": "Remote Work Policy",
        "content": (
            "Employees may work remotely up to 3 days per week with "
            "manager approval. Remote workers must be available on Slack "
            "during core hours (10 AM – 4 PM). VPN usage is mandatory "
            "when accessing company systems remotely."
        ),
    },
    {
        "id": "HR-004",
        "category": "HR",
        "title": "Expense Reimbursement Policy",
        "content": (
            "Business expenses must be submitted within 30 days of the "
            "transaction via the Finance Portal. Receipts are required for "
            "any expense over $25. Meals during travel are reimbursed up to "
            "$75 per day. Personal expenses are strictly non-reimbursable."
        ),
    },
    {
        "id": "HR-005",
        "category": "HR",
        "title": "Performance Review Policy",
        "content": (
            "Performance reviews are conducted semi-annually in June and "
            "December. Self-assessments must be submitted 2 weeks before "
            "the review meeting. Promotions and salary adjustments are tied "
            "to the December review cycle."
        ),
    },
    {
        "id": "HR-006",
        "category": "HR",
        "title": "Parental Leave Policy",
        "content": (
            "Primary caregivers are entitled to 16 weeks of fully paid "
            "parental leave. Secondary caregivers receive 4 weeks of paid "
            "leave. Leave must be initiated within 12 months of the child's "
            "birth or adoption date."
        ),
    },
    # ── IT Policies ──────────────────────────────────────────
    {
        "id": "IT-001",
        "category": "IT",
        "title": "Password Policy",
        "content": (
            "Passwords must be at least 14 characters and include uppercase, "
            "lowercase, a number, and a special character. Passwords expire "
            "every 90 days. Reusing any of the last 10 passwords is "
            "prohibited. Multi-factor authentication (MFA) is mandatory for "
            "all accounts."
        ),
    },
    {
        "id": "IT-002",
        "category": "IT",
        "title": "Software Installation Policy",
        "content": (
            "Only IT-approved software may be installed on company devices. "
            "Requests for new software must be submitted via the IT Service "
            "Desk. Unauthorized installations will be flagged and removed "
            "within 24 hours."
        ),
    },
    {
        "id": "IT-003",
        "category": "IT",
        "title": "Data Classification Policy",
        "content": (
            "Company data is classified into four tiers: Public, Internal, "
            "Confidential, and Restricted. Confidential and Restricted data "
            "must be encrypted at rest and in transit. Sharing Restricted "
            "data externally requires CISO approval."
        ),
    },
    {
        "id": "IT-004",
        "category": "IT",
        "title": "Incident Response Policy",
        "content": (
            "All security incidents must be reported to the Security "
            "Operations Center (SOC) within 1 hour of detection. The SOC "
            "will triage, classify (P1-P4), and escalate as needed. "
            "Post-incident reviews are mandatory for P1 and P2 events."
        ),
    },
    {
        "id": "IT-005",
        "category": "IT",
        "title": "BYOD Policy",
        "content": (
            "Personal devices may access company email and calendar only "
            "after enrollment in the Mobile Device Management (MDM) system. "
            "Remote wipe capability must be enabled. Jailbroken or rooted "
            "devices are not permitted."
        ),
    },
    {
        "id": "IT-006",
        "category": "IT",
        "title": "Backup & Recovery Policy",
        "content": (
            "All production systems are backed up daily with 30-day "
            "retention. Critical databases use real-time replication. "
            "Disaster recovery drills are conducted quarterly. Recovery "
            "Time Objective (RTO) is 4 hours for Tier-1 systems."
        ),
    },
]


def main():
    """Seed ChromaDB with company policies and create episodic collection."""

    # ── Wipe & recreate for idempotency ──────────────────────
    if os.path.exists(CHROMA_DIR):
        print(f"♻️  Removing existing ChromaDB at {CHROMA_DIR} ...")
        shutil.rmtree(CHROMA_DIR)

    print(f"📦 Creating persistent ChromaDB at {CHROMA_DIR} ...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # ── Embedding function ───────────────────────────────────
    print(f"🔤 Loading embedding model: {EMBED_MODEL} ...")
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )

    # ── 1. Declarative Memory — Company Policies ─────────────
    print("📝 Seeding 'company_policies' collection ...")
    policy_col = client.get_or_create_collection(
        name="company_policies",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    policy_col.add(
        ids=[p["id"] for p in POLICIES],
        documents=[p["content"] for p in POLICIES],
        metadatas=[
            {"category": p["category"], "title": p["title"]} for p in POLICIES
        ],
    )
    print(f"   ✅ Inserted {policy_col.count()} policies.\n")

    # ── 2. Episodic Memory — Conversation History ────────────
    print("🧠 Creating 'episodic_memory' collection ...")
    client.get_or_create_collection(
        name="episodic_memory",
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
    print("   ✅ Episodic memory ready (empty — filled at run-time).\n")

    print("=" * 56)
    print("  🎉  Data setup complete. You can now run:")
    print("       streamlit run app.py")
    print("=" * 56)


if __name__ == "__main__":
    main()
