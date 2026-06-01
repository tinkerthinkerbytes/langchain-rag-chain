# LangChain RAG Chain

RAG pipeline over a synthetic SOC document corpus, built with LangChain's LCEL (LangChain Expression Language). Same corpus and Chroma vector store as [rag-pipeline](https://github.com/tinkerthinkerbytes/rag-pipeline) — two implementations of the same pattern.

**Stack:** LangChain LCEL · `langchain-chroma` · OpenAI `text-embedding-3-small` · `gpt-4.1-nano` · Python

## Architecture

```
corpus/ (.md files)
      │
      ▼
  [ingest.py]
  • RecursiveCharacterTextSplitter — 500 chars, 50-char overlap
  • text-embedding-3-small embeddings via OpenAIEmbeddings
  • Persisted to Chroma via Chroma.from_documents()
      │
      ▼
  [chain.py — LCEL]
  • vectorstore.as_retriever() → top-k chunks
  • ChatPromptTemplate injects context + question
  • ChatOpenAI (gpt-4.1-nano)
  • StrOutputParser  →  str
  • or with_structured_output(GroundedResponse)  →  Pydantic object
```

## Setup

```bash
pip install -r requirements.txt
```

Create `.env` — on Windows (PowerShell):
```powershell
'OPENAI_API_KEY=sk-your-key-here' | Out-File -FilePath .env -Encoding utf8
```
On Mac/Linux:
```bash
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

## Usage

```bash
# Ingest corpus (once, or after changes to corpus/)
python main.py ingest

# Query — plain text response
python main.py query "What are the containment steps for a malware-infected endpoint?"

# Query — structured output (returns typed GroundedResponse with answer + sources_used)
python main.py query "What MFA methods are permitted?" --structured

# Adjust retrieval depth
python main.py query "What is the SLA for Severity 1?" --top-k 5
```

## Design Notes

**Chunking:** `RecursiveCharacterTextSplitter` with `chunk_size=500`, `chunk_overlap=50`. Tries separators `\n\n` → `\n` → ` ` in order. The 50-char overlap reduces hard boundary splits compared to Build 1's custom chunker.

**Chain:** LCEL composes retrieval, formatting, prompting, and generation with the `|` operator. Both chains share the same pipeline shape — the structured variant replaces `StrOutputParser` with `ChatOpenAI.with_structured_output(GroundedResponse)`, returning a typed Pydantic object instead of a raw string.

**Retrieval:** `vectorstore.as_retriever(search_kwargs={"k": top_k})`. Default `top_k=3`.

**Generation:** `gpt-4.1-nano`, `temperature=0.1` (plain), `temperature=0` (structured). System prompt constrains output to retrieved context only.

## Known Limitations

| Limitation | Threshold | Mitigation |
|---|---|---|
| Chroma in-process | ~100k chunks | Migrate to Chroma server mode or pgvector |
| No reranking | Cosine similarity is a blunt first-pass | Cross-encoder reranker as second-stage filter |
| Fixed `top_k` | Deep queries may need more context | Adaptive `top_k` based on distance distribution |
| No retrieval logging | Chunks are not logged per query | Wrap retriever with a logging callback |

## Corpus

Six synthetic SOC documents — fabricated for demonstration, no real data.

| File | Type | Content |
|---|---|---|
| `incident_001.md` | Incident report | Phishing campaign, credential harvesting |
| `incident_002.md` | Incident report | Cobalt Strike beacon, Severity 1 |
| `policy_access_control.md` | Policy | MFA requirements, least privilege, access reviews |
| `policy_incident_response.md` | Policy | Severity tiers, SLAs, escalation paths |
| `runbook_phishing.md` | Runbook | Phishing triage, containment, evidence collection |
| `runbook_malware.md` | Runbook | Malware containment, forensics, remediation |
