"""
Load corpus, chunk with LangChain's RecursiveCharacterTextSplitter, embed with
OpenAI, and persist to Chroma via langchain-chroma.

Build 1 contrast — chunking strategy:
  Build 1 uses a custom paragraph-level chunker: split on blank lines first,
  then fall back to sentence boundaries for oversized paragraphs. Every rule
  is explicit Python you can read and debug directly.

  Here, RecursiveCharacterTextSplitter is a LangChain default: it tries
  separators in order ("\n\n" → "\n" → " ") until chunks fit within chunk_size,
  with an overlap window to avoid cutting context mid-thought.

  Trade-off: less control, but the default handles most prose well and removes
  the need to maintain custom splitting logic. chunk_overlap (50 chars) is the
  key lever Build 1 didn't have — it softens hard chunk boundaries at the cost
  of some index redundancy.
"""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBED_MODEL = "text-embedding-3-small"
CHROMA_PATH = ".chroma"
COLLECTION_NAME = "lc_rag_corpus"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def ingest(corpus_dir: str = "corpus") -> None:
    corpus_path = Path(corpus_dir)
    md_files = sorted(corpus_path.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {corpus_dir}/")

    # Load — using LangChain's Document directly rather than a community loader
    # keeps the dependency footprint minimal while still using the framework's types.
    raw_docs = [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name},
        )
        for path in md_files
    ]
    print(f"Loaded {len(raw_docs)} documents from {corpus_dir}/")

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Embed and persist
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_PATH,
    )
    print(f"Stored to Chroma at {CHROMA_PATH}/")
