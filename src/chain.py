"""
LCEL RAG chains.

Two variants:

  build_chain()            Plain text — returns a str response.
  build_structured_chain() Structured output — returns a GroundedResponse object.

Build 1 contrast — chain assembly:
  Build 1 manually calls the OpenAI embeddings API, queries Chroma directly,
  formats the context string, constructs the messages list, and calls the
  completion endpoint. Each step is a visible function call.

  LCEL (LangChain Expression Language) composes the same pipeline with the |
  operator: each component is a Runnable, and | chains them together into a
  single object you can invoke, stream, or batch without changing the definition.

  Trade-off: LCEL is more concise and composable — swapping the LLM or vector
  store is a one-line change. The cost is abstraction: when something goes wrong,
  you debug through the framework rather than plain Python. For rapid prototyping
  and component swapping, LCEL wins. For full observability and custom control
  flow, Build 1's explicit pattern is easier to reason about.
"""
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .ingest import CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL

MODEL = "gpt-4.1-nano"

PROMPT_TEMPLATE = """\
You are a SOC analyst assistant. Answer the question using ONLY the context below.
Cite the source document filename for every claim you make.
If the context does not contain enough information to answer, say so — do not invent facts.

Context:
{context}

Question: {question}"""


class GroundedResponse(BaseModel):
    """Structured output — typed answer with explicit source list."""
    answer: str = Field(description="Answer grounded in the provided context")
    sources_used: list[str] = Field(description="Source document filenames cited in the answer")


def _get_retriever(top_k: int = 3):
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


def _format_docs(docs) -> str:
    """Format retrieved Document objects into a numbered context block."""
    return "\n\n".join(
        f"[{i}] (source: {doc.metadata.get('source', 'unknown')})\n{doc.page_content}"
        for i, doc in enumerate(docs, 1)
    )


def build_chain(top_k: int = 3):
    """
    Plain-text LCEL chain.

    Pipeline: retriever | format_docs → prompt → llm → StrOutputParser
    Input:  str  (the question)
    Output: str  (the answer)
    """
    retriever = _get_retriever(top_k)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatOpenAI(model=MODEL, temperature=0.1)

    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def build_structured_chain(top_k: int = 3):
    """
    Structured LCEL chain.

    Same pipeline as build_chain() but the LLM step uses with_structured_output()
    instead of StrOutputParser. The model is instructed to return JSON conforming
    to the GroundedResponse schema — no manual JSON parsing required.

    Pipeline: retriever | format_docs → prompt → llm (structured) → GroundedResponse
    Input:  str              (the question)
    Output: GroundedResponse (Pydantic object)
    """
    retriever = _get_retriever(top_k)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatOpenAI(model=MODEL, temperature=0).with_structured_output(GroundedResponse)

    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )
