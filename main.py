"""
LangChain RAG Chain CLI

Commands:
    ingest                      Load corpus docs, chunk, embed, store to Chroma
    query <text>                Run a query through the plain-text LCEL chain
    query <text> --structured   Run through the structured output chain
    query <text> --top-k N      Set number of chunks to retrieve (default: 3)
"""
import argparse

from dotenv import load_dotenv

load_dotenv()


def cmd_ingest(args):
    from src.ingest import ingest
    ingest(corpus_dir=args.corpus)


def cmd_query(args):
    from src.chain import build_chain, build_structured_chain

    if args.structured:
        chain = build_structured_chain(top_k=args.top_k)
        result = chain.invoke(args.query)
        print(f"\nANSWER:\n{result.answer}")
        print(f"\nSources used: {', '.join(result.sources_used)}")
    else:
        chain = build_chain(top_k=args.top_k)
        response = chain.invoke(args.query)
        print(f"\nRESPONSE:\n{response}")


def main():
    parser = argparse.ArgumentParser(
        description="LangChain RAG Chain — SOC document corpus",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Embed corpus and store in Chroma")
    p_ingest.add_argument(
        "--corpus", default="corpus", help="Path to corpus directory (default: corpus)"
    )
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Query the RAG chain")
    p_query.add_argument("query", help="Question to answer")
    p_query.add_argument(
        "--top-k", type=int, default=3, dest="top_k",
        help="Chunks to retrieve (default: 3)",
    )
    p_query.add_argument(
        "--structured", action="store_true",
        help="Use structured output chain (returns typed GroundedResponse)",
    )
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
