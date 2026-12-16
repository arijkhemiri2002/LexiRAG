"""Ask LexiRAG a question from the command line.

Usage:
    python scripts/ask.py "Quel est le délai de prescription de droit commun ?"
    python scripts/ask.py --search-only "vices cachés"   # MCP tool only, no LLM
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.mcp_client import MCPToolClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--search-only", action="store_true", help="appeler seulement l'outil MCP")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with MCPToolClient() as client:
        if args.search_only:
            result = client.call_tool("search_legal_articles", {"query": args.question, "top_k": args.top_k})
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        from src.generation.agent import LegalAssistant
        from src.generation.llm import LLMConfigError

        try:
            assistant = LegalAssistant(client)
        except LLMConfigError as exc:
            print(f"[ERREUR] {exc}\nAstuce : --search-only fonctionne sans clé API.")
            return 2
        ans = assistant.ask(args.question)

    print(ans.answer)
    print("\n--- Appels d'outils MCP ---")
    for call in ans.tool_calls:
        print(f"  {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
    print("--- Articles retrouvés ---")
    for s in ans.sources:
        print(f"  • {s['citation']}")
    print(f"Citations vérifiées : {ans.citation_check.verified or '-'}")
    if ans.citation_check.unverified:
        print(f"⚠ Citations NON retrouvées : {ans.citation_check.unverified}")
    if ans.insufficient_evidence:
        print("⚠ Éléments insuffisants : " + " ; ".join(ans.insufficiency_reasons))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
