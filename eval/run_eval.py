"""
Golden-set eval for the Digital Twin.

Compares two modes on eval/golden_set.json:
  forced      - the app as deployed: classify_query decides retrieval in code
                (k=8 substantive, k=3 casual, none for small talk/off-topic)
  agent_only  - the old behaviour: the bare AgentExecutor, where the LLM
                alone decides whether to call search_my_files (k=5)

Metrics (see eval/scoring.py for exact rules):
  retrieval rate   - on questions that need the knowledge base, did it search?
  hit-rate@k       - did a chunk from the expected file come back?
  answer correct   - all key facts present and nothing known-wrong
                     (for unanswerable questions: it abstains)
  invented         - answers containing a known-wrong claim
  latency / cost   - measured per answer (LLM tokens via OpenAI callback;
                     embedding cost not included)

Usage (from the repo root):
  python eval/run_eval.py --dry          # routing + retrieval only, ~no cost
  python eval/run_eval.py --limit 1      # one question, both modes
  python eval/run_eval.py --repeats 2    # full run
"""
import argparse
import contextlib
import io
import json
import os
import statistics
import sys
import time
from datetime import datetime

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(REPO_ROOT)  # DATA_FOLDER = "assets/" is relative

from langchain_community.callbacks.manager import get_openai_callback  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

import agent_module.agent as agent  # noqa: E402
from scoring import score_answer, source_hit  # noqa: E402

NO_RETRIEVAL = ("small_talk", "no_retrieval_needed")


def to_messages(history):
    return [HumanMessage(t) if role == "human" else AIMessage(t) for role, t in history or []]


def sources_of(docs):
    return [os.path.basename(d.metadata.get("source", "")) for d in docs]


def forced_retrieval(vs, item):
    """Exactly what the forced-retrieval wrapper searches, without the LLM."""
    route = agent.classify_query(item["q"])
    if route in NO_RETRIEVAL:
        return route, False, []
    query = agent.build_retrieval_query(item["q"], to_messages(item.get("history")))
    k = agent.SUBSTANTIVE_K if route == "substantive" else agent.CASUAL_K
    return route, True, sources_of(vs.similarity_search(query, k=k))


def agent_only_retrieval(vs, steps):
    """Which files the search_my_files tool returned, if the LLM called it."""
    calls = [a for a, _ in steps if getattr(a, "tool", "") == "search_my_files"]
    found = []
    for action in calls:
        query = action.tool_input.get("query") if isinstance(action.tool_input, dict) else action.tool_input
        found += sources_of(vs.similarity_search(str(query), k=5))
    return bool(calls), found


def run_mode(mode, vs, executor, items, repeats, log_file=None):
    rows = []
    for item in items:
        for r in range(repeats):
            inputs = {"input": item["q"], "chat_history": to_messages(item.get("history"))}
            start = time.time()
            error = None
            with get_openai_callback() as cb, contextlib.redirect_stdout(io.StringIO()):
                try:
                    response = executor.invoke(inputs)
                except Exception as e:  # e.g. DuckDuckGo timeout: the app would show "Error: ..."
                    error = f"{type(e).__name__}: {e}"[:300]
                    response = {"output": "", "intermediate_steps": []}
            latency = time.time() - start
            answer = response["output"]

            if mode == "forced":
                route, searched, srcs = forced_retrieval(vs, item)
                tool_called, tool_srcs = agent_only_retrieval(vs, response.get("intermediate_steps", []))
                searched, srcs = searched or tool_called, srcs + tool_srcs
            else:
                route = None
                searched, srcs = agent_only_retrieval(vs, response.get("intermediate_steps", []))

            row = {
                "id": item["id"], "kind": item["kind"], "mode": mode, "repeat": r,
                "route": route, "searched": searched,
                "hit": source_hit(srcs, item["sources"]) if item["sources"] else None,
                "latency_s": round(latency, 2), "tokens": cb.total_tokens,
                "cost_usd": cb.total_cost, "answer": answer, "error": error,
            }
            row.update(score_answer(answer, item))
            if error:
                row["correct"] = False
            if log_file:
                log_file.write(json.dumps(row) + "\n")
                log_file.flush()
            rows.append(row)
            flag = "OK " if row["correct"] else "BAD"
            print(f"  [{mode:10}] {item['id']:3} {flag} searched={searched!s:5} hit={row['hit']!s:5} "
                  f"{latency:4.1f}s  {row['missing_facts'] or ''}{row['invented'] or ''}{' ERROR ' + error if error else ''}", flush=True)
    return rows


def pct(xs):
    xs = [x for x in xs if x is not None]
    return f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "n/a"


def summarize(rows, items):
    by_id = {i["id"]: i for i in items}
    out = {}
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        need = [r for r in rs if by_id[r["id"]]["should_retrieve"]]
        out[mode] = {
            "answers": len(rs),
            "retrieval_rate_when_needed": pct([r["searched"] for r in need]),
            "hit_rate": pct([r["hit"] for r in rs if r["hit"] is not None]),
            "answer_correct": pct([r["correct"] for r in rs]),
            "correct_on_answerable": pct([r["correct"] for r in rs if not by_id[r["id"]].get("abstain")]),
            "correct_on_unanswerable": pct([r["correct"] for r in rs if by_id[r["id"]].get("abstain")]),
            "answers_with_invented_claim": sum(1 for r in rs if r["invented"]),
            "errors": sum(1 for r in rs if r.get("error")),
            "avg_latency_s": round(statistics.mean(r["latency_s"] for r in rs), 2),
            "avg_tokens": round(statistics.mean(r["tokens"] for r in rs)),
            "avg_cost_usd": round(statistics.mean(r["cost_usd"] for r in rs), 5),
            "total_cost_usd": round(sum(r["cost_usd"] for r in rs), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["forced", "agent_only", "both"], default="both")
    ap.add_argument("--repeats", type=int, default=1, help="runs per question (temperature is 0.7)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry", action="store_true", help="routing + forced retrieval only, no LLM answers")
    args = ap.parse_args()

    with open(os.path.join(REPO_ROOT, "eval", "golden_set.json")) as f:
        items = json.load(f)["questions"][: args.limit]

    with contextlib.redirect_stdout(io.StringIO()):
        vs = agent.setup_vectorstore()

    # Routing + retrieval of the forced path is deterministic: compute once.
    routing = []
    for item in items:
        route, searched, srcs = forced_retrieval(vs, item)
        routing.append({
            "id": item["id"], "route": route, "searched": searched,
            "routing_ok": searched == item["should_retrieve"],
            "hit": source_hit(srcs, item["sources"]) if item["sources"] else None,
        })
    print("Routing (classify_query) correct:", pct([r["routing_ok"] for r in routing]))
    print("Forced-retrieval hit-rate@k:", pct([r["hit"] for r in routing if r["hit"] is not None]))
    for r in routing:
        if not r["routing_ok"] or r["hit"] is False:
            print(f"  miss: {r}")
    if args.dry:
        return

    os.makedirs(os.path.join(REPO_ROOT, "eval", "results"), exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = os.path.join(REPO_ROOT, "eval", "results", f"run-{stamp}.json")

    modes = ["forced", "agent_only"] if args.mode == "both" else [args.mode]
    rows = []
    with open(path.replace(".json", ".partial.jsonl"), "w") as log_file:  # survives a crash
        for mode in modes:
            executor = agent.create_agent_system(vs, forced_retrieval=(mode == "forced"))
            rows += run_mode(mode, vs, executor, items, args.repeats, log_file)

    summary = summarize(rows, items)
    print(json.dumps(summary, indent=2))
    with open(path, "w") as f:
        json.dump({"args": vars(args), "routing": routing, "summary": summary, "rows": rows}, f, indent=2)
    os.remove(path.replace(".json", ".partial.jsonl"))
    print("Saved", os.path.relpath(path, REPO_ROOT))


if __name__ == "__main__":
    main()
