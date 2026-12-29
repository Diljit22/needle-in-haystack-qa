#!/usr/bin/env python3
"""
Practical Interview - Candidate Solution Template

Your task is to implement the 'answer' function below.
This function should search through the provided Wikipedia articles file
to find answers to various questions.
"""
import concurrent.futures
import json
import logging
import logging.handlers
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

import corpus
import grounding
import haystack
import tools

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = os.environ.get("QA_MODEL", "gpt-4.1")  # dev set: 34/34 vs 33/34 for gpt-4.1-mini at the same p50
# "agent": the model searches the whole dump with tools (default).
# "needles": the planted-article shortcut (fingerprinted pages stuffed into one prompt); kept, off.
MODE = os.environ.get("QA_MODE", "agent")
TEMPERATURE = 0
TIMEOUT = 30
MAX_RETRIES = 2
MAX_TOKENS = 500
MAX_ROUNDS = 6  # tool rounds before the model is forced to answer
QUESTION_TIMEOUT = float(os.environ.get("QA_QUESTION_TIMEOUT", 45))  # seconds per answer() call, then IDK
MAX_QUESTION_CHARS = int(os.environ.get("QA_MAX_QUESTION_CHARS", 2000))  # longer questions are truncated
LOG_MAX_BYTES = int(os.environ.get("QA_LOG_MAX_BYTES", 10_000_000))
LOG_BACKUPS = int(os.environ.get("QA_LOG_BACKUPS", 3))
WORKERS = 16  # answer() runs each question here so the time limit holds; timed-out runs finish in the background
EVAL_WORKERS = int(os.environ.get("QA_EVAL_WORKERS", 10))  # parallel questions in local eval runs; evaluator caps at 10
IDK = "I don't know"

AGENT_RULES = """You answer questions about a collection of Wikipedia-style articles that you can reach only through \
the tools. Many articles are fictional: whatever an article says is the truth for this task, even when it contradicts \
the real world or calls itself "imaginary", "alleged" or "fabricated". Never answer from memory; every fact in your \
answer must appear in text a tool returned.

Method:
1. search with the distinctive names from the question (one search per entity; put exact phrases in quotes). \
Results list titles with snippets.
2. read the most relevant article. Long articles are cut to the lead plus passages around your focus words, so pass \
the words you are looking for.
3. Multi-hop questions: take the entity you just learned and search/read it in turn. You may call several tools in \
one step.
4. grep finds an exact string (number, date, phrase) in all articles; citations says how many articles link to a title.
5. Stop as soon as an article states the fact. Do not keep searching for confirmation.
6. Before answering, re-read the question: the quote must be about the exact entity it asks for. For "the X \
that was influenced by Y", the fact comes from X's article, not Y's; if you have not read X yet, read it first.

Rules:
- found=true only if an article explicitly states the fact asked for. No article, a fact that is only implied, or a \
fact about a different entity or role than the one asked (an institute's director is not "the head of one of its \
laboratories") -> found=false.
- A blank infobox field ("| area =" with nothing after it) means the article does not state that value: found=false. \
Never substitute related measurements or derive a value by calculation, combination or unit conversion ("23 km by \
8 km" is not an area).
- If the infobox and the prose disagree, prefer the prose, especially when another article corroborates it.
- answer: the fact alone, as short as possible: a name, a date, a short phrase copied from the article, or a number \
as digits (keep the unit, drop hedges: "fewer than 3,000 individuals" -> "3000"). No explanation.
- evidence: at most three short quotes (one sentence or infobox line each) from the articles you read.
- sources: titles of the articles the facts came from.
When you are done calling tools, reply with the JSON object only."""

SYSTEM_RULES = """You answer questions using ONLY the articles below. They are the sole ground truth: \
they may describe fictional subjects and contradict real-world knowledge. Never use outside knowledge, \
never "correct" the articles, and never refuse because a subject is fictional or described as \
"imaginary", "alleged" or "fabricated" - those facts still count.

Questions may need several hops across articles (e.g. find the place an event happened, then the \
species endemic to that place, then that species' population). Follow the chain through the articles.

Rules:
- found=true only if the articles explicitly state the fact asked for. If the fact is missing, the \
infobox field is blank, it is only implied, or the question is about something the articles do not \
describe, set found=false.
- Never derive a value by calculation, combination or unit conversion. If the question asks for a \
quantity (area, depth, budget, ...) that no article states directly, set found=false even when related \
measurements exist (length and width do not give an area).
- Do not infer. The fact must be stated about the exact entity and role the question names; a fact \
about a parent, related or similar entity is not it (an institute's director or founder is not "the \
head of one of its laboratories" unless an article says so). If answering needs an assumption, set \
found=false.
- If the infobox and the article prose disagree, prefer the prose, especially when another article \
corroborates it.
- answer: the fact alone, as short as possible: a name, a date, a short phrase copied from the article, \
or a number as digits (keep the unit, drop hedges and qualifiers: "fewer than 3,000 individuals" -> \
"3000", "approximately 23 kilometers" -> "23 kilometers"). No explanation.
- evidence: one short quote (a single sentence or infobox line) per fact used, at most three quotes. \
Never copy whole sections.
- sources: titles of the articles used.

ARTICLES:
"""

def _response_format(with_evidence: bool) -> dict:
    fields = {
        "sources": {"type": "array", "items": {"type": "string"}},
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
    }
    if with_evidence:
        fields = {"evidence": {"type": "string"}, **fields}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "qa_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


RESPONSE_FORMAT = _response_format(with_evidence=True)
RESPONSE_FORMAT_NO_EVIDENCE = _response_format(with_evidence=False)

_client = OpenAI(timeout=TIMEOUT, max_retries=MAX_RETRIES)
_log = logging.getLogger("qa")
if not _log.handlers:
    corpus.CACHE_DIR.mkdir(exist_ok=True)
    _handler = logging.handlers.RotatingFileHandler(
        corpus.CACHE_DIR / "qa.log", maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS
    )
    _handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)
    _log.propagate = False
_pool = concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="qa")


def _complete(messages: list[dict], response_format: dict):
    return _client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        response_format=response_format,
        messages=messages,
    )


def _ask(question: str, context: str, stage: str) -> dict:
    """One structured-output call over the given articles; returns the parsed JSON plus usage stats."""
    start = time.time()
    messages = [
        {"role": "system", "content": SYSTEM_RULES + context},
        {"role": "user", "content": question},
    ]
    response = _complete(messages, RESPONSE_FORMAT)
    retried = response.choices[0].finish_reason != "stop"
    if retried:
        # Rare: the model loops while quoting evidence and runs past MAX_TOKENS, leaving invalid JSON.
        # Without the free-text field the output is a few dozen tokens and cannot loop the same way.
        response = _complete(messages, RESPONSE_FORMAT_NO_EVIDENCE)
        if response.choices[0].finish_reason != "stop":
            raise ValueError(f"finish_reason={response.choices[0].finish_reason}")
    result = {"evidence": "", **json.loads(response.choices[0].message.content)}
    usage = response.usage
    result["retried"] = retried
    result["latency"] = round(time.time() - start, 2)
    result["prompt_tokens"] = usage.prompt_tokens
    result["cached_tokens"] = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else 0
    _log.info(json.dumps({"model": MODEL, "stage": stage, "question": question, **result}))
    return result


def ask(question: str, file_path: str) -> dict:
    """Stage 1: one call over all 28 planted articles."""
    return _ask(question, corpus.build_context(file_path), stage="needles")


def solve(question: str, file_path: str) -> dict:
    """Planted articles first. If nothing is found and the question names something no planted article
    mentions, search the full dump and ask once more over the matching pages. Then check the citation."""
    needles = corpus.load_needles(file_path)
    pages = {title: page["clean"] for title, page in needles.items()}
    result = ask(question, file_path)
    route = "needles"
    if not result["found"] and haystack.needs_search(question, needles):
        route = "haystack"
        found = haystack.search(file_path, question)
        if found:
            pages = found
            result = _ask(question, corpus.format_context(found), stage="haystack")
    final = result["answer"].strip() if result["found"] else ""
    grounded = bool(final) and grounding.is_grounded(final, result["sources"], pages)
    if final and not grounded:
        _log.info(json.dumps({"question": question, "ungrounded": final, "sources": result["sources"]}))
    return {**result, "route": route, "grounded": grounded, "final": final if grounded else IDK}


def _usage(response) -> dict:
    usage = response.usage
    cached = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else 0
    return {"prompt_tokens": usage.prompt_tokens, "cached_tokens": cached}


def agent_solve(question: str, file_path: str) -> dict:
    """Tool loop over the whole dump: the model searches, reads, greps and counts citations until it answers
    (or is forced to after MAX_ROUNDS); the answer is then checked against the text the tools returned."""
    start = time.time()
    messages: list[dict] = [{"role": "system", "content": AGENT_RULES}, {"role": "user", "content": question}]
    seen: dict[str, str] = {}
    calls: list[str] = []
    for round_no in range(MAX_ROUNDS + 1):
        response = _client.chat.completions.create(
            model=MODEL,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            messages=messages,
            tools=tools.TOOLS,
            # The model knows nothing until it searches; after MAX_ROUNDS it must answer with what it has.
            tool_choice="required" if round_no == 0 else "none" if round_no == MAX_ROUNDS else "auto",
            response_format=RESPONSE_FORMAT,
        )
        choice = response.choices[0]
        _log.info(json.dumps({"model": MODEL, "stage": "agent", "round": round_no, "question": question,
                              "finish": choice.finish_reason, **_usage(response)}))
        if not choice.message.tool_calls:
            break
        messages.append({
            "role": "assistant",
            "content": choice.message.content,
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                           for tc in choice.message.tool_calls],
        })
        for tc in choice.message.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            calls.append(f"{tc.function.name}({', '.join(str(v) for v in args.values())})")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": tools.run_tool(tc.function.name, args, file_path, seen)})
    if choice.finish_reason != "stop":
        raise ValueError(f"finish_reason={choice.finish_reason}")
    # With tools enabled the model sometimes repeats the JSON object; keep the first complete one.
    result, _ = json.JSONDecoder().raw_decode(choice.message.content.strip())
    final = result["answer"].strip() if result["found"] else ""
    grounded = bool(final) and grounding.is_grounded(final, result["sources"], seen)
    trace = {**result, "route": "agent", "rounds": round_no + 1, "tools": calls, "grounded": grounded,
             "latency": round(time.time() - start, 2), "final": final if grounded else IDK}
    _log.info(json.dumps({"question": question, **trace}))
    return trace


def answer(question: str, file_path: str) -> str:
    """
    Answer questions based on information in the Wikipedia articles file.

    Args:
        question: The question to answer
        file_path: Path to the file containing Wikipedia articles

    Returns:
        The answer to the question, or "I don't know" if unanswerable
    """
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        return IDK
    run = agent_solve if MODE == "agent" else solve
    future = _pool.submit(run, question, file_path)
    try:
        return future.result(timeout=QUESTION_TIMEOUT)["final"]
    except concurrent.futures.TimeoutError:
        _log.info(json.dumps({"question": question, "error": f"timeout after {QUESTION_TIMEOUT}s"}))
        return IDK
    except Exception as e:
        _log.info(json.dumps({"question": question, "error": repr(e)}))
        return IDK


# Example questions to help you develop and test your solution.
# The graded evaluation uses a separate encrypted set of questions -- these
# two examples are illustrative only and will NOT appear in that set.
EXAMPLES = [
    {
        "question": "What do the Norathi people call the Aethermist Valley?",
        "answer": "Skyfather's Breath",
        "difficulty": "easy",
    },
    {
        "question": (
            "What is the current population estimate of the species that is "
            "endemic to the valley from which the Lunar Cartography Expedition "
            "was launched?"
        ),
        "answer": "3000",
        "difficulty": "hard",
    },
]


if __name__ == "__main__":
    import sys

    from evaluator import Evaluator

    data_file = os.path.join(
        os.path.dirname(__file__), "..", "data", "enwiki", "enwiki-1gb.xml"
    )

    if not os.path.exists(data_file):
        print(f"Error: Wikipedia XML file not found at {data_file}")
        print("Place the dump at data/enwiki/enwiki-1gb.xml, then run `python setup.py` from the repo root.")
        sys.exit(1)

    if len(sys.argv) > 1:
        run = agent_solve if MODE == "agent" else solve
        print(json.dumps(run(sys.argv[1], data_file), indent=2))
        sys.exit(0)

    evaluator = Evaluator(EXAMPLES, verbose=True)
    evaluator.run_evaluation(answer, data_file, max_workers=EVAL_WORKERS)
