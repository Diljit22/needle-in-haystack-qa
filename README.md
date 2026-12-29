# Needle-in-a-haystack Wikipedia QA

Answer questions over a ~1 GB MediaWiki XML dump. `answer(question, file_path)` returns the fact as a short string, or `"I don't know"` when the dump does not state it.

The dump is mostly real Wikipedia, with a smaller set of fictional articles mixed in. Questions can be single-hop, multi-hop across linked articles, or unanswerable (blank fields, missing pages, facts that are only implied). Articles are ground truth even when they contradict the real world.

## Results

Held-out graded set, 130 questions, default agent mode, `gpt-4.1`:

| | |
|---|---|
| Accuracy | **123 / 130 (94.6%)** |
| Easy / medium / hard | 74/79 · 17/17 · 32/34 |
| Per-question latency | p50 **2.78s** · p95 **5.54s** · max 7.63s |
| Wall time | 113.5s for 130 questions (parallel) |
| Exceptions | 0 |

A 34-question development set, written while building the system, scored 34/34. That number is optimistic: the same session wrote the questions and the prompt rules. The graded set above is the one that matters.

## Approach

The model never sees the raw 1 GB file. It searches a local index, reads the articles it needs, and may answer only from text those tools returned.

```
question
   │
   ▼
function-calling loop  (gpt-4.1, at most 6 tool rounds)
   │  search  hybrid: SQLite FTS5/BM25 + literal mmap grep, reciprocal-rank fusion
   │  read    one article by title; redirects followed; long pages cut to lead + focus windows
   │  grep    exact string, hit counts per article
   │  citations  inbound [[wiki links]]
   ▼
strict JSON  {evidence, sources, found, answer}
   │
   ▼
grounding check  numbers and content words must occur in the retrieved text
   │
   ▼
fact  or  "I don't know"
```

Round 0 forces a tool call, because the model knows nothing until it searches. The last round forces an answer. If JSON parsing fails, the call times out, the citation check fails, or `found` is false, `answer()` returns `"I don't know"` and never raises. The evaluator calls `answer()` from several threads at once; the index is opened read-only per call, and the corpus/index build sits behind a lock.

`QA_MODE=needles` keeps an earlier path: one structured-output call over a cached subset of articles, with a full-dump mmap fallback when the question names something that subset does not mention. The default is the tool loop over the whole dump.

Design choices that mattered:

- **Retrieval over stuffing.** The dump does not fit in a prompt. FTS5 gives ranked recall; literal grep catches names BM25 can miss. Reciprocal-rank fusion merges the two lists.
- **Tools over a single hop.** Multi-hop questions need the model to follow a chain (`event → place → species → population`) and re-read the article the question is actually about.
- **Refuse in code, not only in the prompt.** Blank infobox fields, derived quantities (`length × width` is not an area), and answers whose words never appeared in retrieved text all become `"I don't know"`.
- **Stdlib where it is enough.** `xml.etree` streaming, `mmap`, `sqlite3` FTS5, `threading`. No extra search stack.

## Layout

```
src/candidate_solution.py   answer() entry point, agent loop, config
src/index.py                FTS5 build / BM25 search / title lookup
src/tools.py                search, read, grep, citations
src/corpus.py               XML streaming, wikitext cleaning, cache
src/haystack.py             mmap grep, excerpting (needles-mode fallback)
src/grounding.py            citation check
src/dev_eval.py             development-set report
src/dev_questions.json      34-question development set
src/evaluator.py            LLM grader used by the local eval scripts
tests/                      offline tests (mini dump + unit checks)
```

## Setup

Python 3.10+. An OpenAI API key is required to answer questions and to run the grader.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example src/.env
# put your key in src/.env  — never commit this file

mkdir -p data/enwiki
# copy the MediaWiki XML to data/enwiki/enwiki-1gb.xml
python setup.py
```

The XML dump is not in this repository. Offline tests still run without it; two tests skip until the file is present.

The first question builds a SQLite FTS5 index under `cache/` (on the original dump: ~25 s, ~840 MB). Later runs reuse it. Index files are keyed by dump size and mtime.

## Run

```bash
source .venv/bin/activate
pytest tests -q

cd src
python candidate_solution.py
python candidate_solution.py "What do the Norathi people call the Aethermist Valley?"
python index.py "Aethermist Valley"
python dev_eval.py
python dev_eval.py --model gpt-4.1-mini --mode needles
```

`python candidate_solution.py` grades the two inline examples. Passing a question prints the full trace: tools called, rounds, grounding, latency.

Environment overrides: `QA_MODEL` (default `gpt-4.1`), `QA_MODE` (`agent` or `needles`), `QA_QUESTION_TIMEOUT` (default 45s).

## Notes

- Config lives as module constants in `src/candidate_solution.py`: model, temperature 0, timeouts, token limits.
- Every LLM call is appended to `cache/qa.log`.
- `answer()` caps question length, enforces a per-question timeout, and maps any error to `"I don't know"`.
