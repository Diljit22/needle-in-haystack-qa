# Practical Interview

## Overview

Implement `answer()` so it can answer questions from a large XML file of fictional Wikipedia-style articles. Return `"I don't know"` when the information is not available.

You are given:

1. A large XML file (`data/enwiki/enwiki-1gb.xml`) of fictional articles
2. A template (`src/candidate_solution.py`) with an `answer()` function and two inline example questions for local testing

## Setup

### Prerequisites

- Python 3.10 or higher
- pip
- An OpenAI API key (required to run the evaluator)

### Installation

Run these from the `candidate/` directory.

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the Wikipedia data file:

```bash
python setup.py
```

This downloads and extracts the ~1GB XML file into `data/enwiki/`.

3. Set your OpenAI API key:
```bash
export OPENAI_API_KEY="REDACTED_OPENAI_KEY"
```
Or create a `.env` file in the `src/` directory:
```
OPENAI_API_KEY="REDACTED_OPENAI_KEY"
```

### Check setup

```bash
cd src && python -c "import evaluator, crypto_utils; print('Setup OK')"
```

If you see import errors, confirm dependencies are installed and the API key is set.

## Project structure

```
candidate/
├── data/
│   ├── enwiki/
│   │   └── enwiki-1gb.xml       # Fictional Wikipedia articles (downloaded by setup)
│   └── encrypted_qa.json        # Encrypted evaluation set (interviewer use)
├── src/
│   ├── candidate_solution.py    # Implement `answer()` here (includes 2 example questions)
│   ├── evaluator.py             # Local evaluation helper
│   ├── crypto_utils.py
│   └── decrypt_and_evaluate.py  # Full evaluation (interviewer use)
├── setup.py
├── requirements.txt
└── README.md
```

## Your task

Implement `answer()` in `src/candidate_solution.py`:

```python
def answer(question: str, file_path: str) -> str:
    """
    Answer questions based on information in the Wikipedia articles file.

    Returns the answer as a string, or "I don't know" if unanswerable.
    """
```

Two example questions are inlined in that file as `EXAMPLES` so you can test locally. They are illustrative only and do not appear in the graded set.

```bash
cd src && python candidate_solution.py
```

When you are done, an interviewer will run the full evaluation against a separate encrypted question set.

## How to run (candidate notes)

Everything runs inside the repo venv (there is no `python` outside it on this machine):

```bash
cd /Users/dilj/needle-in-haystack-practical-main && source .venv/bin/activate && cd src
python decrypt_and_evaluate.py          # full graded evaluation (asks for the password)
python candidate_solution.py            # the two inline examples through the same grader
python candidate_solution.py "In what year was Abraham Lincoln born?"   # one question, full trace
python dev_eval.py [--model gpt-4.1-mini] [--mode needles]              # 34-question dev set + report
pytest ../tests -q                      # offline tests
```

Design (default `QA_MODE=agent`): the model answers through tools over the whole dump: `search` (hybrid: SQLite
FTS5/BM25 + literal grep, rank fusion), `read` (one article by title, redirects followed, long pages cut to the
lead plus passages around the focus words), `grep` (exact string, counts per article) and `citations` (how many
articles link to a title). A function-calling loop (first tool call forced, at most 6 rounds) ends in a
strict-JSON answer that is accepted only if its numbers and words occur in the text the tools returned; otherwise
"I don't know". Model `gpt-4.1` (`QA_MODEL` swaps it). `QA_MODE=needles` keeps the earlier single-prompt shortcut
over the fingerprinted planted pages; it is off by default.

First run on a machine without `cache/`: the FTS5 index over all 20,398 pages is built once (~25 s, 843 MB,
`cache/index_*.sqlite`). It is on disk here, so the first question is warm. Every LLM call is logged to
`cache/qa.log`.
