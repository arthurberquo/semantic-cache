# Semantic Cache

Reuse the answer to a question when a new one means the same. The hard part is not finding
similar questions. It is knowing how often the reused answer is wrong.

A similarity of 0.90 looks strict, yet it answers 4 in 100 requests wrong. Keeping that near
1 in 100 means a stricter threshold and fewer avoided calls.

<!-- replay:start -->
| Similarity threshold | Model calls avoided | Wrong answers, of all requests | Wrong answers, of cache hits |
|---|---|---|---|
| Common guess, 0.90 | 56.8% | 4.1% | 7.1% |
| Chosen on training data, 0.94 | 32.7% | 1.0% | 3.2% |
<!-- replay:end -->

## How it works

```
prompt ─ embedding ─ closest stored prompt ─┬─ similar enough ─ stored answer
                                            └─ not enough ─ Claude ─ store the answer
```

## How it is measured

[Banking77](https://arxiv.org/abs/2003.04807) has 13,083 real questions from bank customers,
each labeled with one of 77 intents. A cached answer counts as right when both questions have
the same intent, as in a support team with one standard answer per intent.

The cache starts empty and receives shuffled questions one by one. The threshold is the one
that avoids most calls on 3,000 training questions with at most 1% of requests answered
wrong. The table shows it on 3,080 test questions that took no part in the choice.

## Decisions

| Decision | Reason |
|---|---|
| Choose the threshold from a limit on wrong answers | Hit rate alone rewards a cache that answers anything |
| Exact search in NumPy, not FAISS | With thousands of entries it takes under a millisecond. An index is worth it with many more |
| SQLite, not Redis | One process uses the cache, and a file needs no server |
| Answers separated by model and prompt version | A new prompt must not return answers written for the old one |

## Limits

- Same intent does not always mean same answer. "Where is my card?" can depend on who asks,
  so answers with personal data must stay out of a shared cache.
- All test questions are about banking, where many intents are close to each other. Other
  traffic will need its own threshold.
- Entries do not expire yet.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The first run downloads a small open model.

```bash
uv sync
uv run pytest
uv run python -m evaluation.replay        # no API key needed
```

With an Anthropic key in `.env` (see `.env.example`), start the API and open
<http://localhost:8000> to follow the savings:

```bash
uv run uvicorn semantic_cache.api:app
curl localhost:8000/ask -H 'content-type: application/json' -d '{"prompt": "I lost my card"}'
```

The model is `claude-haiku-5-5`. If you change it with `SEMANTIC_CACHE_MODEL`, update the
prices in `api.py`.

## License

Code is MIT. Banking77 is CC BY 4.0. See [NOTICE](NOTICE).
