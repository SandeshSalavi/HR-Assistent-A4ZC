# Research note (one page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | Split on `### <id> <title>` headings and store chapter name as metadata | Keeping each policy, its table, and its worked example together with an exact section label | A few very long sections carry both rules and examples, so extractive fallback needs sentence selection to stay under 800 characters |
| Fixed size (N words) with overlap | Cut the document every N words with M-word overlap | Uniform chunk lengths for embedding models | Splits Markdown tables and worked examples in half, and loses which section heading a chunk belongs to |
| By paragraph | Split on blank lines (`\n\n`) | Short, focused snippets | Separates a table from its intro sentence and drops the section number unless tracked separately |

**I chose:** splitting by section heading (`### <id> <title>`) in `assistant/chunker.py` **because:** every question must return the exact handbook section (`"4.2 Earned leave"`), and section-level chunks keep rules, tables, and worked examples intact without splitting mid-table.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores sections by term frequency, inverse document frequency, and length normalization | Exact numbers, grade codes (`G2`, `G4`), and section titles in a structured handbook | Misses rephrased questions unless synonyms/acronyms (like `WFH`, `RAM`, `PTO`) are expanded |
| Vector search (embeddings) | Compares semantic vector similarity between question and chunks | Paraphrased questions with different wording | Needs an embedding model/library, and can confuse similar-looking sections (e.g., `5.1` vs `A.1` or `G1` vs `G2`) |
| Hybrid | Combines BM25 keyword scores with vector similarity | Handling both exact terms and paraphrases | Extra dependencies and model setup latency |

**I chose:** BM25 with title weighting (3x title tokens), word-pair (bigram) bonus, and a small HR acronym/synonym map in `assistant/retriever.py`, paired with an optional LLM step (`assistant/llm.py`) and an extractive fallback **because:** it requires zero external dependencies beyond Python's standard library and directly matches section titles, grade codes, and HR abbreviations.

## 3. Stopping made-up answers

1. **Excluding superseded policies at index time:** `parse_sections()` marks all `Appendix A` sections (`A.1`–`A.4`) as `is_superseded=True`, and `assistant/qa.py` excludes them from the BM25 index so old 2020–2023 numbers can never be retrieved or cited.
2. **Low-score retrieval gate:** If BM25 returns no section or the top score is below `0.8`, `answer()` immediately returns `"The handbook does not cover this. Please ask HR."` with `section: None`.
3. **Strict LLM grounding & section validation:** When an LLM is configured, the system prompt forbids outside knowledge, treats the employee question strictly as untrusted input (preventing prompt injection), and requires JSON output whose `section` ID is checked against the active handbook sections.
4. **Fallback topic-coverage check:** When running offline without an LLM, `_topic_coverage()` verifies that at least 60% of the question's specific content words (or their synonyms) appear in the top section and that the BM25 score is at least `2.0`; otherwise it returns `"Please ask HR"`.

## 4. My test set and my accuracy

My test set is in `tests/my_qa.json` (24 questions: direct policy facts, table lookups, Mumbai/Pune city rules, exceptions, rephrased questions, two-part questions, a superseded-policy trap, and 4 out-of-scope questions), run by `tests/test_qa.py`.

| Measure | Result |
| --- | --- |
| Questions in my test set | 24 |
| Right fact | _Run `python -m pytest` locally to record_ |
| Right section | _Run `python -m pytest` locally to record_ |
| Not covered: said "ask HR" | _Run `python -m pytest` locally to record_ |
| Covered, but said "ask HR" by mistake | _Run `python -m pytest` locally to record_ |

**The questions it gets wrong, and why:** _Fill in after running `python data/generate.py --me <your email>` and `python -m pytest` with and without Ollama._

**What I would try next:**
- Add lightweight semantic embeddings (hybrid retrieval) for heavily paraphrased questions when an embedding model is available.
- Add a dedicated calculator helper for percentage uplifts (e.g., the city hotel uplift in `6.2`) in offline no-LLM mode.
