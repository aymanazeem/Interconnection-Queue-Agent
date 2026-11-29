# Design decisions

This file records the main choices behind the agent: what I decided, what I considered instead, the evidence, and what is still uncertain.

## Models: gpt-6-luna with reasoning off

**Decision.** The agent and the cost extraction both use OpenAI's `gpt-6-luna`.
- Reasoning is switched off (`reasoning_effort` set to `none`) and the temperature is 0.
- Requests go through OpenAI's Chat Completions API.
- The study reports are embedded with `text-embedding-3-small`. Embedding turns each passage into a list of numbers, so that passages with similar meaning can be found by search.

The model names and prices live in `src/config.py`.

**Why.**

- **The jobs are narrow.** The model has two jobs: copying figures from a few passages of a study report into a fixed set of fields, and choosing which of two tools to call to answer a question. A small, fast model should handle both.
- **It is OpenAI's replacement, and the cheapest.** OpenAI names `gpt-6-luna` as the replacement for `gpt-4.1` and `gpt-4.1-mini`, which it shuts down on 14 January 2027. It describes it as its most efficient model for focused, high-volume tasks. OpenAI charges by the token, a chunk of text of a few characters. `gpt-6-luna` costs $0.10 per million input tokens and $0.50 per million output tokens. That makes it the cheapest chat model on OpenAI's price list that isn't scheduled for retirement.
- **Reasoning off keeps the old behaviour and cost.** `gpt-6-luna` is a reasoning model: unless told otherwise, it thinks in hidden steps before it answers, and those steps are billed as output tokens. OpenAI's migration advice is to keep the reasoning effort the replaced model effectively had. The models it replaces don't reason, so `none` keeps the behaviour closest to theirs.
- **It is the only setting the agent can use.** With reasoning on, `gpt-6-luna` refuses tool calls on Chat Completions, which the agent needs, and it refuses temperature 0.

**Alternatives.**

- **`gpt-5.6-luna`**, OpenAI's listed replacement for `gpt-4.1-nano`. It costs $0.20 and $1.20 per million, two to two and a half times as much, and is an older generation.
- **A larger model**, such as `gpt-6-sol` ($2 and $10 per million) or `gpt-6.1-terra` ($1 and $5). These cost 10 to 20 times as much, for tasks a small model should manage. I would switch only if the evaluation shows the small model failing.
- **Reasoning on at `low`.** OpenAI suggests `low` for extraction when a model reasons. It adds output tokens and rules out temperature 0. It also blocks the agent's tool calls on Chat Completions, so the agent would have to move to the Responses API. I'd test it for extraction if the extracted figures come out wrong.
- **OpenAI's newer Responses API.** It is what OpenAI recommends for reasoning with tools, and newer releases of the `langchain-openai` library send `gpt-6` tool calls there by themselves. Moving would mean upgrading that library and handling a different message format. That is a bigger change, with no benefit while reasoning is off.
- **`text-embedding-3-large`** for the embeddings, at 6.5 times the price ($0.13 per million). I'd consider it only if search keeps missing the passages that hold the costs.

**Evidence.**

- I read OpenAI's [deprecations page](https://platform.openai.com/docs/deprecations), [pricing page](https://platform.openai.com/docs/pricing), [gpt-6-luna model page](https://platform.openai.com/docs/models/gpt-6-luna) and [GPT-6 guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra) on 28 November 2026.
- Offline tests check that every request carries the settings above: reasoning off, temperature 0 and, for the agent, both tools.

**Uncertain.**

- **Extraction accuracy.** How accurately `gpt-6-luna` reads costs from these reports is measured by the extraction check against figures I read by hand.
- **Repeatability.** Temperature 0 makes answers less random, but not identical from run to run.
- **Token estimates.** The `tiktoken` library, which counts tokens offline, has no entry for `gpt-6-luna`. So the free estimates before a run assume the `o200k_base` encoding, which `tiktoken` uses for OpenAI's `gpt-4o`, `gpt-4.1` and `gpt-5` models. Paid runs report the token counts OpenAI measured.

## The agent's database queries cannot reach files

**Decision.** The agent answers questions with SQL, a language for querying tables, that it writes itself. Every such query runs against a read-only copy of the queue table, with DuckDB's external access switched off (`enable_external_access = false`). DuckDB is the database that holds the table.

**Why.**

- **The study text could steer the agent.** The agent reads passages from study reports, and a passage could contain text written to steer it, known as prompt injection.
- **By default, DuckDB's SQL can read files and web addresses.** For example, `read_text('.env')` returns the file that holds the OpenAI key.
- **With external access off, every file and network function fails.** Normal queries on the table still work.

**Alternatives.**

- **Checking each query against a list of allowed tables and functions.** DuckDB has many functions that read files, so a list like this is easy to get wrong.
- **Copying the table into a fresh in-memory database for each query.** That only helps if external access is also off, and then the copy adds nothing.
- **Keeping the key out of the environment.** That protects the key but not other files.

**Evidence.**

- Tests check that `read_text`, `read_csv` and a quoted file path are refused.
- A separate review tried the other ways DuckDB offers to reach files and the web, and every one was refused. They included `read_blob`, the JSON and Parquet readers, `glob`, `query()`, installing an extension and web addresses.
- The queries the evaluation uses still work.

**Trade-off.** The agent can't read any outside file, even a harmless one. It never needs to, because everything it queries is in the table.

## Rebuilding the queue table keeps the extracted costs

**Decision.**
- The table of extracted study figures (`study_extracts`) is created along with the queue table and survives a rebuild.
- Each rebuild recalculates every project's `cost_per_kw` from it. It uses the same ratio as the extraction step: the network upgrade total, divided by the megawatts the study assessed, or by the project's capacity in the queue data if the study gives none.

**Why.** The extraction skips projects it has already done, so it doesn't pay twice for the same study. Without this step, rebuilding the queue table left every cost blank, and the extraction would never fill them in again.

**Alternatives.**

- **Extracting again after every rebuild.** It costs money, and a model's answers can vary between runs.
- **Keeping the cost only in `study_extracts` and joining the two tables in every query.** That changes the table the agent's query tool describes, and makes every cost question more complex.
- **Recalculating in Python by calling the extraction code.** The queue-building module would then depend on the extraction module, which already depends on it.

**Trade-off.** The ratio is written twice, in Python and in SQL. A test checks that both give the same costs, whether the study gives its megawatts, omits them or gives zero.
