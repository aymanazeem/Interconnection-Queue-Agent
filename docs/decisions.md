# Design decisions

This file records the main choices behind the agent: what I decided, what I considered instead, the evidence, and what is still uncertain.

## Models: gpt-6-luna with reasoning off

**Decision.** The agent and the cost extraction both use OpenAI's `gpt-6-luna`.
- Reasoning is switched off (`reasoning_effort` set to `none`).
- The temperature, which sets how much randomness the model adds when it picks its words, is 0.
- Requests go through Chat Completions, the older of OpenAI's two interfaces for sending a conversation to a model. The newer one is the Responses API.
- Requests ask for OpenAI's standard service tier. OpenAI also sells faster and slower processing at other prices, and a request that doesn't name a tier gets whichever one is set in the OpenAI account's project settings. Naming it keeps the bill at the prices `src/config.py` lists.
- The study reports are embedded with `text-embedding-3-small`. Embedding turns each passage into a list of numbers, so that passages with similar meaning can be found by search.

The model names and prices live in `src/config.py`.

**Why.**

- **The jobs suit a small model.** The model has two jobs.
  - In the extraction, it copies figures from a few passages of a study report into a fixed set of fields. A small, fast model should manage this.
  - As the agent, it chooses between two tools, writes the database query or the search for each, and writes an answer that cites its evidence. That includes the risk factors that could lead a project to withdraw from the queue. The evaluation questions measure how well it does this.
- **It is OpenAI's replacement, and the cheapest.** OpenAI names `gpt-6-luna` as the replacement for `gpt-4.1` and `gpt-4.1-mini`, which it shuts down on 14 January 2027. It describes it as its most efficient model for focused, high-volume tasks. OpenAI charges by the token, a chunk of text of a few characters. `gpt-6-luna` costs $0.10 per million input tokens and $0.50 per million output tokens. That makes it the cheapest chat model on OpenAI's price list that isn't scheduled for retirement.
- **Reasoning off suits these jobs.** `gpt-6-luna` is a reasoning model: unless told otherwise, it thinks in hidden steps before it answers, and those steps are billed as output tokens. Copying figures and querying a table need little of that. OpenAI's advice, when moving work to GPT-6 from a model that doesn't reason, such as `gpt-4.1`, is to keep reasoning off.
- **It is the only setting the agent can use on Chat Completions.** With reasoning on, `gpt-6-luna` refuses tool calls there, which the agent needs, and it refuses temperature 0.

**Alternatives.**

- **`gpt-5.6-luna`**, OpenAI's listed replacement for `gpt-4.1-nano`. It costs $0.20 per million input tokens and $1.20 per million output tokens: twice as much for input, 2.4 times as much for output. It is also an older generation.
- **A larger model**, such as `gpt-6-sol` ($2 and $10 per million) or `gpt-6.1-terra` ($1 and $5). These cost 10 to 20 times as much, for jobs a small model should manage. `gpt-6-sol` works with the same settings once its prices are added to `src/config.py`, but `gpt-6.1-terra` can call tools only through the Responses API. I would switch only if the evaluation shows the small model failing.
- **Reasoning on at `low`.** OpenAI's [deployment checklist](https://developers.openai.com/api/docs/guides/deployment-checklist.md) suggests `low` when a job is mostly extraction. It adds output tokens and rules out temperature 0. It also blocks the agent's tool calls on Chat Completions, so the agent would have to move to the Responses API. I'd test it for extraction if the extracted figures come out wrong.
- **The Responses API.** OpenAI recommends it for reasoning with tools. The version of the `langchain-openai` library this project pins can use it with one setting, and newer releases send `gpt-6` tool calls there by themselves. It changes how requests and replies are sent, so it would need its own tests, and it brings nothing while reasoning is off.
- **`text-embedding-3-large`** for the embeddings, at 6.5 times the price ($0.13 per million). I'd consider it only if search keeps missing the passages that hold the costs.
- **Turning off cache writes for the extraction.** OpenAI caches long prompts, the text sent to the model, by default, as described under "Free estimates" below. Each extraction prompt is used once, so writing it to the cache only adds a quarter to its input price. A request can switch the writes off. I left them on, because the saving is small at this scale and it would be one more request setting to maintain and test.

**Evidence.**

- I read OpenAI's [deprecations page](https://platform.openai.com/docs/deprecations), [pricing page](https://platform.openai.com/docs/pricing), [gpt-6-luna model page](https://platform.openai.com/docs/models/gpt-6-luna), [GPT-6 guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra), [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching), [deployment checklist](https://developers.openai.com/api/docs/guides/deployment-checklist.md) and [Chat Completions reference](https://platform.openai.com/docs/api-reference/chat/create) on 28 November 2026.
- Offline tests check that the requests carry the settings above: reasoning off, temperature 0, the standard service tier, sent to Chat Completions and, for the agent, both tools.

**Uncertain.**

- **Extraction accuracy.** I measure how accurately `gpt-6-luna` reads costs from these reports by comparing the costs it extracts for three projects with the figures I read from their study reports by hand.
- **Answer quality.** Whether the agent picks the right tool, writes a correct query and grounds its answer in the evidence is measured by the evaluation questions (`make eval`).
- **Repeatability.** Temperature 0 makes answers less random, but not identical from run to run.
- **Free estimates.** The estimate before an extraction run is rough. It counts the tokens in the first project's prompt and assumes every project's prompt is that long. It allows a fixed amount for each reply, and leaves out the description of the reply's fields that goes with each request.
  - **Counting tokens.** The `tiktoken` library, which counts tokens offline, has no entry for `gpt-6-luna`. So the estimate counts them with `o200k_base`, the way of splitting text into tokens that `tiktoken` uses for OpenAI's `gpt-4o`, `gpt-4.1` and `gpt-5` models.
  - **Pricing them.** OpenAI keeps the start of any prompt of 1,024 tokens or more in a cache, a short-term store that makes a repeat of the same text cheaper. It bills tokens written to the cache at $0.125 per million and tokens read back from it at $0.01, against $0.10 for plain input. The estimate prices every prompt token at the write rate, since each project's prompt is new.
  - **Paid runs** report the token counts OpenAI measured, and price the cached tokens at their own rates.

## The agent's database queries cannot reach files

**Decision.** The agent answers questions with SQL, a language for querying tables, that it writes itself. Every such query runs on a read-only connection to the queue database, with DuckDB's external access switched off (`enable_external_access = false`). DuckDB is the database that holds the table.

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

**Why.** The extraction skips projects it has already done, so it doesn't pay twice for the same study. Without this step, rebuilding the queue table would leave every cost blank, and the extraction would never fill them in again.

**Alternatives.**

- **Extracting again after every rebuild.** It costs money, and a model's answers can vary between runs.
- **Keeping the cost only in `study_extracts` and joining the two tables in every query.** That changes the table the agent's query tool describes, and makes every cost question more complex.
- **Recalculating in Python by calling the extraction code.** The queue-building module would then depend on the extraction module, which already depends on it.

**Trade-off.** The ratio is written twice, in Python and in SQL. A test checks that both give the same costs, whether the study gives its megawatts, omits them or gives zero.
