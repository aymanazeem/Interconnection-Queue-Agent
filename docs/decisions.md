# Design decisions

This file records the main choices behind the agent: what I decided, what I considered instead, the evidence, and what is still uncertain.

## Numbers from the panel, reasons from the reports

**Decision.** The agent has two tools with separate jobs.
- `query_queue` runs SQL on the panel, the table of PJM projects. The agent's instructions tell it to take every count, total and cost per kW from here.
- `search_studies` returns passages from PJM's study reports. They explain the numbers: which upgrades a project needs, how their costs are shared and how long they would take. The instructions tell the agent to treat a dollar figure in a passage as one line of a project's costs, never as its total.

**Why.**
- A search returns only the 8 passages closest to the question, so it can't count or rank the panel's 7,666 projects. SQL can, exactly.
- A report spreads its costs over many lines and tables, and a passage often holds just one of them. A model reading passages can mistake one line for the total.
- Only the reports say why a cost is high.

**Alternatives.**
- **Passages only**, with the panel's rows stored as passages too. Counts and rankings would depend on which rows a search happened to return.
- **SQL only.** The agent could give numbers but not explain them.
- **Whole reports in the model's input.** A report can run to hundreds of pages (AF1-236's system impact study has 206), so every question would cost far more.

**Evidence.** The evaluation checks this split. Its first question must use `query_queue` and not `search_studies`. Once costs have been extracted, two more checks fail an answer that presents one line of a report as the project's total. The evaluation needs extracted costs, so I'll run it after the move to current models (see the README's limitations).

**Trade-offs.**
- The panel's costs are only as good as the extraction, which reads passages too.
- Only the instructions and the evaluation stop the agent quoting a passage's figure as a total. The code doesn't.

## A pinned copy of Berkeley Lab's data

**Decision.** The panel is built from one release of Berkeley Lab's queue spreadsheet: the Queued Up 2026 file, with queues to the end of 2025. `src/config.py` holds its address and its SHA-256 checksum, a fingerprint of the exact file. `make data` downloads it and checks the fingerprint. `make panel` refuses a spreadsheet that doesn't match. To build from another copy, name it with `python -m src.ingest_queue --file <path>`.

**Why.** Every number in the README must come from a known copy of the data. The check also catches a download that broke part way, or a file Berkeley Lab has since replaced.

**Alternatives.**
- **Always the newest release.** Results would change without warning.
- **PJM's live queue, through gridstatus, as the default.** It changes whenever PJM updates it, needs a PJM key, and PJM's terms apply. It is available with `python -m src.ingest_queue --source gridstatus`.
- **Committing the spreadsheet.** Its CC BY 4.0 licence allows that, with credit, but the file is about 16 MB, and a pinned download gives the same copy.

**Evidence.** Tests check that a download with another fingerprint is refused and not kept, that a download that breaks part way leaves nothing behind, and that the panel build refuses a spreadsheet that isn't the pinned one.

**Trade-off.** When Berkeley Lab publishes a new release, the address and fingerprint have to be updated by hand, and the README's figures recalculated.

## The agent's database queries can't reach files

**Decision.** The agent writes its own SQL. `query_queue` only runs a single statement that starts with `SELECT`, on a read-only connection to the panel, with DuckDB's external access switched off (`enable_external_access = false`).

**Why.**
- Text in a study report could steer the agent. This is called prompt injection.
- By default, DuckDB's SQL can read files and web addresses. For example, `SELECT * FROM read_text('.env')` returns the file that holds the OpenAI key.
- With external access off, every function that reads a file or the web fails, and ordinary queries on the panel still work.

**Alternatives.**
- **A list of allowed tables and functions.** DuckDB has many functions that read files, so such a list is easy to get wrong.
- **A fresh in-memory copy of the panel for each query.** It only helps if external access is also off, and then the copy adds nothing.
- **Keeping the key somewhere other than `.env`.** That protects the key, but not other files.

**Evidence.**
- Tests check that `read_text`, `read_csv` and a quoted file path are refused.
- On 30 November 2026 I also tried `read_blob`, `read_csv_auto`, `sniff_csv`, the JSON and Parquet readers, `glob`, a file read wrapped in `query()`, and a web address through the agent's query function. DuckDB refused each one. `INSTALL` was refused because it isn't a `SELECT`.
- The evaluation's own queries work within these limits.

**Trade-offs.**
- The agent can't read any outside file, even a harmless one. It never needs to.
- The check also refuses a query that starts with `WITH`, a common way to write a query in steps.

## Rebuilding the panel keeps the extracted costs

**Decision.** The table of figures extracted from the reports, `study_extracts`, is created with the panel and survives a rebuild. Each rebuild recalculates every project's `cost_per_kw` from it, using the same ratio as the extraction step: the network upgrade total, divided by the megawatts the study assessed, or by the project's capacity in the panel if the study gives none or gives zero.

**Why.** The extraction skips projects it has already done, so it doesn't pay twice for a report. Without this, rebuilding the panel would blank every cost, and the extraction would skip those projects unless run again with `--rebuild`, at a cost.

**Alternatives.**
- **Extracting again after every rebuild.** It costs money, and a model's answers can vary between runs.
- **Keeping the cost only in `study_extracts`**, and joining the two tables in every query. That changes the table the agent's tool describes, and makes every cost question more complex.
- **Recalculating in Python, by calling the extraction code.** The panel module would then depend on the extraction module, which already depends on it.

**Evidence.** A test rebuilds the panel after extracting three projects and checks that their costs come back unchanged, whether the study gives its megawatts, omits them or gives zero.

**Trade-off.** The ratio is written twice, once in Python and once in SQL. That test keeps the two in step.

## The chat page

**Decision.** Alongside the terminal chat, the agent has a chat page in the browser, started with `make app`.
- A small web server, built with [Starlette](https://starlette.dev/) and run by Uvicorn, serves one page. The page has its own CSS and JavaScript and loads nothing from anywhere else.
- The server listens only on this computer, at `127.0.0.1`, and answers only requests addressed to `127.0.0.1` or `localhost`.
- Each browser tab keeps its own conversation, so a follow-up question carries the earlier ones, as in the terminal chat. The server keeps the 20 most recent conversations in memory.
- The agent writes its answers in Markdown, a plain-text format for bold, lists and tables. The server turns them into HTML with `markdown-it-py`, with raw HTML and images switched off.
- A dry run, the default, sends nothing to the model and so costs nothing. In a dry run the header says so, and every question gets a short reply that says how to get real answers.

**Why.**

- **Answers are easier to read on a page.** They often hold tables and lists, which are hard to follow in a terminal.
- **No one else should be able to spend on the OpenAI API key.** The server listens on `127.0.0.1` only, so other computers on the network can't reach it. A website open in the same browser can still send requests to it, and two things stop that:
  - The server refuses requests addressed to any other name. This blocks DNS rebinding, a trick where a website points its own name at this computer to get round the browser's rules.
  - It accepts questions only as JSON. Before a page on another site can send JSON, the browser asks the server for permission ([MDN on CORS](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS)), and this server never gives it.
- **Text from a study report must not be able to change the page.** The agent reads passages from study reports, and a passage could hold text written to steer it, known as prompt injection, which could end up in an answer.
  - Raw HTML in an answer shows as plain text, and an image shows as a link rather than being fetched.
  - A content security policy, a header that tells the browser what the page may load, lets the page load only its own files.
  - Another header stops the browser looking up the address of a link before it is clicked, which would tell the site behind the link that the answer had been shown.
  - So an answer can't run code on the page, and the browser contacts no other site unless you click a link in the answer.
- **It adds one package.** Starlette is the only new one. Uvicorn and `markdown-it-py` were already installed because Chroma, the database that holds the study report passages, needs them, and they are now pinned.

**Alternatives.**

- **Streamlit or Gradio**, Python libraries that build a chat page in a few lines. Both bring many packages and their own layout and styling, which is more than this page needs. Both also send usage statistics to their makers unless that is switched off ([Streamlit's settings](https://docs.streamlit.io/develop/api-reference/configuration/config.toml), [Gradio's settings](https://github.com/gradio-app/gradio/blob/main/guides/04_additional-features/10_environment-variables.md)).
- **FastAPI**, which is built on Starlette. It adds request checking and documentation pages, which a few small routes don't need.
- **A desktop window with Tkinter**, Python's built-in toolkit for windows. It needs no new package, but it can't show tables or formatted answers without a lot of extra code.
- **The terminal chat only.** It stays, and the page uses the same `Conversation` class.

**Evidence.**

- Offline tests, with the model mocked, check that:
  - each tab keeps its own conversation, through the real agent;
  - a conversation carries on after one of the agent's tools fails;
  - a follow-up in a conversation the app no longer holds gets a message saying the chat has ended;
  - malformed requests, and requests addressed to another name, are refused before any conversation starts, and the browser is never told that another site may send questions;
  - raw HTML, images and `javascript:` links in an answer don't survive, while a table keeps its column alignment;
  - the page sends its security headers;
  - a failed answer shows a short reason on the page, with the details in the terminal;
  - the page won't start with `DRY_RUN=false` and no key, listens on `127.0.0.1` only, and stops on Ctrl+C without printing an error.
- I used it in Google Chrome 158, driven by Playwright, at laptop and phone widths and in the dark colour scheme. I ran it in dry run, and with a stand-in for the agent that makes no API call. These all worked:
  - the suggested questions, and typed questions sent with Enter;
  - Shift+Enter for a new line, with the box growing to fit;
  - a long answer opening at its start, below its question, with the table's columns aligned;
  - New chat;
  - the messages for a refused question, for a stopped server and for a chat that ended when the app restarted, which put the question back in the box to send again.

**Trade-offs.**

- Conversations live in memory, as with the terminal chat. Reloading the page starts a new one, and after the app restarts, a follow-up question asks you to start a new chat.
- The page shows "Thinking…" until the whole answer is ready, rather than showing it word by word as the model writes.
- Starting a new chat while an answer is on its way drops that answer from the page, but the agent still finishes it, and with `DRY_RUN=false` it is still paid for.
