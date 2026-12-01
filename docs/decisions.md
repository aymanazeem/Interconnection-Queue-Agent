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

**Evidence.** The evaluation checks this split. Its first question must use `query_queue` and not `search_studies`. Once costs have been extracted, two more checks fail an answer that presents one line of a report as the project's total. I haven't run the evaluation yet, because it needs the paid steps first (see the README's limitations).

**Trade-offs.**
- The panel's costs are only as good as the extraction, which reads passages too.
- Only the instructions and the evaluation stop the agent quoting a passage's figure as a total. The code doesn't.

## The models: gpt-6-luna with reasoning off

**Decision.** The agent and the cost extraction both use OpenAI's `gpt-6-luna`, and the study reports are embedded with `text-embedding-3-small`. Every request to `gpt-6-luna`:
- switches its reasoning off (`reasoning_effort` set to `none`);
- sets the temperature, which controls how much randomness the model adds when it picks its words, to 0;
- goes through Chat Completions, the older of OpenAI's two interfaces for sending a conversation to a model;
- asks for OpenAI's standard service tier (OpenAI sells several processing speeds, each at its own price), the one whose prices `src/config.py` lists. A request that names no tier gets whichever tier the OpenAI account's project settings choose, and other tiers have other prices.

The model names and prices live in `src/config.py`.

**Why.**
- **The jobs suit a small model.** In the extraction, the model copies figures from a few passages into a fixed set of fields. As the agent, it picks a tool, writes a database query or a search, and writes an answer that cites its evidence.
- **It replaces the retiring models, and it is the cheapest.** OpenAI shut down `gpt-4.1-nano`, the old extraction model, on 23 October 2026, and shuts down `gpt-4.1-mini`, the old agent model, on 14 January 2027. It lists `gpt-6-luna` as the replacement for `gpt-4.1` and `gpt-4.1-mini`. OpenAI charges by the token, a chunk of text a few characters long. At $0.10 per million input tokens and $0.50 per million output tokens, `gpt-6-luna` is the cheapest chat model on OpenAI's price list that isn't due to retire.
- **Reasoning off suits these jobs.** `gpt-6-luna` is a reasoning model: unless told otherwise, it works through hidden steps before it answers, and they are billed as output tokens. Copying figures and querying a table need little of that. OpenAI's deployment checklist advises keeping a model's current reasoning effort when moving work to GPT-6, which for a model that doesn't reason, such as `gpt-4.1-mini`, means none.
- **It is the only setting the agent can use on Chat Completions.** OpenAI's model page and GPT-6 guide say that with reasoning on, `gpt-6-luna` doesn't support tool calls there, which the agent needs, or any temperature setting.

**Alternatives.**
- **`gpt-5.6-luna`,** OpenAI's listed replacement for `gpt-4.1-nano`. It costs $0.20 and $1.20 per million, two to two and a half times as much, and is an older generation.
- **A larger model,** such as `gpt-6-sol` ($2 and $10 per million) or `gpt-6.1-terra` ($1 and $5). These cost 10 to 20 times as much, for jobs a small model should manage. OpenAI's GPT-6 guide says `gpt-6-sol` accepts the same settings, so it would need only its prices added to `src/config.py`. The newer `gpt-6.1-sol` and `gpt-6.2-sol` can't switch reasoning off, and `gpt-6.1-terra` can only call tools through the Responses API. I'd switch only if the evaluation shows the small model failing.
- **Reasoning on, at `low`.** OpenAI's [deployment checklist](https://developers.openai.com/api/docs/guides/deployment-checklist) suggests it for jobs that are mostly extraction. It adds output tokens, rules out temperature 0, and blocks the agent's tool calls on Chat Completions. I'd test it for the extraction if the extracted figures come out wrong.
- **The Responses API,** OpenAI's newer interface, which it recommends for new work and requires for reasoning with tools. It changes how requests and replies are sent, so it would need its own tests, and it brings nothing while reasoning is off.
- **`text-embedding-3-large`** for the embeddings, at 6.5 times the price ($0.13 per million). I'd consider it only if search keeps missing the passages that hold the costs.
- **Turning off prompt caching for the extraction.** OpenAI keeps the start of any prompt of 1,024 tokens or more in a short-term cache, and bills writing it at $0.125 per million tokens, a quarter more than plain input. Each extraction prompt is used once, so the writes only add cost. I left them on, because a prompt holds at most seven passages of up to 1,000 characters plus the instructions, so for 25 reports the writes cost less than a cent more than plain input would.

**Evidence.**
- I read OpenAI's [deprecations page](https://developers.openai.com/api/docs/deprecations), [pricing page](https://developers.openai.com/api/docs/pricing), [gpt-6-luna model page](https://platform.openai.com/docs/models/gpt-6-luna), [GPT-6 guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra), [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching), [deployment checklist](https://developers.openai.com/api/docs/guides/deployment-checklist) and [Chat Completions reference](https://platform.openai.com/docs/api-reference/chat/create) on 28 November 2026, and the pricing page, GPT-6 guide and deployment checklist again on 30 November.
- Offline tests check that every request carries the settings above, and that the agent's requests include both tools.

**Uncertain.**
- **Whether OpenAI accepts the requests.** Only a connection test of two short requests has reached `gpt-6-luna`, and it answered both. They went through Chat Completions with the settings above: reasoning off, temperature 0 and the standard tier. Unlike the agent's requests, they carried no tools, and unlike the extraction's, they asked for no reply format. Whether OpenAI accepts these settings together with tools or a reply format rests, for now, on its documentation, and the offline tests only check, against a stand-in for OpenAI, that the code sends them. I also haven't compared the costs the code reports, including its pricing of cached tokens, with a real OpenAI bill.
- **How well it works.** I haven't run the paid steps yet. I'll check the extraction by adding the reports of three projects outside the default sample (AC2-093, AF1-236 and AF2-353), and comparing the costs it extracts with the figures I read from them by hand. The evaluation questions (`make eval`) check whether the agent picks the right tool, writes a correct query and grounds its answer in the evidence.
- **Repeatability.** Temperature 0 makes answers less random, but not identical from run to run.
- **The cost estimates.** The estimate before an extraction run counts the tokens in the first project's prompt and assumes every prompt is that long. It adds the description of the reply's fields that goes with each request, and allows a fixed amount for each reply. The `tiktoken` library, which counts tokens offline, doesn't know `gpt-6-luna`, so the count uses `o200k_base`, the encoding `tiktoken` uses for `gpt-4o`, `gpt-4.1` and `gpt-5`. The estimate prices every prompt token at the cache-write rate, since each prompt is new. Paid runs report the tokens OpenAI measured, and price cached tokens at their own rates.

## A pinned copy of Berkeley Lab's data

**Decision.** The panel is built from one release of Berkeley Lab's queue spreadsheet: the Queued Up 2026 file, with queues to the end of 2025. `src/config.py` holds its address and its SHA-256 checksum, a fingerprint of the exact file. `make data` downloads it and checks the fingerprint. `make panel` refuses a spreadsheet that doesn't match. To build from another copy, name it with `python -m src.ingest_queue --file <path>`, and set `LBNL_DATA_END` to the date its data runs to (see [queue age](#queue-age-ends-when-a-project-leaves-the-queue)).

**Why.** Every number in the README must come from a known copy of the data. The check also catches a download that broke part way, or a file Berkeley Lab has since replaced.

**Alternatives.**
- **Always the newest release.** Results would change without warning.
- **PJM's live queue, through gridstatus, as the default.** It changes whenever PJM updates it, needs a PJM key, and PJM's terms apply. It is available with `python -m src.ingest_queue --source gridstatus`.
- **Committing the spreadsheet.** Its CC BY 4.0 licence allows that, with credit, but the file is about 16 MB, and a pinned download gives the same copy.

**Evidence.** Tests check that a download with another fingerprint is refused and not kept, that a download that breaks part way leaves nothing behind, and that the panel build refuses a spreadsheet that isn't the pinned one.

**Trade-off.** When Berkeley Lab publishes a new release, the address and fingerprint have to be updated by hand, and the README's figures recalculated.

## The agent's database queries can't reach files

**Decision.** The agent writes its own SQL. `query_queue` only runs a single statement that starts with `SELECT` or `WITH`, on a read-only connection to the panel, with DuckDB's external access switched off (`enable_external_access = false`).

**Why.**
- Text in a study report could steer the agent. This is called prompt injection.
- By default, DuckDB's SQL can read files and web addresses. For example, `SELECT * FROM read_text('.env')` returns the file that holds the OpenAI key.
- With external access off, every function that reads a file or the web fails, and ordinary queries on the panel still work.

**Alternatives.**
- **A list of allowed tables and functions.** DuckDB has many functions that read files, so such a list is easy to get wrong.
- **A fresh in-memory copy of the panel for each query.** It only helps if external access is also off, and then the copy adds nothing.
- **Keeping the key somewhere other than `.env`.** That protects the key, but not other files.

**Evidence.**
- Tests check that `read_text`, `read_csv`, a quoted file path and a file read inside a `WITH` are refused.
- On 30 November 2026 I also tried `read_blob`, `read_csv_auto`, `sniff_csv`, the JSON and Parquet readers, `glob`, a file read wrapped in `query()`, and a web address through the agent's query function, each on its own and inside a `WITH`. DuckDB refused each one. `INSTALL` was refused because it doesn't start with `SELECT` or `WITH`.
- The evaluation's own queries work within these limits.

**Trade-off.** The agent can't read any outside file, even a harmless one. It never needs to.

## Limits on the agent's database queries

**Decision.** The agent's SQL must be a single query that starts with `SELECT`, or with `WITH`, which names a sub-query for the main `SELECT` to use. A query still running after 10 seconds is stopped, and the agent is told to simplify it. The tool reads at most 51 rows of a result: it shows the agent the first 50 and says if there are more. It refuses a result with two columns of the same name, because each row reaches the agent as a set of named values, so one of the two would be lost.

**Why.**
- **`WITH` is a common way to write a query in steps**, for example picking out a group of projects before ranking them.
- **It is safe to allow.** The connection is read-only, so a `WITH` that tries to change the table fails, and external access stays off, so it can't read a file either. It also adds nothing new, since a query that starts with `SELECT` could already contain one, as in `SELECT * FROM (WITH …)`.
- **One bad join could hang the agent.** A join pairs the rows of one table with the rows of another. Without a condition saying which rows belong together, it pairs every row with every other. The panel has 7,666 rows, so joining it to itself twice that way makes about 450 billion combinations.

**Alternatives.**
- **Relying on the agent's step limit.** It counts the agent's steps, not time, so it can't stop one slow query.
- **Limiting memory, or the number of rows, instead of time.** Neither stops a slow query that returns few rows, such as a count over a join like the one above. The row limit is still worth having beside the time limit: without it, a query returning millions of rows would load them all, only for the tool to show 50.

**Evidence.**
- Tests check that a `WITH` query runs, that a `WITH` that tries to delete rows fails and leaves the table unchanged, and that a deliberately slow join is stopped with a plain message.
- DuckDB hands back a large result a batch at a time, so the stop can land while the rows are being read. DuckDB then sometimes reports it as a different error. Tests check that both get the same plain message.
- Further tests check that a query that would return billions of rows reads only the first 51, that a result with two columns of the same name is refused, and that words which only begin like `SELECT` or `WITH`, such as `selection` and `WITHOUT`, are refused.
- On my laptop, typical queries on the panel, including a `WITH`, a join and a join of the panel to itself, each took under 50 milliseconds, opening the connection included.

**Trade-off.** A heavy but legitimate query on a much larger panel could hit the limit. It is one setting, `QUERY_TIMEOUT_SECONDS` in `src/config.py`, next to the row limit, `MAX_QUERY_ROWS`.

## Searching one project's report

**Decision.** The agent's study search, `search_studies`, takes an optional `queue_id`, the project's ID in the queue. With one, it searches only that project's report. Without one, it searches every report.

**Why.** A search across every report returns the eight passages closest to the question, from whichever reports match best. A question about one project's upgrades can come back with other projects' passages and none of its own.

**Alternatives.**
- **Searching every report and dropping other projects' passages.** If none of the eight closest passages came from that project, nothing would be left.
- **A separate tool for one report.** It would run the same search, with one more tool for the agent to choose between.

**Evidence.** A test builds a small store of passages from two projects. It checks that a search with a `queue_id` returns only that project's passages, that a search without one returns both, and that an unknown `queue_id` gets a plain message.

**Trade-off.** The `queue_id` must match exactly, apart from spaces around it, so a mistyped one finds nothing. The tool then says so and suggests checking the ID with `query_queue`.

**Uncertain.** The tests use a stand-in for the model. Nothing yet checks whether the real model passes a `queue_id` when a question is about one project: the evaluation only checks that it searches the reports.

## What the agent is told about withdrawals

**Decision.** The agent's instructions carry four research findings, each with its source, as background for judging a project's risk of withdrawing:
- Across the United States, about 13% of the generation and storage capacity that asked to connect between 2000 and 2020 was running by the end of 2025, and about 75% had withdrawn.
- In PJM, projects that withdrew had the highest estimated costs. For projects whose latest study came out in 2020 to 2022, network upgrades averaged $563 per kW for withdrawn projects, $227 for projects still being studied and $71 for projects that had finished their studies, in 2022 dollars. For withdrawn projects, that was 94% of their average total cost. Berkeley Lab judges their high costs "likely a key driver" of the withdrawals.
- A few very expensive projects pull those averages up. Half the withdrawn projects in those years had a total cost below $244 per kW, against $85 for projects still being studied and $30 for those that had finished.
- When a project withdraws, projects studied with it or behind it in the queue may need new studies, which can delay them and raise their costs, and the cost of network upgrades it shared with them can shift onto them. FERC finds that this can lead to further, cascading withdrawals.

The instructions also say that a quoted study cost is a preliminary estimate, which a later study can change.

**Why.**
- **The agent should reason from published evidence and cite it.** Each finding keeps its source's scope: national or PJM only, capacity or project counts, the years it covers, and whether a cost is an average or a median.
- **The panel's cost is network upgrades only.** So the agent gets Berkeley Lab's network upgrade averages to compare `cost_per_kw` with, not total costs.
- **Averages alone mislead.** Costs are so uneven that the averages sit well above the typical project. The medians, which the brief gives for total cost in these years, show where the middle project sits.
- **The dollars and the megawatts differ.** Berkeley Lab's figures are in 2022 dollars per kW of nameplate capacity, the plant's rated maximum output. `cost_per_kw` is likely in the dollars of its study's year, as Berkeley Lab assumes for PJM's studies (page 4), and is per kW of the megawatts the study assessed, or of the panel's capacity if the study gives none. The two sizes can differ: AG1-462 has a capacity of 255 MW in the panel, but [its report](https://www.pjm.com/pjmfiles/pub/planning/project-queues/feas_docs/ag1462_fea.pdf) studied 300 MW of output, of which PJM counts 180 MW as capacity. The agent is told this, and to treat a comparison between them as a rough guide.

**Alternatives.**
- **No findings at all.** The agent would judge risk from a project's own numbers with nothing to compare them with, or from what it learned in training, which it can't cite.
- **A tool for searching the research itself.** That would need a third tool and a library of papers, for four findings that rarely change.
- **Telling the agent to treat a quoted cost as an upper bound**, on the idea that a withdrawn project rarely pays it in full. I found no source for this, and FERC notes that new studies can significantly raise the costs a project is assigned (paragraph 49).

**Evidence.** I checked each finding against its source on 30 November 2026:
- [Queued Up: 2026 Edition](https://emp.lbl.gov/publications/queued-2026-edition-characteristics) (Berkeley Lab) for the 13% and 75%.
- [Interconnection Cost Analysis in the PJM Territory](https://emp.lbl.gov/publications/interconnection-cost-analysis-pjm) (Seel and others, Berkeley Lab, January 2023) for the PJM averages, medians and the 94% share, from its summary, section 3.2 and footnote 1. The brief dates each project by its latest study.
- [FERC Order No. 2023](https://www.govinfo.gov/content/pkg/FR-2023-09-06/html/2023-16628.htm): paragraphs 47 and 49 for the delays and costs that a withdrawal passes to other projects, 798 for the network upgrade costs it shared with projects in the same cluster, the group studied together, and 793 and 799 for cascading withdrawals.

Tests check that each finding ends with its source, and that the findings keep the 94% share, the note that the national shares are not PJM figures, and which research figure is closest to `cost_per_kw`.

**Uncertain.**
- **Ageing figures.** The PJM brief covers studies up to 2022. It notes that FERC had just approved PJM's reform of its queue, which studies projects in clusters and aims at greater cost certainty, so newer projects may differ.
- **Close, not identical, costs.** Berkeley Lab counts every cost in a PJM study except the attachment facilities as network cost, and divides by nameplate capacity. `cost_per_kw` uses the study's own network upgrade total, or the total less the physical interconnection cost, and divides by the megawatts the study assessed, or by the panel's capacity if the study gives none. A physical interconnection cost can hold more than the attachment facilities: AF1-236's report also puts two substation breakers there. So the two can differ for the same study (see the README's [limitations](../README.md#limitations)).
- **How the agent uses them.** Only the evaluation measures whether the agent weighs the findings sensibly rather than just quoting them, and I haven't run it yet.

## Rebuilding the panel keeps the extracted costs

**Decision.** The table of figures extracted from the reports, `study_extracts`, is created with the panel and survives a rebuild. Each rebuild recalculates every project's `cost_per_kw` from it, using the same ratio as the extraction step: the network upgrade total, divided by the megawatts the study assessed, or by the project's capacity in the panel if the study gives none or gives zero.

**Why.** The extraction skips projects it has already done, so it doesn't pay twice for a report. Without this, rebuilding the panel would blank every cost, and the extraction would skip those projects unless run again with `--rebuild`, at a cost.

**Alternatives.**
- **Extracting again after every rebuild.** It costs money, and a model's answers can vary between runs.
- **Keeping the cost only in `study_extracts`**, and joining the two tables in every query. That changes the table the agent's tool describes, and makes every cost question more complex.
- **Recalculating in Python, by calling the extraction code.** The panel module would then depend on the extraction module, which already depends on it.

**Evidence.** A test rebuilds the panel after extracting three projects and checks that their costs come back unchanged, whether the study gives its megawatts, omits them or gives zero.

**Trade-off.** The ratio is written twice, once in Python and once in SQL, and `--validate` repeats its choice of megawatts in SQL. Tests keep all three in step.

## Queue age ends when a project leaves the queue

**Decision.** The panel's `queue_age_days` counts the days from a project's request to the day it withdrew or began operating. For a project still in the queue, it counts to the date the data runs to: 31 December 2025 for Berkeley Lab's spreadsheet (`lbnl_data_end` in `src/config.py`), or the day PJM's live queue is downloaded. A project whose status the panel doesn't recognise counts to its withdrawal or operating date if it has one, and otherwise to the end of the data; none of Berkeley Lab's PJM projects has such a status. The age is blank when the request date or the end date is missing, or the end date falls before the request date. The panel also keeps the two dates, as `withdrawn_date` and `operational_date`.

**Why.**
- **Time in the queue stops when a project leaves it.** The median withdrawn project, the middle one by time in the queue, withdrew 714 days, about two years, after it applied. Counted to the day I built the panel, 30 November 2026, the median would be about 8.7 years. For operating projects, it is 1,150 days, about three years, against over 15 years.
- **Berkeley Lab measures time in the queue the same way.** Its spreadsheet times projects from request to withdrawal and from request to commercial operation (its sheets 28 and 37 to 40).
- **The statuses are as of a known date.** The spreadsheet gives each project's status "as of the end of 2025", so an active project was last known to be active then.

**Alternatives.**
- **Counting every project to today.** It overstates the age of every project that has left the queue, and every age changes with the day the panel is built.
- **Counting every project to the end of the data.** Every build would give the same ages, but they would still be wrong for projects that left the queue.
- **Keeping only the dates,** and leaving the agent to work out each age in SQL. Every question about time in the queue would then depend on the agent getting that rule right.

**Evidence.** In the pinned spreadsheet, 86 withdrawn PJM projects have no withdrawal date, 7 operating ones have no operating date, and 5 have an end date before their request date. With the 48 that have no request date, 146 projects have no queue age. Tests check a project of each status, one that leaves the queue the day it applied, and each way an age can be blank. They also check that both sources keep the two dates under their own column names, and that the live queue counts to the day it is downloaded.

**Trade-offs.**
- A project still waiting today has been in the queue longer than its age says, by the time since the end of 2025.
- Twelve withdrawal dates come after the end of 2025, though no request or operating date does, so for these projects the data runs a little past the date its statuses are given for. 11 withdrawn projects withdrew between 6 and 16 January 2026, such as AJ1-010, and their ages run to those dates. AH1-341 is active but has a withdrawal date of 13 January 2026, and its age runs to the end of 2025, as for any active project.
- The end date is fixed for the pinned release. A build from another release with `--file` still counts to 31 December 2025, unless `LBNL_DATA_END` gives that release's date. The build says so.

## Fuel types

**Decision.** The panel's `fuel_type` gives coal, nuclear, oil and diesel types of their own, as Berkeley Lab does, alongside solar, wind, storage, solar with storage, gas and hydro. Other hybrids, and projects Berkeley Lab lists as other, are `other`.

**Why.** Together these four are 292 of PJM's projects. Without their own types, a question about coal or nuclear projects couldn't be answered from the panel.

**Alternatives.**
- **Keeping them in `other`.** The agent couldn't tell a coal plant from a hybrid or a project Berkeley Lab lists as other.
- **One type for coal, oil and diesel.** A question about any one of them couldn't be answered, and nuclear would still need its own type.
- **A type for each hybrid.** The 15 hybrids other than solar with storage come in 9 combinations. The largest, wind with batteries, has 4 projects.
- **Keeping Berkeley Lab's own label in a second column.** The agent would have two fuel columns to choose between, and the types above already follow Berkeley Lab's labels.

**Evidence.** In the pinned spreadsheet, Berkeley Lab labels 138 PJM projects coal, 77 nuclear, 53 oil and 24 diesel, and 324 other. A test checks that these four labels get their own types, and that a hybrid such as wind with batteries, and Berkeley Lab's other, stay `other`. Another checks that the query tool's description lists every fuel type.

**Trade-off.** The 15 other hybrids stay in `other`, so a question about, say, wind with batteries can't be answered from `fuel_type`.

## Which reports `make fetch` downloads

**Decision.** `make fetch` looks for reports for active and withdrawn projects in PJM's AG1 queue window or an earlier one (`pdf_last_window` in `src/config.py`). It takes the most recent applications first, with ties broken by queue ID. It moves past any project that has no report at either of the two addresses it tries, and stops once it has 25 reports (`MAX_PDFS`) or has tried 50 projects (two for each report it wants, `pdf_candidates_per_report`). An address has no report when PJM answers 404 or 410 (not found, or gone). If PJM's site can't be reached, or answers with a redirect or any other error, such as a refusal or a server error, the fetch stops at once and exits with an error. `python -m src.fetch_pdfs --ids` fetches named projects' reports instead.

**Why.**
- **The later windows' reports aren't at these addresses.** None of the 21 projects I tried from the AG2, AH1 and AH2 windows has a report at either one.
- **A queue ID names its window, and a date doesn't.** Berkeley Lab dates 10 AG1 projects 1 or 2 October 2020, after the window's other applications. Six of them are active or withdrawn, and three of those have reports: AG1-462, AG1-470 and AG1-483.
- **Some projects have no report,** such as AG1-392A, AG1-392B and AG1-392C, which come first. Moving past them keeps the sample at 25.
- **Only "not found" means there is no report.** A refusal, a request to slow down or a server error says nothing about whether a report exists. Counting one as no report would quietly drop projects from the sample.
- **Limits on the search.** 4,356 projects qualify. If PJM's site is down, every request fails. If each one waited out its 60-second timeout, with two retries, trying 50 projects would take about 5 hours, so the fetch stops at the first failure. If PJM moved its reports, every project would seem to have none, so the fetch also stops after 50 projects.

**Alternatives.**
- **A cutoff by request date,** such as before 1 October 2020. It leaves out the AG1 projects that Berkeley Lab dates in October.
- **Trying exactly 25 projects.** Each one without a report would leave the sample a report short.
- **A hand-picked list.** It could give a more varied sample (see [future work](future_work.md)), but someone would have to choose it and keep it in step with the data.

**Evidence.**
- On 30 November 2026, `make fetch` tried 28 projects. AG1-392A, AG1-392B and AG1-392C had no report, and it took the next 25. PJM answered 404, without redirecting, at both addresses for each of the three.
- Tests check that the selection keeps to the windows up to AG1 whatever the dates, takes projects that applied on the same day in order of queue ID, and reads both forms of queue ID, such as AG1-462 and T179, including those that end in a letter.
- Tests check that the fetch moves past projects without a report until it has enough, counts reports already on disk, stops at its limit of projects, and fetches named projects once each, reporting any queue ID the panel doesn't hold.
- Against a stand-in for PJM's site, tests check that the fetch:
  - treats a 404, a 410 or a web page sent in place of a PDF as no report;
  - stops, naming the error, at a refusal, a request to slow down, a redirect or a server error, or when the site can't be reached;
  - leaves nothing that a later run would skip when a download is interrupted.

**Trade-offs.**
- The sample is still narrow: 22 of the 25 applied on the same day, and 12 are 5 MW or smaller.
- If PJM publishes later windows' reports at these addresses, `pdf_last_window` has to be moved on by hand.
- A passing error, such as a request to slow down, stops the fetch too. Running it again carries on, skipping the reports already downloaded.

## Checking the extracted costs against Berkeley Lab's

**Decision.** `python -m src.extract --validate` sets each extracted cost per kW beside the one in Berkeley Lab's PJM cost data, which its researchers read by hand from PJM's studies of 1,127 projects. For each project in both, it prints the two costs, the difference (the extracted cost minus Berkeley Lab's), the megawatts each was divided by, and the study Berkeley Lab read. Like the Queued Up spreadsheet, the file is pinned by its address and SHA-256 checksum in `src/config.py` (`lbnl_costs_url` and `lbnl_costs_sha256`). It is downloaded into `data/raw/costs/` the first time it's needed. The command calls no model.

**Why.**
- **An independent check on more projects.** The file covers 13 of the 25 default projects, and AF1-236. I read three reports by hand.
- **The same studies.** For all 14, the report `make fetch` or `--ids` downloads is the study Berkeley Lab read: the same type and the same month. So a gap comes from the definitions or from a misread, not from comparing different studies.
- **The megawatts matter as much as the dollars.** AF1-236's report gives 1,210 MW of output, of which PJM counts 459.8 MW as capacity, and Berkeley Lab divides by the 1,210. Divided by 459.8 MW, the same cost would be $1,029.86 per kW. Showing the megawatts each side used makes a gap like this easy to trace.

**Alternatives.**
- **Only the three projects I read by hand** (AC2-093, AF1-236 and AF2-353). That check stays, but three projects that I chose say little about the rest.
- **Converting both costs to one definition first,** for example mine to 2022 dollars. It would hide where the two differ. And Berkeley Lab says only that it converts with a GDP deflator, an index of prices across the economy, not what factor it applies to each study, so my conversion could differ from its own. Settling the definition is [future work](future_work.md).
- **The Queued Up spreadsheet.** It holds no costs.
- **Committing the file.** It states no open licence, so, like PJM's reports, it is downloaded for local use and kept out of Git.

**Evidence.**
- On 1 December 2026 I ran `--validate` on a copy of the panel holding only the cost I read by hand from AF1-236's report. It downloaded the file, matched its checksum, and printed $391.35 per kW beside Berkeley Lab's $418.46, a difference of −$27.11, both divided by 1,210 MW.
- I set the first page of each of the 14 reports beside the study type and date Berkeley Lab gives. Seven of the default projects' reports are system impact studies, and six combine a feasibility study with a system impact study, which Berkeley Lab lists as system impact. AF1-236's is a system impact study.
- Berkeley Lab's figures come back to the reports' own. For AF1-236, its $418.46 is the report's $473,529,878 of network upgrades plus $2,400,000 for two substation breakers, which the report counts as part of the physical connection, divided by 1,210 MW and raised by 6.4% to 2022 dollars. So of the gap of $27.11 per kW, $1.98 is the breakers and $25.13 the conversion. For the 2021 studies I checked, the rise is 2.1%.
- For four default projects, AG1-330, AG1-335, AG1-336 and AG1-337, the report's cost summary gives "Total System Network Upgrade Costs $0" and lists the substation and line work as part of the physical connection. Berkeley Lab counts most of that work as network cost: $405.43, $928.25, $1,638.58 and $575.47 per kW. So for these, a correct extraction will show all of Berkeley Lab's figure as the gap.
- Tests check that only projects in both are compared, that the megawatts shown follow the same rule as the cost, that the file's own sheet and column names are read, and that nothing is downloaded when there are no extracted costs. They also check that a failed download, or a file with another checksum, is reported rather than used, and that running it without a panel says to build one.

**Trade-offs.**
- A gap isn't by itself a mistake, because the definitions differ. The output says so.
- The file only covers projects that applied by 31 March 2021, with studies up to September 2022, so it can't check later projects.
- If Berkeley Lab replaces the file, the address and checksum have to be updated by hand.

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

## The PDFs are read with PyMuPDF and PyPDF directly

**Decision.** `src/ingest_pdfs.py` calls PyMuPDF, or PyPDF with `--loader pypdf`, itself, instead of going through the PDF loaders of `langchain-community`, a collection of add-ons to LangChain. It makes the same pages the loaders made: each page's text and, with PyMuPDF, every table found on the page in Markdown, in the same place. So the passages, and the cost of embedding them, stay the same.

**Why.**
- LangChain [retired `langchain-community`](https://github.com/langchain-ai/langchain-community/issues/674) in May 2026, and it is no longer actively maintained. Every `make embed` printed a warning saying so.
- The project used only its two PDF loaders, and the code that replaces them is about 30 lines.
- Four packages leave the install: `langchain-community`, and `langchain-classic`, SQLAlchemy and `httpx-sse`, which only it needed.

**Alternatives.**
- **Keeping `langchain-community`** at its pinned version. It still works, but gets no more fixes.
- **[`langchain-pymupdf4llm`](https://github.com/pymupdf/langchain-pymupdf4llm),** a LangChain package from PyMuPDF's makers. It turns each page into Markdown in its own way, so every passage would change, and I'd need the paid runs to check that the extraction still finds the costs.
- **Another PDF library.** That would change the passages too. Comparing readers is in [future work](future_work.md).

**Evidence.**
- I read every PDF I have, 34 files with 1,556 pages, with both the old loaders and the new code: 28 AG1 reports, including the default 25, five reports of AC2-093, AF1-236 and AF2-353 of up to 206 pages, and the test fixture. Every page came out the same, with both readers.
- For every short text made of a letter, spaces and line breaks, and 300,000 random longer ones, each with no table, one or two, the new code puts the tables where the old loader's own code does: 938,288 cases, with no difference.
- The embedding dry run on the default 25 reports gives 5,499 passages and 1,980,104 tokens with either the old loaders or the new code.
- Tests check that a page with a footer and two tables comes out exactly as each old loader made it. They also check where a table goes on a page, that a ruled cost table keeps each cost and its amount on one row, that `--loader pypdf` adds no tables, and that pages are numbered from 0.

**Trade-offs.**
- To keep the passages the same, the new code keeps two habits of the old loader. A table's text appears twice, once as the page reads and once in Markdown. And in PJM's reports the Markdown goes at the end of the page, after its footer, not where the table is.
- A passage now records only its page, project and file name. The old PyMuPDF loader also stored 14 details of the PDF, such as its file path, page count and creation date, and the PyPDF one as many as the file holds. Nothing read them.

## Every installed package is pinned

**Decision.** `requirements.in` lists the 24 packages the project uses directly, each at an exact version. `make lock` runs [uv](https://docs.astral.sh/uv/), a tool that works out which versions of Python packages fit together, to pin these and every package they need in `requirements.txt`: 139 packages, for Python 3.11 to 3.14. Where a package needs a different version on some systems, a condition picks it. numpy, for example, is 2.4.6 on Python 3.11, and 2.5.5, which needs Python 3.12 or later, from 3.12. `make install` and the GitHub checks install `requirements.txt` with pip, Python's standard installer. Every pinned package has a ready-made version for Linux on 64-bit Intel, AMD or Arm processors with glibc, its standard system library, at version 2.28 or later, for Windows with an Intel or AMD processor, and for Macs with Apple silicon and macOS 14 or later.

**Why.** `requirements.txt` used to pin only the packages the project uses directly. pip chose the newest release of the more than 100 others they need on the day of the install, so a new release of any of them could change or break an install with no change to this repository.

**Alternatives.**
- **`pip freeze`,** which lists what one environment has installed. It would pin what one Python version on one system needs, such as numpy 2.5.5, which doesn't install on Python 3.11.
- **pip-tools,** the older tool for this job. [Its README](https://github.com/pypa/pip-tools#cross-environment-usage-of-requirementsinrequirementstxt-and-pip-compile) says to run it on each Python version and system separately, so each would need its own file.
- **A fingerprint (hash) of every file,** which pip checks before it installs anything. It guards against a download being swapped for another file, but makes `requirements.txt` nine times longer: 4,333 lines rather than 476.
- **uv's project mode,** which lists the packages in `pyproject.toml`, Python's standard project file, and pins them in `uv.lock`, which only uv reads. Installing would then need uv. pip reads `requirements.txt`, so installing still needs only Python.

**Evidence.** I installed `requirements.txt` into new virtual environments, separate installs of Python and its packages, for Python 3.11 and 3.14 with uv, and for 3.13 with pip, as `make install` does, and every test passed in each. Running `make lock` again gives the same file. The GitHub checks install it with pip on Linux, with Python 3.11 and 3.14. Asked to use only ready-made packages, uv finds one for every pinned package on each system above, with Python 3.11 and 3.14. A test checks that `requirements.txt` pins each package in `requirements.in` at the same version.

**Trade-offs.**
- Exact versions can rule out older computers. The pinned onnxruntime, which Chroma needs, has no ready-made package for Intel Macs, for macOS 13 or earlier, or for Linux with a glibc older than 2.28, so `make install` fails on them. `requirements.in` leaves onnxruntime unpinned, and on a Mac with Apple silicon and macOS 13, with Python 3.11 to 3.13, uv finds a ready-made package for everything it needs, with an older onnxruntime. So there, after `make install` fails, `.venv/bin/pip install -r requirements.in` should work.
- Changing a package needs uv as well as pip: edit `requirements.in`, then run `make lock`.
- Nothing updates by itself, security fixes included. `make lock` keeps the versions already in `requirements.txt` where they still fit. To move them to the newest versions, delete `requirements.txt` and run `make lock`. The 24 packages in `requirements.in` move only when I change them there.
