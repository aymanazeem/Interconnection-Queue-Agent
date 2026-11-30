# Future work

Changes I plan or propose, starting with the most urgent.

## Next

- **Move to current OpenAI models.** OpenAI shut down `gpt-4.1-nano`, the extraction model, on 23 October 2026, and shuts down `gpt-4.1-mini`, the agent's model, on 14 January 2027. After the change, I'll check the extracted costs of three reports (AC2-093, AF1-236 and AF2-353) against the figures I read from them by hand, and run the evaluation.
- **Correct the agent's instructions.** Two of its background findings don't match Berkeley Lab's PJM study (see the README's limitations), so I'll correct them and give each finding its source. I'll also remove the instruction to treat a quoted cost as an upper bound, which no cited source supports.
- **Make the evaluation skip checks it can't make.** With no extracted costs, two checks have nothing to compare with, so they pass whatever the answer says.

## Method

- **Choose a more varied sample of reports.** The default 25 all applied on the same day, and 14 of them are 5 MW or smaller. A better rule could set a minimum size, prefer system impact studies and spread the choice across queue windows.
- **Select reports by queue window, not by date.** Berkeley Lab dates 10 projects from the AG1 window 1 or 2 October 2020, so the date cutoff leaves them out. At least one of them, AG1-462, has a report.
- **Fetch named projects' reports,** instead of saving them by hand.
- **Compare the extracted costs with Berkeley Lab's.** Its [PJM cost data](https://eta-publications.lbl.gov/sites/default/files/pjm_costs_2022_clean_data.xlsx) has costs read by hand for 1,127 projects, including AF1-236 and 12 of the default 25. `python -m src.extract --validate` looks for these costs in the Queued Up spreadsheet, which doesn't have them, so it never compares anything.
- **Settle the cost definition.** Either match Berkeley Lab's (every cost except attachment facilities, divided by nameplate capacity, in 2022 dollars) or keep mine and show the difference.
- **Check which megawatts the extraction copies.** AC2-093's report gives 675 MW of output, of which PJM counts 429.4 MW as capacity. Its cost per kW depends on which one the model takes.
- **Count queue age to a fixed date,** such as the end of the data, or the date a project withdrew or started operating.
- **Give coal, nuclear, oil and diesel fuel types of their own.** Berkeley Lab labels 138 of the panel's projects coal, 77 nuclear, 53 oil and 24 diesel, and the panel counts them all as "other".
- **Compare PDF readers.** On my laptop, PyMuPDF took about 140 seconds to read AG1-321's 65-page report with its tables added in Markdown, a simple text format, and gave 365,148 characters. Without the Markdown tables it took under half a second and gave 133,495. I haven't measured whether the tables help the extraction.
- **Move off `langchain-community`,** which provides the PDF readers and is [no longer actively maintained](https://github.com/langchain-ai/langchain-community/issues/674).
- **Let `search_studies` search one project's report,** so a question about one project doesn't bring back passages from others.
- **Allow `WITH` queries in `query_queue`,** and stop queries that run too long.
- **Pin every package,** including the ones the pinned packages depend on.

## Scope

- **More grid operators.** The panel has an `iso` column for the operator, but queue IDs repeat across operators: 151 of PJM's also appear in other regions. The table's key would need to include the operator.
- **Other grid operators' study reports,** where they publish them.
- **A withdrawal model.** Once enough costs are extracted, a statistical model trained on past withdrawals could give a calibrated probability, in place of the agent's reasoning.
