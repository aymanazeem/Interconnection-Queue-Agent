# Future work

Changes I plan or propose, starting with the most urgent.

## Next

- **Run the paid steps.** Embed the reports, extract their costs and run the evaluation. Then add the reports of AC2-093, AF1-236 and AF2-353, which aren't in the default sample, check their extracted costs against the figures I read from them by hand, and compare the 14 projects that Berkeley Lab covers (13 of the default 25, and AF1-236) with its costs (`python -m src.extract --validate`). This needs OpenAI credits.

## Method

- **Choose a more varied sample of reports.** Of the default 25, 22 applied on the same day, and 12 are 5 MW or smaller. A better rule could set a minimum size, prefer system impact studies and spread the choice across queue windows.
- **Settle the cost definition.** Either match Berkeley Lab's (every cost except attachment facilities, divided by nameplate capacity, in 2022 dollars) or keep mine. For four of the default projects, a correct extraction gives $0 per kW, where Berkeley Lab gives $405 to $1,639 ([why](decisions.md#checking-the-extracted-costs-against-berkeley-labs)). `--validate` will show how far apart the two are once costs are extracted.
- **Check which megawatts the extraction copies.** AF1-236's report gives 1,210 MW of output, of which PJM counts 459.8 MW as capacity, so its cost is $391.35 or $1,029.86 per kW, depending on which one the model takes. Each of the 25 default reports gives both sizes on its title page, and in 22 of them the capacity is smaller. `--validate` shows the megawatts used beside Berkeley Lab's.
- **Compare PDF readers.** On my laptop, PyMuPDF took about 140 seconds to read AG1-321's 65-page report with its tables added in Markdown, a simple text format, and gave 365,148 characters. Without the Markdown tables it took under half a second and gave 133,495. I haven't measured whether the tables help the extraction.

## Scope

- **More grid operators.** The panel has an `iso` column for the operator, but queue IDs repeat across operators: 151 of PJM's also appear in other regions. The table's key would need to include the operator.
- **Other grid operators' study reports,** where they publish them.
- **A withdrawal model.** Once enough costs are extracted, a statistical model trained on past withdrawals could give a calibrated probability, in place of the agent's reasoning.
