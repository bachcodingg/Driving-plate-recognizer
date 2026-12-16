# AI usage log

Log AI tool use as it happens. The report's AI declaration is written from this table.

| Date | Member | Tool | Task | What was kept |
|---|---|---|---|---|
| 2026-12-11 | Bach | Claude Code | Generate the initial repo skeleton from the project plan (parser, models, training/eval scripts, GUI, CI) | Full skeleton, to be reviewed per module by the assigned reviewer |
| 2026-12-14 | Bach | Claude Code | Find a working CCPD mirror, fix a Windows DataLoader pickling bug in evaluate.py and the run selection in figures.py, write the two-stage Kaggle pipeline, draft the report | Fixes and pipeline kept after review; report draft to be rewritten per section by its owner |
| 2026-12-15 | Bach | Claude Code | Diagnose Model B's low accuracy on val (shifted segmentation) and write the template-fit segmenter; speed up LocNet's data path and add the full-schedule retrain to the final Kaggle stage; fill measured values into the report draft | Code kept after review and tests; diagnosis and numbers checked against the run logs |
| 2026-12-16 | Bach | Claude Code | Check the final Kaggle run (test opened once) for evaluation bugs, measure laptop latency, write the results, discussion and conclusion from the result files, build the PDF (`scripts/build_report.py`), draft the demo video script | Numbers checked against `reports/results/`; text reviewed and edited by me |
