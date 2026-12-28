# Score observation weeks by replay

The observation's source time determines its week. The weekly scorer uses the submitted model, the preceding week's archive as warm-up, and the same recorded availability order as local replay. Everbench finalizes the score after the cohort's resolutions settle so late resolutions stay with their original week.

New archives also store the live predictions for each observation in the `predictions` column. Each entry identifies the model registration and artifact, records the prediction time and status, and stores the original output as JSON. Skipped predictions have a null output. An empty list means Everbench had no stored model result for that observation when it created the archive. Earlier archives lack this column.

For models that call an external API, Everbench calculates the weekly score from the predictions in the source-week archive. The scorer uses the same metric as the replayed models. The leaderboard shows coverage for recorded scores and ranks scores with complete coverage.
