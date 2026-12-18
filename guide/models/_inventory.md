| Specification | Assumption about memory search | Extra fields | Fitting |
|---|---|---|---|
| [`CMR`](cmr.qmd) | Recalling an item reinstates its temporal context, favouring items studied nearby. | None | Likelihood or MSE |
| [`eCMR_source_only`](source-only.qmd) | Emotion strengthens associations from source context to items. | `pres_itemids`, `valence` | Likelihood or MSE |
| [`eCMR_broad`](broad.qmd) | Emotion strengthens associations from both source and temporal context to items. | `pres_itemids`, `valence` | Likelihood or MSE |
| [`CMR3_simplified`](cmr3-simplified.qmd) | Positive and negative contexts guide retrieval. Every retrieval is reported once. | `pres_itemids`, `valence` | Likelihood or MSE |
| [`CMR3_monitored`](cmr3-monitored.qmd) | A retrieved item is reported if its temporal and valence contexts match sufficiently. | `pres_itemids`, `valence` | MSE |
| [`CMR2_monitored`](cmr2-monitored.qmd) | Reporting depends on the match between retrieved and current temporal context. | None | MSE |
