## From retrieval to report

A person may think of *river*, decide it belongs to a different occasion and withhold it. Thinking of *river* can still bring another word to mind. This is the distinction between retrieval and reporting in [CMR2](https://memory.psych.upenn.edu/files/pubs/LohnEtal15.pdf#page=4) and [CMR3](https://memory.psych.upenn.edu/files/pubs/CoheKaha22.pdf#page=7).

At each attempt, the model decides whether to stop. If search continues, it draws one of the studied items. The item evokes a context. The model compares it with the context just before retrieval. It reports the item if the match reaches `monitoring_threshold`.

Every retrieval changes context, temporarily suppresses the item and provides the next semantic cue. This includes a word the person withholds. A word can come to mind again and pass monitoring later. The simulation records the first accepted report of each word, matching the data used for fitting. `report_total` counts all accepted reports including repetitions. `retrieval_total` includes withheld retrievals as well.

::: {.callout-note collapse="true" appearance="simple"}
## Context match, stopping and choice

The match is the dot product of the normalised input retrieved through item-to-context memory with the current context. CMR2 uses temporal context alone. CMR3 adds the corresponding dot product for valence context. The ranges are 0 to 1 and 0 to 2 respectively. A zero criterion allows every retrieval to be reported.

Use the [CMR stopping equation](cmr.qmd#stopping), placing every item retrieved at least once in $R$ and the remaining items in $U$. Compute the ratio from raw support, before applying the choice exponent or suppression. With no previous retrievals stopping has its baseline probability. When every item has come to mind, search ends. An empty report can also result from withholding every retrieval.

All studied items compete if search continues. Divide the [relative-power weight](cmr.qmd#stopping) of item $i$ by $1+h_i$, then normalise over the studied items. Each $h_i$ starts at zero. Set the winning item's $h_i$ to $\omega$ and multiply the other penalties by $\alpha_{\mathrm{ret}}$ after each retrieval. This implements temporary suppression in choice weights. A new retrieval of the same item renews its penalty.
:::

## Fitting and interpretation

Use [mean squared error](../fitting/behaviour.qmd) to fit reported behaviour. Changing the criterion changes which words are reported. With the same random draws, the underlying retrieval sequence is unchanged. The probability assigned to a retrieval cannot be used directly as the probability of the next report. These fits therefore provide behavioural errors and omit sequence likelihood and AIC.

## Relationship to the published models

The published models run timed competitions between accumulators. These adaptations use the [relative-power choice rule](https://memory.psy.vanderbilt.edu/files/pubs/MortPoly16.pdf#page=12) and adapt [support-ratio stopping](https://nealwmorton.com/wp-content/uploads/2019/06/kragetal15.pdf#page=4) to retrieval history. A repeated retrieval renews suppression without consuming an explicit time budget. A direct cue from the last retrieval replaces semantic associations in the context-to-item matrix.

The fitting notebook starts each list afresh. A withheld item in this setting is a studied item whose context fails the test. The [experimental session procedure](sessions.qmd) carries memory across lists so that earlier items can intrude.
