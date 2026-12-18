## Recall {#recall}

At the end of study, context most closely resembles the states associated with recent items. Before the first recall, the model also reinstates some of the context present at the start of the list. The relative contributions of these two cues influence where recall begins.

Each studied item receives support according to how strongly it is associated with the current context. After the first recall, similarity to the most recently recalled item can provide additional support.

### When does recall end? {#stopping}

As recall proceeds, the cue may bring to mind items the person has already recalled. The model becomes more likely to stop when these items receive more support relative to the items still available. Two people who have each recalled four words can therefore differ in their probability of recalling a fifth, depending on which words they recalled and in what order.

Before the first recall, all the studied items are still available. The probability of recalling nothing is therefore set separately. It is fixed at 0.001 by default. It can be [estimated](configure.qmd#initial-stopping) if empty recall sequences are frequent. Recall necessarily ends once every studied item has been recalled.

### Which item comes to mind next?

If recall continues, the model chooses among the remaining items. Items with greater support are more likely to be recalled. Choice sensitivity determines how strongly differences in support affect this choice.

The recalled item reinstates some of its associated context, changing the cue for the next recall. It remains relevant to the decision to stop, although it can no longer be recalled. No new associations are formed during recall.

::: {.callout-note collapse="true" appearance="simple"}
## Stopping and item choice equations

Reinstate the start vector using the [context update](#study) with $\beta_{\mathrm{start}}$. After recalling item $j$, use its normalised item-to-context input with $\beta_{\mathrm{rec}}$. For temporal CMR the support for item $i$ is

$$
a_i=(M^{CF}\mathbf c)_i+s S_{ji}.
$$

The semantic term is zero before the first recall and whenever semantic associations are omitted. Let $U$ contain the unrecalled items and $R$ the recalled items. The raw support ratio uses $x_i=\max(a_i,10^{-6})$ for each studied item, before applying choice sensitivity. For nonempty $U$ and $R$,

$$
p_{\mathrm{stop}}=\min\left(1-|U|2^{-23},\ a+\exp\left[-g\,\frac{\sum_{i\in U}x_i}{\sum_{i\in R}x_i}\right]\right).
$$

Here $a$ is the baseline probability of stopping and $g$ is the ratio coefficient. Before the first recall the exponential term is zero. The ceiling reserves a small probability for continuing while items remain. When $U$ is empty, $p_{\mathrm{stop}}=1$.

For item choice the implementation first masks the episodic component, then adds the semantic term. With $m$ the maximum of these values across item codes, each $i\in U$ has weight

$$
w_i=(a_i/m)^\tau+2^{-23}, \qquad
P(i)=(1-p_{\mathrm{stop}})\frac{w_i}{\sum_{k\in U}w_k}.
$$

When $m=0$ the power term is zero and the available items are equally likely conditional on continuing. Semantic support for an unavailable item can enter $m$ but that item receives zero choice probability.
:::

## Fitting and simulation {#likelihood}

The likelihood includes the probability of continuing at every observed recall and the probability of stopping when the sequence ends. For a participant who recalls *dog*, then *tree*, and stops, the model must account for all three outcomes. An empty sequence contributes the probability of stopping immediately.

For each list with recalls $i_1,\ldots,i_n$ and history $H_r$ comprising the study list and first $r$ recalls, the likelihood is

$$
\mathcal L = \left[\prod_{r=1}^n P(i_r\mid H_{r-1})\right]p_{\mathrm{stop}}(H_n).
$$

The first zero marks termination. Further zeros contribute probability one. If all items are recalled, termination is certain. The fitting procedure minimises the summed negative log likelihood, either for each participant or for the pooled sample. A simulation draws successive responses until the model stops or exhausts the list. The number of recalls can vary across simulations.
