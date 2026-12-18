## Valence and arousal

In the [CMR3 account of Cohen and Kahana (2022)](https://memory.psych.upenn.edu/files/pubs/CoheKaha22.pdf#page=5), a negative word and a positive word evoke different emotional states. In [eCMR](source-only.qmd), both evoke the same emotional category. A second distinction concerns neutral words. In CMR3 a neutral word has no valence feature of its own. It can nevertheless acquire an association with the emotional context in which it appeared.

Supply `valence` in study order. With zero for neutral words and one for emotional words the model uses only one emotional channel. To distinguish negative from positive words give them opposite signs. Use zero for the neutral point of a rating scale.

Arousal determines how much stronger the learned associations to an item become. You can give each item a separate nonnegative `arousal` score in study order. If that field is absent, the absolute magnitude of `valence` supplies the score. For binary input this gives an enhancement to the emotional items alone. To examine valence with no extra learning, set `fixed = {"arousal_scale": 0}`. A neutral word with a separate high arousal score can receive a learning advantage.

## Study {#study}

The [CMR study equations](cmr.qmd#study) apply separately to temporal and valence context. Both begin with just the start unit active. Temporal context has an additional unit for each item. Valence context has two additional units, one for negative experiences and one for positive experiences. An item initially cues its own temporal unit and its valence unit, if any, with strength $1-\gamma_{FC}$. Initial support from valence context to every item is zero.

By default the model learns in both directions using the state immediately preceding each study update. Both item-to-context associations use $\gamma_{FC}$. Each component of context updates from its own normalised input. A zero input contributes no new information and scales the old state by $\sqrt{1-\beta^2}$. A change of valence does not insert a disruption event.

::: {.callout-note collapse="true" appearance="simple"}
## Learning from context to items

Let $r_i$ be arousal, $g_A$ be `arousal_scale`, and $\gamma_{\mathrm{emot}}$ be `emotion_scale`. Counting positions from zero, the primacy factor is $p_t=1+\phi_s\exp(-\phi_d t)$. The learning weights in the temporal and valence matrices are

$$
w^T_{ti}=p_t(1+g_A r_i),\qquad
w^E_{ti}=\gamma_{\mathrm{emot}}p_t(1+g_A r_i).
$$

The linear mapping from a score to a learning multiplier is specific to these adaptations. Setting $g_A=0$ gives the multiplier of one used in [Cohen and Kahana's word-list fits](https://memory.psych.upenn.edu/files/pubs/CoheKaha22.pdf#page=10). Learning from valence context can still influence recall.
:::

## Retrieval cues

Before recall both components of context move towards their initial states at rate $\beta_{\mathrm{start}}$. Each item receives support from both components. After retrieval of item $j$, the [additive semantic cue](semantics.qmd) supplies a third contribution if a matrix is present.

$$
a_i=(M^{CF}_T\mathbf c_T)_i+(M^{CF}_E\mathbf c_E)_i+sS_{ji}.
$$

Retrieving an item reinstates its associated temporal and valence context. By default the valence drift rate during retrieval equals its study rate. Free `emotion_recall_drift_rate` to estimate it separately. Learning ends with study.
