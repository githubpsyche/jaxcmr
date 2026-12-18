## Memory search

At the outset of recall, both components of context shift towards their start-of-list states. Each item receives support from temporal context and source context. After the first recall, the item most recently recalled can also cue [semantically related items](semantics.qmd).

Search is more likely to end when the cue strongly favours items already recalled relative to those still available. If search continues, an item is selected from those remaining. It reinstates some of its temporal and source context, changing the cue for the next recall. The two components update at the same rate during recall unless `emotion_recall_drift_rate` is specified separately.

The [stopping and choice equations](cmr.qmd#stopping) apply to the sum of these contributions. The [likelihood](cmr.qmd#likelihood) includes each successive response and the decision to stop. Simulations generate both the order and the number of correct, unrepeated recalls.

::: {.callout-note collapse="true" appearance="simple"}
## Context representation and retrieval equations

Apply the [CMR study equations](cmr.qmd#study) separately to the temporal ($T$) and source ($S$) components, with their respective learning weights. Both item-to-context matrices use $\gamma_{FC}$. The source vector has three units representing list onset, emotional items and neutral items. At list onset only the first unit is active. Initially, $M^{FC}_S$ maps each item onto its category with strength $1-\gamma_{FC}$ and $M^{CF}_S$ is zero.

The study drift rates are $\beta_{\mathrm{enc}}$ and $\beta_{\mathrm{enc}}^s$ (default 1). Both components reinstate their initial states at rate $\beta_{\mathrm{start}}$ before recall. The recall drift rates are $\beta_{\mathrm{rec}}$ and $\beta_{\mathrm{rec}}^s$ (default $\beta_{\mathrm{rec}}$). Support for item $i$ after recall of $j$ is

$$
a_i=(M^{CF}_T\mathbf c_T)_i+(M^{CF}_S\mathbf c_S)_i+s S_{ji}.
$$

The last term is zero at the start of recall or in the absence of semantic associations. The stopping rule sums support over studied items in each of two sets, those already recalled and those remaining, before applying the choice exponent.
:::
