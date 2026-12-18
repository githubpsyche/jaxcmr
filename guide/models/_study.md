## Study {#study}

Temporal context is a representation of recently experienced events. When a person studies a word, the word changes this representation. Some information about earlier words persists. The more context changes with each word, the less the contexts of successive words have in common.

The model learns associations in both directions. An association from a word to context allows the word to reinstate its study context later. An association from context to a word allows that context to cue recall of the word. By default, both associations are formed with the context present just before the word changes it.

The first few items on the list form particularly strong associations from context to items. This advantage declines over successive study positions and contributes to the greater probability of recalling early items, the primacy effect.

::: {.callout-note collapse="true" appearance="simple"}
## Representation and learning equations

Each list begins with a fresh context and two associative matrices. The feature vector $\mathbf f_i$ has a single active unit identifying item $i$. Repeated presentations of an item share that unit. Temporal context $\mathbf c$ contains one unit per item and an additional unit representing the start of the list. Initially only the start unit is active.

Using column vectors, $M^{FC}$ maps item features to context. Initially $M^{FC}\mathbf f_i=(1-\gamma_{FC})\mathbf e_i$, where $\mathbf e_i$ identifies the corresponding context unit. In the reverse direction, each item unit in context initially provides support $\delta$ to the matching item and $\alpha$ to each other item. The start unit provides zero initial support.

The item retrieves a contextual input $\mathbf u=M^{FC}\mathbf f_i$ normalised to unit length. A zero input remains zero. Context changes according to

$$
\mathbf c'=\rho\mathbf c+\beta\mathbf u,\qquad
\rho=\sqrt{1+\beta^2[(\mathbf c^\top\mathbf u)^2-1]}-\beta\mathbf c^\top\mathbf u .
$$

For nonzero input, $\rho$ maintains the length of the unit context vector. During study $\beta=\beta_{\mathrm{enc}}$. At study position $t$, counting from zero and ignoring padding, the primacy factor is $p_t=1+\phi_s\exp(-\phi_d t)$. Learning adds

$$
\Delta M^{FC}=\gamma_{FC}\mathbf h\mathbf f_i^\top,\qquad
\Delta M^{CF}=w_t\mathbf f_i\mathbf h^\top .
$$

For `CMR`, $w_t=p_t$. The default is $\mathbf h=\mathbf c$. Setting `learn_after_context_update=True` gives $\mathbf h=\mathbf c'$ instead. In both cases $\mathbf c'$ becomes the cue for the next event.
:::
