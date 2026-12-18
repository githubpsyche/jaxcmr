A free parameter is estimated within the range shown. A fixed parameter keeps its stated value. A tied parameter takes the value of another parameter. An inactive parameter has no effect on recall.

In the table, ε (epsilon) is 2⁻⁵², about 2.22 × 10⁻¹⁶. The range ε to 1 − ε keeps estimates strictly between zero and one.

:::: {.table-responsive role="region" aria-label="Model parameters" tabindex="0"}
::: {style="min-width: 48rem;"}

| Parameter | [Symbol]{.text-nowrap} | Default | Interpretation | Reference setting |
|-------------------|----------|-------------|------------------|------------------|
| `encoding_drift_rate` | [β~enc~]{.text-nowrap} | Free, ε to 1 − ε | How much a studied item changes temporal context. | 0 leaves temporal context unchanged during study. |
| `start_drift_rate` | [β~start~]{.text-nowrap} | Free, ε to 1 − ε | How much of the initial context is reinstated at the outset of recall. | 0 preserves the context at the end of study. |
| `recall_drift_rate` | [β~rec~]{.text-nowrap} | Free, ε to 1 − ε | How much of the temporal context associated with a recalled item is reinstated. | 0 prevents temporal reinstatement. Check tied rates. |
| `learning_rate` | [γ~FC~]{.text-nowrap} | Free, ε to 1 − ε | Strength of learning from items to context. Larger values reduce the initial association. | 0 prevents new item-to-context learning. |
| `shared_support` | [α]{.text-nowrap} | Free, ε to 100 | Initial support from another item's context unit. | 0 removes initial support from other item units. |
| `item_support` | [δ]{.text-nowrap} | Free, ε to 100 | Initial support from the item's own context unit. | Set equal to shared_support to remove the matching advantage. |
| `primacy_scale` | [φ~s~]{.text-nowrap} | Free, ε to 100 | Increase in context-to-item learning for the first item on the list. | 0 removes primacy. |
| `primacy_decay` | [φ~d~]{.text-nowrap} | Free, ε to 100 | How quickly the early study advantage fades. | 0 gives a constant increment. Use primacy_scale = 0 to remove it. |
| `choice_sensitivity` | [τ]{.text-nowrap} | Free, ε to 100 | How strongly differences in support affect which item is recalled next. | 1 gives proportional choice. There is no off setting. |
| `semantic_scale` | [s]{.text-nowrap} | Free, ε to 10 with a matrix, inactive otherwise | Contribution of similarity to the most recently retrieved item. Requires a similarity matrix. | 0 removes the semantic cue. |
| `stop_probability_scale` | [a]{.text-nowrap} | Fixed at `0.001` | Probability of stopping before the first retrieval. A withheld item can precede the first report. | 0 removes baseline stopping only. |
| `stop_probability_growth` | [g]{.text-nowrap} | Free, 0.002 to 150 | Higher values make recall more likely to continue at a given support ratio. | No neutral value. Must be positive. |
| `learn_after_context_update` |  | Fixed at `False` | Learn with context after each study update. | False uses the preceding context. |
| `allow_repeated_recalls` |  | Fixed at `False` | Keep recalled items available. | False excludes repeats. Set by the specification. |
| `emotion_scale` | [E]{.text-nowrap} | Free, ε to 10 | Strength of associations from source context to emotional items. | 0 removes source support with multiplicative learning. Check tied effects. |
| `emotion_encoding_drift_rate` | [β~enc~ (source)]{.text-nowrap} | Fixed at `1.0` | How much a studied item changes source context. | 0 prevents source drift during study. |
| `emotion_recall_drift_rate` | [β~rec~ (source)]{.text-nowrap} | Tied to `recall_drift_rate` | How much a recalled item changes source context. | 0 prevents source drift during retrieval. |
| `temporal_emotion_scale` | [T]{.text-nowrap} | Tied to `emotion_scale` | Increase in the strength of associations from temporal context to emotional items. | 0 removes extra temporal learning. |
| `modulate_emotion_by_primacy` |  | Fixed at `True` | Scale the association from source context to an emotional item by the primacy factor. | False uses additive learning. |
| `phi_emot_modulates_temporal` |  | Fixed at `True` | Strengthen associations from temporal context to emotional items. | False omits temporal enhancement. Set by the specification. |
| `modulate_temporal_emotion_by_primacy` |  | Fixed at `False` | Multiply the temporal enhancement by primacy. | False uses a constant increment. |

:::
::::
