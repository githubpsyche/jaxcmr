A free parameter is estimated within the range shown. A fixed parameter keeps its stated value. A tied parameter takes the value of another parameter. An inactive parameter has no effect on recall.

In the table, ε (epsilon) is 2⁻⁵², about 2.22 × 10⁻¹⁶. The range ε to 1 − ε keeps estimates strictly between zero and one.

| Parameter | Symbol | Default | Interpretation |
|----------------|-----|-----------|------------------|
| `encoding_drift_rate` | βₑ | Free, ε to 1 − ε | How much a studied item changes temporal context. |
| `start_drift_rate` | β₀ | Free, ε to 1 − ε | How much of the initial context is reinstated at the outset of recall. |
| `recall_drift_rate` | βᵣ | Free, ε to 1 − ε | How much of the temporal context associated with a recalled item is reinstated. |
| `learning_rate` | L | Free, ε to 1 − ε | Strength of learning from items to context. Larger values reduce the initial association. |
| `shared_support` | b | Free, ε to 100 | Initial support from another item's context unit. |
| `item_support` | d | Free, ε to 100 | Initial support from the item's own context unit. |
| `primacy_scale` | A | Free, ε to 100 | Increase in context-to-item learning for the first item on the list. |
| `primacy_decay` | k | Free, ε to 100 | How quickly the early study advantage fades. |
| `choice_sensitivity` | τ | Free, ε to 100 | How strongly differences in support affect which item is recalled next. |
| `semantic_scale` | s | Free, ε to 10 with a matrix, inactive otherwise | Contribution of similarity to the most recently recalled item. Requires a similarity matrix. |
| `stop_probability_scale` | a | Fixed at `0.001` | Probability of stopping before the first recall. Sets the minimum thereafter. |
| `stop_probability_growth` | g | Free, 0.002 to 150 | Higher values make recall more likely to continue at a given support ratio. |
| `learn_after_context_update` |  | Fixed at `False` | Learn with context after each study update. |
| `allow_repeated_recalls` |  | Fixed at `False` | Keep recalled items available. |
| `emotion_scale` | E | Free, ε to 10 | Strength of associations from source context to emotional items. |
| `emotion_encoding_drift_rate` | βₑˢ | Fixed at `1.0` | How much a studied item changes source context. |
| `emotion_recall_drift_rate` | βᵣˢ | Tied to `recall_drift_rate` | How much a recalled item changes source context. |
| `temporal_emotion_scale` | T | Tied to `emotion_scale` | Increase in the strength of associations from temporal context to emotional items. |
| `modulate_emotion_by_primacy` |  | Fixed at `True` | Scale the association from source context to an emotional item by the primacy factor. |
| `phi_emot_modulates_temporal` |  | Fixed at `True` | Strengthen associations from temporal context to emotional items. |
| `modulate_temporal_emotion_by_primacy` |  | Fixed at `False` | Multiply the temporal enhancement by primacy. |
