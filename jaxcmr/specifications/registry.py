"""Named free-recall specifications shared by the guide and fitting tools."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

import pandas as pd

from .inputs import validate_similarity, validate_trials

EPS = 2**-52
UNIT = (EPS, 1 - EPS)
POSITIVE = (EPS, 100.0)
SCALE = (EPS, 10.0)
FIELDS = ("subject", "listLength", "pres_itemnos", "recalls")
COMPONENTS = {
    "mfc_create_fn": "jaxcmr.components.linear_memory.init_mfc",
    "mcf_create_fn": "jaxcmr.components.linear_memory.init_mcf",
    "context_create_fn": "jaxcmr.components.context.init",
    "response_policy_create_fn": "jaxcmr.components.support_ratio.RawSupportRatioRelativeChoice",
}


type Bounds = tuple[float, float]
type Setting = Bounds | float | bool | str | None
type Fixed = Mapping[str, float | bool]
type Free = Mapping[str, list[float] | Bounds]


_NEUTRAL = {
    "encoding_drift_rate": "0 leaves temporal context unchanged during study.",
    "start_drift_rate": "0 preserves the context at the end of study.",
    "recall_drift_rate": "0 prevents temporal reinstatement. Check tied rates.",
    "learning_rate": "0 prevents new item-to-context learning.",
    "shared_support": "0 removes initial support from other item units.",
    "item_support": "Set equal to shared_support to remove the matching advantage.",
    "primacy_scale": "0 removes primacy.",
    "primacy_decay": "0 gives a constant increment. Use primacy_scale = 0 to remove it.",
    "choice_sensitivity": "1 gives proportional choice. There is no off setting.",
    "semantic_scale": "0 removes the semantic cue.",
    "stop_probability_scale": "0 removes baseline stopping only.",
    "stop_probability_growth": "No neutral value. Must be positive.",
    "learn_after_context_update": "False uses the preceding context.",
    "allow_repeated_recalls": "False excludes repeats. Set by the specification.",
    "emotion_scale": "0 removes source support with multiplicative learning. Check tied effects.",
    "emotion_encoding_drift_rate": "0 prevents source drift during study.",
    "emotion_recall_drift_rate": "0 prevents source drift during retrieval.",
    "temporal_emotion_scale": "0 removes extra temporal learning.",
    "modulate_emotion_by_primacy": "False uses additive learning.",
    "modulate_temporal_emotion_by_primacy": "False uses a constant increment.",
    "phi_emot_modulates_temporal": "False omits temporal enhancement. Set by the specification.",
    "arousal_scale": "0 removes enhancement by arousal.",
    "monitoring_threshold": "0 accepts every retrieved item.",
    "repetition_penalty": "0 permits repetition without a penalty.",
    "suppression_retention": "0 clears the penalty after another retrieval.",
}


@dataclass(frozen=True)
class Parameter:
    """A tuple gives search bounds, a name indicates a tie and None means inactive."""

    name: str
    symbol: str
    meaning: str
    default: Setting

    @property
    def neutral(self) -> str:
        """Explain what can be switched off independently of the default."""
        return _NEUTRAL[self.name]


BASE = (
    Parameter(
        "encoding_drift_rate",
        "β_enc",
        "How much a studied item changes temporal context.",
        UNIT,
    ),
    Parameter(
        "start_drift_rate",
        "β_start",
        "How much of the initial context is reinstated at the outset of recall.",
        UNIT,
    ),
    Parameter(
        "recall_drift_rate",
        "β_rec",
        "How much of the temporal context associated with a recalled item is reinstated.",
        UNIT,
    ),
    Parameter(
        "learning_rate",
        "γ_FC",
        "Strength of learning from items to context. Larger values reduce the initial association.",
        UNIT,
    ),
    Parameter(
        "shared_support",
        "α",
        "Initial support from another item's context unit.",
        POSITIVE,
    ),
    Parameter(
        "item_support",
        "δ",
        "Initial support from the item's own context unit.",
        POSITIVE,
    ),
    Parameter(
        "primacy_scale",
        "φ_s",
        "Increase in context-to-item learning for the first item on the list.",
        POSITIVE,
    ),
    Parameter(
        "primacy_decay", "φ_d", "How quickly the early study advantage fades.", POSITIVE
    ),
    Parameter(
        "choice_sensitivity",
        "τ",
        "How strongly differences in support affect which item is recalled next.",
        POSITIVE,
    ),
    Parameter(
        "semantic_scale",
        "s",
        "Contribution of similarity to the most recently retrieved item. Requires a similarity matrix.",
        SCALE,
    ),
    Parameter(
        "stop_probability_scale",
        "a",
        "Probability of stopping before the first retrieval. A withheld item can precede the first report.",
        0.001,
    ),
    Parameter(
        "stop_probability_growth",
        "g",
        "Higher values make recall more likely to continue at a given support ratio.",
        (0.002, 150.0),
    ),
    Parameter(
        "learn_after_context_update",
        "",
        "Learn with context after each study update.",
        False,
    ),
    Parameter("allow_repeated_recalls", "", "Keep recalled items available.", False),
)


def emotional_parameters(broad: bool) -> tuple[Parameter, ...]:
    return (
        Parameter(
            "emotion_scale",
            "E",
            "Strength of associations from source context to emotional items.",
            SCALE,
        ),
        Parameter(
            "emotion_encoding_drift_rate",
            "β_enc (source)",
            "How much a studied item changes source context.",
            1.0,
        ),
        Parameter(
            "emotion_recall_drift_rate",
            "β_rec (source)",
            "How much a recalled item changes source context.",
            "recall_drift_rate",
        ),
        Parameter(
            "temporal_emotion_scale",
            "T",
            "Increase in the strength of associations from temporal context to emotional items.",
            "emotion_scale" if broad else None,
        ),
        Parameter(
            "modulate_emotion_by_primacy",
            "",
            "Scale the association from source context to an emotional item by the primacy factor.",
            True,
        ),
        Parameter(
            "phi_emot_modulates_temporal",
            "",
            "Strengthen associations from temporal context to emotional items.",
            broad,
        ),
        Parameter(
            "modulate_temporal_emotion_by_primacy",
            "",
            "Multiply the temporal enhancement by primacy.",
            False if broad else None,
        ),
    )


@dataclass(frozen=True)
class ModelSpec:
    """Scientific defaults for a named model before a dataset is chosen."""

    name: str
    description: str
    page: str
    fields: tuple[str, ...]
    parameters: tuple[Parameter, ...]
    factory: str
    semantic_factory: str
    components: tuple[tuple[str, str], ...] = tuple(COMPONENTS.items())
    loss: str = "jaxcmr.loss.sequence_likelihood.MemorySearchLikelihoodLoss"
    simulator: str = "jaxcmr.simulation.simulate_study_and_free_recall"


def _spec(
    name: str,
    description: str,
    page: str,
    *,
    emotional: bool = False,
    broad: bool = False,
) -> ModelSpec:
    return ModelSpec(
        name,
        description,
        page,
        FIELDS + (("pres_itemids", "valence") if emotional else ()),
        BASE + (emotional_parameters(broad) if emotional else ()),
        "jaxcmr.models." + ("ecmr" if emotional else "cmr") + ".make_factory",
        "jaxcmr.models.additive_semantic_"
        + ("ecmr" if emotional else "matrix_cmr")
        + ".make_factory",
    )


def _cmr3_parameters() -> tuple[Parameter, ...]:
    return (
        Parameter(
            "emotion_scale",
            "γ_emot",
            "Strength of learning from valence context to items.",
            SCALE,
        ),
        Parameter(
            "emotion_encoding_drift_rate",
            "β_emot,enc",
            "Change in valence context during study.",
            UNIT,
        ),
        Parameter(
            "emotion_recall_drift_rate",
            "β_emot,rec",
            "Change in valence context during retrieval.",
            "emotion_encoding_drift_rate",
        ),
        Parameter(
            "arousal_scale",
            "Arousal gain",
            "Additional learning from both contexts for each unit of arousal.",
            SCALE,
        ),
    )


def _monitoring_parameters(maximum: float) -> tuple[Parameter, ...]:
    return (
        Parameter(
            "monitoring_threshold",
            "c_thresh",
            "Minimum contextual match required to report a retrieval.",
            (0.0, maximum),
        ),
        Parameter(
            "repetition_penalty",
            "ω",
            "Immediate penalty on choosing the same item again.",
            POSITIVE,
        ),
        Parameter(
            "suppression_retention",
            "α (retention)",
            "Fraction of the penalty remaining after another retrieval.",
            UNIT,
        ),
    )


def _retrieved_context_spec(name: str, *, valence: bool, monitored: bool) -> ModelSpec:
    """Keep the response rule, simulator and admissible objective together."""
    fields = FIELDS
    parameters = BASE
    components = COMPONENTS.copy()
    if valence:
        fields += ("pres_itemids", "valence")
        parameters += _cmr3_parameters()
    if monitored:
        parameters = tuple(
            replace(p, default=True) if p.name == "allow_repeated_recalls" else p
            for p in parameters
        ) + _monitoring_parameters(2.0 if valence else 1.0)
        components["response_policy_create_fn"] = (
            "jaxcmr.components.support_ratio.RetrievedSupportRatioRelativeChoice"
        )
        module = "monitored_cmr3" if valence else "monitored_cmr2"
        description = (
            "A retrieved item is reported if its temporal and valence contexts match sufficiently."
            if valence
            else "Reporting depends on the match between retrieved and current temporal context."
        )
    else:
        module = "additive_semantic_cmr3"
        description = "Positive and negative contexts guide retrieval. Every retrieval is reported once."
    factory = f"jaxcmr.models.{module}.make_factory"
    return ModelSpec(
        name,
        description,
        name.lower().replace("_", "-"),
        fields,
        parameters,
        factory,
        factory,
        tuple(components.items()),
        loss=(
            "jaxcmr.specifications.objectives.DefaultBehaviouralMseLoss"
            if monitored
            else "jaxcmr.loss.sequence_likelihood.MemorySearchLikelihoodLoss"
        ),
    )


_MODELS = {
    m.name: m
    for m in (
        _spec(
            "CMR",
            "Recalling an item reinstates its temporal context, favouring items studied nearby.",
            "cmr",
        ),
        _spec(
            "eCMR_source_only",
            "Emotion strengthens associations from source context to items.",
            "source-only",
            emotional=True,
        ),
        _spec(
            "eCMR_broad",
            "Emotion strengthens associations from both source and temporal context to items.",
            "broad",
            emotional=True,
            broad=True,
        ),
        _retrieved_context_spec("CMR3_simplified", valence=True, monitored=False),
        _retrieved_context_spec("CMR3_monitored", valence=True, monitored=True),
        _retrieved_context_spec("CMR2_monitored", valence=False, monitored=True),
    )
}


def list_models() -> pd.DataFrame:
    """Return one row per supported specification, including input requirements."""
    return pd.DataFrame(
        [
            {
                "model": m.name,
                "description": m.description,
                "required": ", ".join(m.fields),
                "optional": "Similarity matrix with pres_itemids"
                + (", arousal" if m.name.startswith("CMR3") else ""),
            }
            for m in _MODELS.values()
        ]
    )


def get_model_spec(name: str) -> ModelSpec:
    """Look up immutable defaults, parameter meanings and implementation paths."""
    if name not in _MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(_MODELS)}.")
    return _MODELS[name]


def _number(key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected a finite numeric value for {key}, got {value!r}.")
    number = float(value)
    if number < 0:
        raise ValueError(f"{key} must be finite and nonnegative.")
    if (key.endswith("_rate") or key == "suppression_retention") and number > 1:
        raise ValueError(f"{key} must be between zero and one.")
    if key == "stop_probability_scale" and number >= 1:
        raise ValueError("stop_probability_scale must be below one.")
    if key in {"choice_sensitivity", "stop_probability_growth"} and number == 0:
        raise ValueError(f"{key} must be positive.")
    return number


def _bounds(key: str, bounds: list[float] | Bounds) -> Bounds:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"Provide [lower, upper] bounds for {key}.")
    lower, upper = (_number(key, x) for x in bounds)
    if lower >= upper:
        raise ValueError(f"Lower bound must be less than upper bound for {key}.")
    return lower, upper


def _validate_overrides(spec: ModelSpec, fixed: Fixed, free: Free) -> None:
    if conflicts := fixed.keys() & free.keys():
        raise ValueError(f"Both fixed and free: {sorted(conflicts)}")
    keys = fixed.keys() | free.keys()
    if unknown := keys.difference(p.name for p in spec.parameters):
        raise ValueError(f"Unknown parameters for {spec.name}: {sorted(unknown)}")
    for parameter in spec.parameters:
        if parameter.default is None and parameter.name in keys:
            raise ValueError(f"{parameter.name} is inactive for {spec.name}.")


def _resolve_setting(
    parameter: Parameter, fixed: Fixed, free: Free, *, has_similarity: bool
) -> Setting:
    """Use an explicit override or keep the default, including ties."""
    key, default = parameter.name, parameter.default
    if isinstance(default, bool):
        flag = fixed.get(key, default)
        if key in free or not isinstance(flag, bool):
            raise ValueError(f"{key} must be fixed at True or False.")
        if (
            key in {"phi_emot_modulates_temporal", "allow_repeated_recalls"}
            and flag != default
        ):
            raise ValueError(
                f"{key} defines the model. Select another specification or use a custom model."
            )
        return flag
    if key in fixed:
        return _number(key, fixed[key])
    if key in free:
        return _bounds(key, free[key])
    return None if key == "semantic_scale" and not has_similarity else default


def _parameter_row(
    parameter: Parameter, setting: Setting
) -> dict[str, str | float | bool | None]:
    """Describe a resolved setting without changing which parameters are estimated."""
    row: dict[str, str | float | bool | None] = {
        "parameter": parameter.name,
        "symbol": parameter.symbol,
        "meaning": parameter.meaning,
        "neutral": parameter.neutral,
        "value": None,
        "lower": None,
        "upper": None,
        "tied_to": None,
        "reason": None,
    }
    if setting is None:
        reason = (
            "No similarity matrix"
            if parameter.name == "semantic_scale"
            else "No temporal enhancement"
        )
        row.update(status="inactive", reason=reason)
    elif isinstance(setting, tuple):
        row.update(status="free", lower=setting[0], upper=setting[1])
    elif isinstance(setting, str):
        row.update(status="tied", tied_to=setting)
    else:
        row.update(status="fixed", value=setting)
    return row


def configure_model(
    name: str,
    *,
    data=None,
    similarity=None,
    fixed: Fixed | None = None,
    free: Free | None = None,
    seed: int = 1,
):
    """Resolve a named model into the fitting template's low-level configuration.

    Supply the actual similarity matrix when available. It is validated but
    kept separate from the returned JSON-compatible configuration. Pass the
    same matrix to estimation. Omitting data is useful for previewing settings.
    """
    spec = get_model_spec(name)
    fixed, free = dict(fixed or {}), dict(free or {})
    _validate_overrides(spec, fixed, free)
    if data is not None:
        validate_trials(data, spec.fields)
        if name.startswith("CMR3"):
            from jaxcmr.components.factory import source_categories_by_item
            from jaxcmr.models.additive_semantic_cmr3 import _arousal_by_item

            valence = source_categories_by_item(data, signed=True)
            _arousal_by_item(data, valence.shape[1])
    if similarity is not None:
        validate_similarity(similarity, data)
    elif "semantic_scale" in free or fixed.get("semantic_scale", 0) != 0:
        raise ValueError(
            "Supply a similarity matrix to estimate semantic_scale or fix it above zero."
        )

    constants: dict[str, float | bool] = {}
    bounds: dict[str, list[float]] = {}
    rows = []
    for parameter in spec.parameters:
        setting = _resolve_setting(
            parameter, fixed, free, has_similarity=similarity is not None
        )
        if parameter.name == "monitoring_threshold":
            maximum = 2 if name.startswith("CMR3") else 1
            upper = setting[1] if isinstance(setting, tuple) else setting
            if not isinstance(upper, (int, float)) or upper > maximum:
                raise ValueError(f"monitoring_threshold must be at most {maximum}.")
        rows.append(_parameter_row(parameter, setting))
        # Omit tied keys so eCMR follows the parent's current value during fitting.
        if isinstance(setting, tuple):
            bounds[parameter.name] = list(setting)
        elif setting is not None and not isinstance(setting, str):
            constants[parameter.name] = setting

    enabled = similarity is not None and constants.get("semantic_scale") != 0
    return {
        "label": name,
        "model_factory": spec.semantic_factory if enabled else spec.factory,
        "components": dict(spec.components),
        "parameters": {"fixed": constants, "free": bounds},
        "parameter_rows": rows,
        "semantic_enabled": enabled,
        "seed": seed,
        "loss_function": spec.loss,
        "simulation_function": spec.simulator,
        "documentation": f"models/{spec.page}.html",
    }


def parameter_table(config) -> pd.DataFrame:
    """Show effective values, ties and search bounds before or after fitting."""
    columns = [
        "parameter",
        "symbol",
        "status",
        "value",
        "lower",
        "upper",
        "tied_to",
        "reason",
        "meaning",
        "neutral",
    ]
    table = pd.DataFrame(config["parameter_rows"], columns=pd.Index(columns))
    # Early named fits predate the neutral column. Leave their settings intact.
    spec = _MODELS.get(config.get("model"))
    if spec and config.get("model_factory") in (spec.factory, spec.semantic_factory):
        neutral = {p.name: p.neutral for p in spec.parameters}
        table["neutral"] = table["neutral"].fillna(table["parameter"].map(neutral))
    return table
