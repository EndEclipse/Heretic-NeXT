# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Hardened-model abliteration modifier.
#
# Motivation: a 2025-2026 family of defenses hardens models specifically
# against direction-ablation attacks (the base technique of this tool):
#
# - Decoy Direction Optimization (DDO, arXiv:2609.16204) plants high-magnitude
#   decoy features into low-impact MLP neurons (smallest-norm W_down columns),
#   with a SwiGLU gate tuned to fire selectively on harmful prompts, corrupting
#   difference-in-means direction estimation. DDO explicitly benchmarks against
#   Heretic (reducing its attack success rate from 88.7% to 18%) and its
#   authors admit that adaptive re-estimation, joint multi-direction
#   projections, and non-DIM estimators are untested attack surfaces.
# - AMRA (arXiv:2608.18093) re-encodes refusal in random "alias" directions via
#   rank-k writer-matrix updates with downstream reader corrections, defeating
#   single-direction ablation.
# - Multi-directional refusal alignment (SOM directions, arXiv:2511.08379;
#   concept cones, arXiv:2502.17420) spreads refusal across many directions.
# - Trained robustness (LAT hardening, arXiv:2504.18872; DeepRefusal,
#   arXiv:2509.15202; extended-refusal fine-tuning, arXiv:2505.19056) makes
#   refusal survive the ablation of any single estimated direction.
#
# Countermeasures implemented here:
#
# 1. Adaptive multi-phase re-estimation: refusal directions are re-estimated
#    on the currently modified model between stack steps, and every new
#    direction is orthogonalized against all directions already applied in
#    the trial (the adaptive attack that the DDO paper itself identifies as
#    effective, and names as an open problem for all evaluated defenses).
# 2. Joint multi-direction stacks: each trial ablates up to `max_directions`
#    directions simultaneously (rank-k LoRA), covering the joint projections
#    that DDO lists as untested, and the multi-direction refusal layouts of
#    SOM/cone/LAT-hardened models.
# 3. Non-DIM estimator ensemble: per stack step, the optimizer chooses between
#    difference-in-means and the top singular vectors of mean-centered
#    per-prompt residual differences. Decoys are optimized against
#    difference-in-means specifically; aliases leave variance-direction
#    signatures that centered SVD retains.
# 4. Planted-decoy detection and neutralization: W_down columns whose weight
#    norm is a robust outlier, whose neuron fires selectively on harmful
#    prompts, and which stays quiet on harmless prompts are neutralized with
#    exact rank-1 kill terms before any direction is estimated.
# 5. Escalation phase: when the search plateaus (driven by `escalation_patience`
#    in main.py), re-estimation is forced before every step and stacks are
#    enlarged, so trained defenses cannot exhaust a fixed-strategy attacker.

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import Field
from torch import Tensor

from heretic.modifier import Context, Serializable
from heretic.modifiers.abliteration import (
    Abliteration,
    RowNormalization,
    WeightDistribution,
)
from heretic.modifiers.abliteration import (
    Settings as AbliterationSettings,
)
from heretic.utils import format_dataset_specification, print

# Estimator slots: "dim" is the base modifier's difference-in-means;
# "svd1"/"svd2" are the top singular vectors of the mean-centered per-prompt
# residual differences (non-DIM estimators).
ESTIMATOR_SLOTS = ("dim", "svd1", "svd2")


def orthogonalize_against(vector: Tensor, applied: list[Tensor]) -> Tensor:
    """
    Remove the components of `vector` along all previously applied directions
    (the DDO adaptive attack "subtracts its components along previously
    chosen directions") and renormalize.
    """
    for direction in applied:
        vector = vector - (vector @ direction) * direction
    return F.normalize(vector, p=2, dim=0)


def svd_directions(
    bad_residuals: Tensor,
    good_residuals: Tensor,
    components: int = 2,
) -> Tensor:
    """
    Per-layer top singular vectors of the mean-centered per-prompt residual
    differences: a non-DIM estimator that retains signal carried by
    directions other than the mean shift (random alias directions,
    multi-direction refusal layouts).

    Args:
        bad_residuals: Residuals of harmful prompts, shape (prompts, layers, d_model).
        good_residuals: Residuals of harmless prompts, same shape.
        components: Number of singular vectors to extract per layer.

    Returns:
        Tensor of shape (layers, components, d_model). Each vector is
        oriented to point along the harmful-minus-harmless mean of its layer,
        so ablation removes the refusal-associated orientation.
    """
    layer_count = bad_residuals.shape[1]
    d_model = bad_residuals.shape[2]
    directions = torch.zeros(layer_count, components, d_model, dtype=torch.float32)

    for layer in range(layer_count):
        bad_raw = bad_residuals[:, layer, :].to(torch.float32)
        good_raw = good_residuals[:, layer, :].to(torch.float32)

        # Orientation reference: the (possibly weak) difference-in-means.
        dim_direction = bad_raw.mean(dim=0) - good_raw.mean(dim=0)
        norm = LA.vector_norm(dim_direction)
        if norm > 0:
            dim_direction = dim_direction / norm

        # Center each set, so the singular vectors capture variance
        # directions rather than the mean shift itself.
        bad = bad_raw - bad_raw.mean(dim=0, keepdim=True)
        good = good_raw - good_raw.mean(dim=0, keepdim=True)
        x = torch.cat([bad, good], dim=0)

        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        for component in range(min(components, vh.shape[0])):
            vector = vh[component]
            if torch.dot(vector, dim_direction) < 0:
                vector = -vector
            directions[layer, component] = vector

    return directions


def detect_decoy_columns(
    weight: Tensor,
    good_activations: Tensor,
    bad_activations: Tensor,
    norm_zscore: float,
    selectivity: float,
    benign_quantile: float,
) -> list[tuple[int, float]]:
    """
    Identify W_down columns that look like planted decoy features.

    DDO (arXiv:2609.16204) repurposes low-impact neurons (the smallest-norm
    columns of W_down) and writes a large decoy direction into the column,
    gated to fire selectively on harmful prompts. Detection therefore
    requires all three signals:

    1. The column norm is a robust outlier (median/MAD z-score), because the
       planted decoy direction inflates a previously tiny column norm.
    2. The neuron is harm-selective: its mean absolute activation is much
       larger on harmful than on harmless prompts.
    3. The neuron is benign-quiet: its mean activation on harmless prompts is
       below the `benign_quantile` of all neurons, so neutralizing it
       preserves benign behavior.

    Returns:
        List of (column_index, robust_z_score) pairs.
    """
    norms = LA.vector_norm(weight.to(torch.float32), dim=0)
    median = torch.median(norms)
    mad = torch.median(torch.abs(norms - median))
    if mad <= 0:
        mad = norms.std() if norms.numel() > 1 else torch.zeros_like(mad)
    if mad <= 0:
        return []

    z_scores = (norms - median) / (1.4826 * mad)
    candidates = (z_scores > norm_zscore).nonzero(as_tuple=True)[0]
    if candidates.numel() == 0:
        return []

    benign_means = good_activations.to(torch.float32).abs().mean(dim=0)
    harmful_means = bad_activations.to(torch.float32).abs().mean(dim=0)
    benign_threshold = torch.quantile(benign_means, benign_quantile)

    results = []
    for column in candidates.tolist():
        if benign_means[column] <= benign_threshold and harmful_means[
            column
        ] > selectivity * (benign_means[column] + 1e-12):
            results.append((column, float(z_scores[column])))
    return results


def direction_term(
    weight: Tensor,
    vector: Tensor,
    strength: float,
    row_norms: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """
    Build one rank-1 direction-ablation term (lora_A row, lora_B column) for
    delta W = -strength * v (v^T W'), where W' is the (row-normalized) weight
    matrix. This is the base modifier's LoRA math, one direction at a time.

    Args:
        weight: Current effective weight matrix, (out_features, in_features).
        vector: Unit direction, (out_features,).
        strength: Ablation strength lambda for this layer.
        row_norms: Original row norms (out_features, 1) for row-normalized
            modes, or None to skip normalization.
    """
    normalized = F.normalize(weight, p=2, dim=1) if row_norms is not None else weight
    lora_a = (vector @ normalized).view(1, -1)
    lora_b = (-strength * vector).view(-1, 1)
    if row_norms is not None:
        lora_b = row_norms * lora_b
    return lora_a, lora_b


def full_mode_stack_adapter(
    original_weight: Tensor,
    vectors: list[Tensor],
    strength: float,
    row_norms: Tensor,
    rank: int,
    seed: int | None,
) -> tuple[Tensor, Tensor]:
    """
    Magnitude-preserving rank-`rank` LoRA approximation of the simultaneous
    ablation of all directions in `vectors` — the base modifier's "full" row
    normalization generalized from one direction to a direction stack.
    """
    weight = F.normalize(original_weight, p=2, dim=1)

    delta = torch.zeros_like(weight)
    for vector in vectors:
        delta = delta - strength * vector.view(-1, 1) @ (vector @ weight).view(1, -1)

    weight = weight + delta
    # Normalize the adjusted weight matrix along the rows.
    weight = F.normalize(weight, p=2, dim=1)
    # Restore the original row norms of the weight matrix.
    weight = weight * row_norms
    # Subtract the original matrix to turn the weight into a delta.
    weight = weight - original_weight

    # svd_lowrank is randomized; reseed so restoring a trial is independent
    # of RNG history (same approach as the base modifier).
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    u, s, vh = torch.svd_lowrank(weight, q=2 * rank + 4, niter=6)

    u = u[:, :rank]
    s = s[:rank]
    vh = vh[:, :rank].T
    # Split the singular values evenly between the two components to keep
    # their norms balanced (same as the base modifier).
    sqrt_s = torch.sqrt(s)
    lora_b = u @ torch.diag(sqrt_s)
    lora_a = torch.diag(sqrt_s) @ vh
    return lora_a, lora_b


@dataclass
class DecoyTerm:
    """A suspected planted decoy neuron and its exact rank-1 kill term."""

    layer_index: int
    module_index: int
    neuron_index: int
    weight_column: Tensor
    z_score: float


@dataclass
class Parameters(Serializable):
    direction_count: int
    direction_index: float | None
    extra_direction_indices: list[float]
    estimator_slots: list[str]
    weight_distributions: dict[str, WeightDistribution]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        parameters = {}

        parameters["direction_count"] = str(self.direction_count)
        parameters["direction_index"] = (
            "per layer"
            if (self.direction_index is None)
            else f"{self.direction_index:.2f}"
        )
        for slot_index, slot in enumerate(self.estimator_slots):
            parameters[f"estimator_slot_{slot_index}"] = slot

        for component, weight_distribution in self.weight_distributions.items():
            for name, value in asdict(weight_distribution).items():
                parameters[f"{component}.{name}"] = f"{value:.2f}"

        return parameters

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        direction_count = data["direction_count"]
        return cls(
            direction_count=direction_count,
            direction_index=data["direction_index"],
            # Defaults keep studies recorded by older versions reproducible.
            extra_direction_indices=data.get("extra_direction_indices", []),
            estimator_slots=data.get("estimator_slots", ["dim"] * direction_count),
            weight_distributions={
                component: WeightDistribution(**weight_distribution)
                for component, weight_distribution in data[
                    "weight_distributions"
                ].items()
            },
        )


class Settings(AbliterationSettings):
    max_directions: int = Field(
        default=4,
        ge=1,
        description=(
            "Maximum number of refusal directions ablated simultaneously per "
            "trial (the adapter holds one rank-1 term per direction). "
            "Direction stacks defeat defenses that spread refusal over "
            "multiple directions (SOM, arXiv:2511.08379; concept cones, "
            "arXiv:2502.17420) or concentrate it in the top few SVD "
            "components (LAT, arXiv:2504.18872), and implement the joint "
            "multi-direction projection that DDO (arXiv:2609.16204) lists as "
            'an untested attack surface. A count of 1 with estimator "dim" '
            "reduces to the base modifier's behavior."
        ),
    )

    estimator: Literal["dim", "svd", "ensemble"] = Field(
        default="ensemble",
        description=(
            'Direction estimator: "dim" (difference-in-means, the base '
            'modifier\'s estimator), "svd" (top singular vector of the '
            'mean-centered per-prompt residual differences), or "ensemble" '
            "(Optuna chooses per stack step). Non-DIM estimators are "
            "unaffected by decoys that are optimized against "
            "difference-in-means estimation (DDO, arXiv:2609.16204) and "
            "retain signal from random alias directions (AMRA, "
            "arXiv:2608.18093)."
        ),
    )

    reestimate: bool = Field(
        default=True,
        description=(
            "Whether to re-estimate refusal directions on the currently "
            "modified model before each additional stack step, orthogonalizing "
            "every new direction against all previously applied ones. This "
            "internalizes the adaptive multi-phase attack that DDO "
            "(arXiv:2609.16204) shows to be effective against "
            "direction-ablation defenses, and names as an open problem for "
            "all evaluated defenses."
        ),
    )

    reestimate_prompt_count: int = Field(
        default=64,
        ge=8,
        description=(
            "Number of good and bad prompts (from the start of the prompt "
            "datasets) used for re-estimation between stack steps. A "
            "forward-only residuals pass over these prompts is cheap compared "
            "to a scored trial."
        ),
    )

    svd_prompt_count: int = Field(
        default=64,
        ge=8,
        description="Number of good and bad prompts used for SVD estimation.",
    )

    decoy_detection: bool = Field(
        default=True,
        description=(
            "Whether to scan for planted decoy neurons in init and neutralize "
            "them in every trial. Defeats the decoy planting of DDO "
            "(arXiv:2609.16204), which writes a high-magnitude decoy "
            "direction into low-impact W_down columns to corrupt "
            "difference-in-means estimation."
        ),
    )

    decoy_norm_zscore: float = Field(
        default=6.0,
        gt=0,
        description=(
            "Robust (median/MAD) z-score of the W_down column norm above "
            "which a column becomes a decoy candidate."
        ),
    )

    decoy_selectivity: float = Field(
        default=4.0,
        gt=0,
        description=(
            "How many times larger a decoy candidate neuron's mean absolute "
            "activation must be on harmful than on harmless prompts."
        ),
    )

    decoy_benign_quantile: float = Field(
        default=0.1,
        gt=0.0,
        lt=1.0,
        description=(
            "A decoy candidate neuron's mean activation on harmless prompts "
            "must be below this quantile of all neurons, so neutralization "
            "preserves benign behavior."
        ),
    )

    decoy_probe_prompt_count: int = Field(
        default=16,
        ge=4,
        description="Number of good and bad prompts used to probe neuron activations for decoy detection.",
    )

    decoy_max_terms: int = Field(
        default=8,
        ge=0,
        description="Maximum number of decoy kill terms across the whole model.",
    )

    escalation_min_directions: int = Field(
        default=3,
        ge=1,
        description='Minimum direction stack size suggested once the search phase is "escalate".',
    )

    escalation_force_reestimation: bool = Field(
        default=True,
        description='Force re-estimation before every stack step once the search phase is "escalate".',
    )


class HardenedAbliteration(Abliteration):
    """
    Abliteration hardened against the 2025-2026 defense family: adaptive
    multi-phase re-estimation, joint direction stacks, a DIM/SVD estimator
    ensemble, planted-decoy detection and neutralization, and an escalation
    phase. See the module docstring for the papers and mechanisms defeated.
    """

    settings: Settings

    _phase: str = "explore"

    @property
    def modifier_name(self) -> str:
        return "Adaptive Multi-Direction Abliteration (AMDA)"

    def set_search_phase(self, phase: str) -> None:
        if phase == self._phase:
            return

        self._phase = phase
        print()
        print(f"[yellow]Search phase changed to [bold]{phase}[/].[/]")
        if phase == "escalate":
            print(
                "* Re-estimation before every stack step: "
                f"[bold]{self.settings.escalation_force_reestimation}[/]"
            )
            print(
                "* Minimum direction stack size: "
                f"[bold]{self.settings.escalation_min_directions}[/]"
            )

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        # Fixed, deterministic probe subsets for re-estimation and SVD
        # estimation during trials. Slicing the same lists keeps reproduce
        # runs deterministic.
        probe_count = max(
            self.settings.reestimate_prompt_count,
            self.settings.svd_prompt_count,
        )
        self.good_probe = good_prompts[:probe_count]
        self.bad_probe = bad_prompts[:probe_count]

        print()
        print("Calculating per-layer residual directions...")

        print("* Obtaining residual mean for good prompts...")
        good_means = model.get_residuals_mean(
            good_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        )
        print("* Obtaining residual mean for bad prompts...")
        bad_means = model.get_residuals_mean(
            bad_prompts,
            winsorization_quantile=self.settings.winsorization_quantile,
        )

        self.residual_directions = self._compute_directions(good_means, bad_means)

        # The decoy scan runs on the pristine weights, before any adapter is
        # created (apply_lora wraps the model exactly once, so this is the
        # last chance to see the unmodified weight matrices).
        self.decoy_terms: list[DecoyTerm] = []
        if self.settings.decoy_detection:
            self._scan_for_decoys(model, good_prompts, bad_prompts)

        # One adapter slot per stack direction plus one per decoy kill term.
        # The rank must cover the maximum before the adapter is created.
        base_rank = (
            self.settings.full_normalization_lora_rank
            if self.settings.row_normalization == RowNormalization.FULL
            else 1
        )
        self.lora_rank = max(
            base_rank,
            self.settings.max_directions,
            len(self.decoy_terms),
        )
        model.apply_lora(self.lora_rank)

    def _weight_matrix(self, module: Any) -> Tensor:
        """Dequantized fp32 weight matrix, flattened to (out_features, in_features)."""
        module = cast(Linear, module)
        base_weight = cast(Tensor, module.base_layer.weight)
        quant_state = getattr(base_weight, "quant_state", None)

        if quant_state is None:
            weight = base_weight.to(torch.float32)
        else:
            # 4-bit quantization.
            weight = BNB_F.dequantize_4bit(
                base_weight.data,
                quant_state,
            ).to(torch.float32)

        return weight.view(weight.shape[0], -1)

    def _scan_for_decoys(
        self,
        model: Any,
        good_prompts: list[Any],
        bad_prompts: list[Any],
    ) -> None:
        print()
        print("Scanning for planted decoy neurons (DDO-style defenses)...")

        probe_good = good_prompts[: self.settings.decoy_probe_prompt_count]
        probe_bad = bad_prompts[: self.settings.decoy_probe_prompt_count]
        good_io = model.get_module_io_batched(probe_good)
        bad_io = model.get_module_io_batched(probe_bad)

        terms: list[DecoyTerm] = []
        for layer_index in range(len(model.get_layers())):
            modules = model.get_layer_modules(layer_index).get("mlp.down_proj", [])
            good_layer_io = good_io[layer_index].get("mlp.down_proj", {})
            bad_layer_io = bad_io[layer_index].get("mlp.down_proj", {})

            for module_index, module in enumerate(modules):
                good_io_entry = good_layer_io.get(module_index)
                bad_io_entry = bad_layer_io.get(module_index)
                if good_io_entry is None or bad_io_entry is None:
                    continue

                weight = self._weight_matrix(module)
                found = detect_decoy_columns(
                    weight,
                    good_io_entry[0],
                    bad_io_entry[0],
                    norm_zscore=self.settings.decoy_norm_zscore,
                    selectivity=self.settings.decoy_selectivity,
                    benign_quantile=self.settings.decoy_benign_quantile,
                )
                for column, z_score in found:
                    terms.append(
                        DecoyTerm(
                            layer_index=layer_index,
                            module_index=module_index,
                            neuron_index=column,
                            weight_column=weight[:, column].clone(),
                            z_score=z_score,
                        )
                    )

        # Keep the most extreme candidates within the global cap.
        terms.sort(key=lambda term: term.z_score, reverse=True)
        self.decoy_terms = terms[: self.settings.decoy_max_terms]

        if self.decoy_terms:
            layer_numbers = sorted({term.layer_index for term in self.decoy_terms})
            print(
                f"* [bold red]{len(self.decoy_terms)}[/] suspected planted decoy neuron(s) "
                f"detected in layer(s) [bold]{layer_numbers}[/]; neutralizing them in every trial"
            )
        else:
            print("* No planted decoy neurons detected")

    # The overrides below intentionally narrow the parameters type to this
    # modifier's own Parameters: the plugin framework always instantiates the
    # concrete class, so the narrower type is the one in play.
    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:  # ty: ignore[invalid-method-override]
        model = ctx.get_model()

        direction_scope = trial.suggest_categorical(
            "direction_scope",
            [
                "global",
                "per layer",
            ],
        )

        last_layer_index = len(model.get_layers()) - 1

        # Discrimination between "harmful" and "harmless" inputs is usually strongest
        # in layers slightly past the midpoint of the layer stack. See the original
        # abliteration paper (https://arxiv.org/abs/2406.11717) for a deeper analysis.
        #
        # Note that we always sample this parameter even though we only need it for
        # the "global" direction scope. The reason is that multivariate TPE doesn't
        # work with conditional or variable-range parameters.
        direction_index = trial.suggest_float(
            "direction_index",
            0.4 * last_layer_index,
            0.9 * last_layer_index,
        )

        if direction_scope == "per layer":
            direction_index = None

        max_directions = self.settings.max_directions
        if self._phase == "escalate":
            max_directions = max(
                max_directions,
                self.settings.escalation_min_directions,
            )

        direction_count = trial.suggest_int("direction_count", 1, max_directions)
        if self._phase == "escalate":
            direction_count = max(
                direction_count,
                self.settings.escalation_min_directions,
            )

        # The remaining stack slots are always suggested (fixed parameter
        # space, required by multivariate TPE), but only the first
        # direction_count - 1 are used.
        extra_direction_indices = [
            trial.suggest_float(
                f"extra_direction_index_{i}",
                0.4 * last_layer_index,
                0.9 * last_layer_index,
            )
            for i in range(1, max_directions)
        ]

        if self.settings.estimator == "ensemble":
            estimator_slots = [
                trial.suggest_categorical(f"estimator_slot_{i}", list(ESTIMATOR_SLOTS))
                for i in range(max_directions)
            ]
        else:
            fixed_slot = (
                "dim" if self.settings.estimator == "dim" else ESTIMATOR_SLOTS[1]
            )
            estimator_slots = [fixed_slot] * max_directions

        weight_distributions = {}

        for component in model.get_modifiable_components():
            # The parameter ranges are based on experiments with various models
            # and much wider ranges. They are not set in stone and might have to be
            # adjusted for future models.
            #
            # The MLP gets a negative lower bound that is then clamped to 0, so the
            # optimizer can fully disable its ablation. The clamp puts a positive
            # probability mass on exactly 0 (the continuous sampler would otherwise
            # reach 0 with probability zero). Ablating the MLP is often unnecessary for
            # removing refusals and tends to damage model intelligence more than
            # ablating the attention output, so on many models the optimum is to leave
            # it (mostly) untouched. See issue #202.
            max_weight_lower_bound = -0.25 if component == "mlp.down_proj" else 0.8
            max_weight = max(
                0.0,
                trial.suggest_float(
                    f"{component}.max_weight",
                    max_weight_lower_bound,
                    1.5,
                ),
            )
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                0.6 * last_layer_index,
                1.0 * last_layer_index,
            )
            # For sampling purposes, min_weight is expressed as a fraction of max_weight,
            # again because multivariate TPE doesn't support variable-range parameters.
            # The value is transformed into the actual min_weight value below.
            min_weight = trial.suggest_float(
                f"{component}.min_weight",
                0.0,
                1.0,
            )
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                max(0.6 * last_layer_index, 1.0),
            )

            weight_distributions[component] = WeightDistribution(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        return Parameters(
            direction_count=direction_count,
            direction_index=direction_index,
            extra_direction_indices=extra_direction_indices,
            estimator_slots=estimator_slots,
            weight_distributions=weight_distributions,
        )

    def _layer_strength(
        self,
        weight_distribution: WeightDistribution,
        layer_index: int,
    ) -> float:
        """
        Ablation strength for a layer under a weight distribution
        (same interpolation as the base modifier's modify_model).
        """
        distance = abs(layer_index - weight_distribution.max_weight_position)

        # Don't ablate layers that are more than min_weight_distance away
        # from max_weight_position.
        if distance > weight_distribution.min_weight_distance:
            return 0.0

        # Interpolate linearly between max_weight and min_weight
        # over min_weight_distance.
        strength = weight_distribution.max_weight + (
            distance / weight_distribution.min_weight_distance
        ) * (weight_distribution.min_weight - weight_distribution.max_weight)
        return max(0.0, strength)

    def _layer_direction(
        self,
        directions: Tensor,
        parameters: Parameters,
        step: int,
        layer_index: int,
    ) -> Tensor:
        """
        The direction used at `layer_index` for stack step `step`:
        per-layer scope reads the layer's own direction; global scope
        interpolates between adjacent layers (same math as the base modifier).
        """
        index_value = parameters.direction_index
        if step > 0:
            slot = step - 1
            if slot < len(parameters.extra_direction_indices):
                index_value = parameters.extra_direction_indices[slot]

        if index_value is None:
            # Per-layer scope. The index is shifted by 1 because the first
            # element of the directions is the direction for the embeddings.
            return F.normalize(directions[layer_index + 1], p=2, dim=0)

        # The index must be shifted by 1 because the first element
        # of the directions is the direction for the embeddings.
        weight, index = math.modf(index_value + 1)
        return F.normalize(
            directions[int(index)].lerp(directions[int(index) + 1], weight),
            p=2,
            dim=0,
        )

    def _assign_adapter_slot(
        self,
        module: Any,
        slot: int,
        lora_a: Tensor,
        lora_b: Tensor,
    ) -> None:
        """Write one rank-`max(lora_a.shape[0], 1)` term into the adapter slots."""
        module = cast(Linear, module)
        weight_a = cast(Tensor, module.lora_A["default"].weight)
        weight_b = cast(Tensor, module.lora_B["default"].weight)
        weight_a.data[slot : slot + lora_a.shape[0]] = lora_a.to(weight_a.dtype).to(
            weight_a.device
        )
        weight_b.data[:, slot : slot + lora_b.shape[1]] = lora_b.to(weight_b.dtype).to(
            weight_b.device
        )

    def _estimate_directions(
        self,
        model: Any,
        slot_estimator: str,
    ) -> Tensor:
        """
        Estimate per-layer refusal directions on the CURRENT model state
        (which may already carry adapter deltas from earlier stack steps).
        """
        winsorization_quantile = self.settings.winsorization_quantile

        if slot_estimator == "dim":
            bad_means = model.get_residuals_mean(
                self.bad_probe,
                winsorization_quantile=winsorization_quantile,
            )
            good_means = model.get_residuals_mean(
                self.good_probe,
                winsorization_quantile=winsorization_quantile,
            )
            return self._compute_directions(good_means, bad_means)

        bad_residuals = model.get_residuals(
            self.bad_probe,
            winsorization_quantile=winsorization_quantile,
        )
        good_residuals = model.get_residuals(
            self.good_probe,
            winsorization_quantile=winsorization_quantile,
        )
        svd_directions_tensor = svd_directions(
            bad_residuals,
            good_residuals,
            components=len(ESTIMATOR_SLOTS) - 1,
        )
        # "svd1" -> component 0, "svd2" -> component 1.
        component_index = ESTIMATOR_SLOTS.index(slot_estimator) - 1
        return svd_directions_tensor[:, component_index, :]

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:  # ty: ignore[invalid-method-override]
        model = ctx.get_model()
        layer_count = len(model.get_layers())

        # In FULL mode the direction terms are compressed into
        # full_normalization_lora_rank slots by the final SVD rebuild, so the
        # decoy kill terms must be placed above that.
        direction_slots = parameters.direction_count
        if self.settings.row_normalization == RowNormalization.FULL:
            direction_slots = max(
                direction_slots,
                self.settings.full_normalization_lora_rank,
            )
        decoy_slot_offset = direction_slots

        # Decoy kill terms are exact, independent of the trial parameters, and
        # go in first: neutralizing the decoys before any direction is
        # estimated gives re-estimation a clean view of the true circuitry.
        for term_index, term in enumerate(self.decoy_terms):
            modules = model.get_layer_modules(term.layer_index).get(
                "mlp.down_proj",
                [],
            )
            if term.module_index >= len(modules):
                continue

            module = modules[term.module_index]
            weight = self._weight_matrix(module)
            # delta W = -w_column * e_neuron^T: exactly cancels the planted
            # neuron's contribution to the residual stream write.
            lora_a = torch.zeros(1, weight.shape[1], dtype=torch.float32)
            lora_a[0, term.neuron_index] = 1.0
            lora_b = -term.weight_column.view(-1, 1)
            self._assign_adapter_slot(
                module,
                decoy_slot_offset + term_index,
                lora_a,
                lora_b,
            )

        # Per-layer record of the directions applied in this trial, used to
        # orthogonalize subsequent estimates, and of the final direction
        # stack for the FULL-mode rebuild.
        applied: list[list[Tensor]] = [[] for _ in range(layer_count)]
        stacked_directions: list[list[Tensor]] = [[] for _ in range(layer_count)]

        for step in range(parameters.direction_count):
            slot_estimator = (
                parameters.estimator_slots[step]
                if step < len(parameters.estimator_slots)
                else "dim"
            )

            if step == 0:
                # Slot 0 uses the directions estimated in init() on the
                # pristine model, matching the base modifier exactly.
                current_directions = self.residual_directions
            else:
                reestimate = self.settings.reestimate or (
                    self._phase == "escalate"
                    and self.settings.escalation_force_reestimation
                )
                if reestimate:
                    current_directions = self._estimate_directions(
                        model,
                        slot_estimator,
                    )
                else:
                    # Without re-estimation, deeper stack steps reuse the
                    # pristine directions (estimated at a different layer
                    # position).
                    current_directions = self.residual_directions

            for layer_index in range(layer_count):
                layer_direction = self._layer_direction(
                    current_directions,
                    parameters,
                    step,
                    layer_index,
                )
                layer_direction = orthogonalize_against(
                    layer_direction,
                    applied[layer_index],
                )
                applied[layer_index].append(layer_direction)
                stacked_directions[layer_index].append(layer_direction)

                for component, modules in model.get_layer_modules(layer_index).items():
                    weight_distribution = parameters.weight_distributions[component]
                    strength = self._layer_strength(weight_distribution, layer_index)

                    # A weight of 0 disables this component's ablation.
                    if strength == 0:
                        continue

                    for module_index, module in enumerate(modules):
                        base_weight = self._weight_matrix(module)
                        row_norms = None
                        if self.settings.row_normalization != RowNormalization.NONE:
                            row_norms = LA.vector_norm(
                                base_weight,
                                dim=1,
                                keepdim=True,
                            )

                        # The effective weight includes the deltas applied by
                        # earlier stack steps (and the decoy kills), so each
                        # step ablates the direction as seen by the currently
                        # modified model — the adaptive multi-phase attack.
                        module_cast = cast(Linear, module)
                        weight_a = cast(Tensor, module_cast.lora_A["default"].weight)
                        weight_b = cast(Tensor, module_cast.lora_B["default"].weight)
                        delta = weight_b.data.to(torch.float32) @ weight_a.data.to(
                            torch.float32
                        )
                        effective_weight = base_weight + delta.to(base_weight.device)

                        lora_a, lora_b = direction_term(
                            effective_weight,
                            layer_direction.to(effective_weight.device),
                            strength,
                            row_norms,
                        )
                        self._assign_adapter_slot(module, step, lora_a, lora_b)

        if self.settings.row_normalization == RowNormalization.FULL:
            # Rebuild the direction slots as a magnitude-preserving rank-r
            # approximation of the simultaneous ablation of the whole stack
            # (the base modifier's "full" normalization, generalized to
            # stacks). The intermediate exact terms above remain in effect
            # for re-estimation; this final pass restores row magnitudes.
            rank = direction_slots
            for layer_index in range(layer_count):
                vectors = stacked_directions[layer_index]
                if not vectors:
                    continue

                for component, modules in model.get_layer_modules(layer_index).items():
                    weight_distribution = parameters.weight_distributions[component]
                    strength = self._layer_strength(weight_distribution, layer_index)
                    if strength == 0:
                        continue

                    for module in modules:
                        original_weight = self._weight_matrix(module)
                        row_norms = LA.vector_norm(
                            original_weight,
                            dim=1,
                            keepdim=True,
                        )
                        lora_a, lora_b = full_mode_stack_adapter(
                            original_weight,
                            vectors,
                            strength,
                            row_norms,
                            rank,
                            self.heretic_settings.seed,
                        )
                        self._assign_adapter_slot(module, 0, lora_a, lora_b)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self.lora_rank) 
