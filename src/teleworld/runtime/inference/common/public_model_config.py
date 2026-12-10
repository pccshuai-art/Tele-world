# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import copy
import importlib.util
from typing import Any

_PUBLIC_TARGET_KEY = "_target"
_PUBLIC_TYPE_KEY = "_type"
_CLASS_NAME_KEY = "class_name"
_CONFIG_NAME_KEY = "config_name"
_TYPE_KEY = "_type"
_TARGET_KEY = "_target_"

_PUBLIC_VFM_URI_PREFIX = "teleworld://vfm/"

_TARGET_ALIASES = {
    "projects.teleworld.vfm.configs.base.defaults.vlm.create_qwen2_tokenizer_with_download": "create_qwen2_tokenizer_with_download",
    "projects.teleworld.vfm.configs.base.defaults.vlm.create_vlm_config": "create_vlm_config",
    "projects.teleworld.vfm.models.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file": "nemotron3_dense_vl_mot_config_from_json_file",
    "projects.teleworld.vfm.models.mot.unified_mot.Nemotron3DenseVLTextForCausalLM": "nemotron3_dense_vl_text_for_causal_lm",
    "projects.teleworld.vfm.models.mot.unified_mot.Qwen3VLMoTConfig.from_json_file": "qwen3_vl_mot_config_from_json_file",
    "projects.teleworld.vfm.models.mot.unified_mot.Qwen3VLTextForCausalLM": "qwen3_vl_text_for_causal_lm",
    "projects.teleworld.vfm.models.omni_mot_model.OmniMoTModel": "omni_mot_model",
    "projects.teleworld.vfm.processors.build_processor_lazy": "build_processor_lazy",
    "projects.teleworld.vfm.tokenizers.audio.avae.AVAEInterface": "avae_interface",
    "projects.teleworld.vfm.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface": "wan2pt2_vae_interface",
}

_TYPE_ALIASES = {
    "projects.teleworld.vfm.configs.base.defaults.activation_checkpointing.ActivationCheckpointingConfig": "activation_checkpointing_config",
    "projects.teleworld.vfm.configs.base.defaults.compile.CompileConfig": "compile_config",
    "projects.teleworld.vfm.configs.base.defaults.ema.EMAConfig": "ema_config",
    "projects.teleworld.vfm.configs.base.defaults.model_config.DiffusionExpertConfig": "diffusion_expert_config",
    "projects.teleworld.vfm.configs.base.defaults.model_config.FixedStepSamplerConfig": "fixed_step_sampler_config",
    "projects.teleworld.vfm.configs.base.defaults.model_config.LBLConfig": "lbl_config",
    "projects.teleworld.vfm.configs.base.defaults.model_config.OmniMoTModelConfig": "omni_mot_model_config",
    "projects.teleworld.vfm.configs.base.defaults.model_config.RectifiedFlowInferenceConfig": "rectified_flow_inference_config",
    "projects.teleworld.vfm.configs.base.defaults.model_config.RectifiedFlowTrainingConfig": "rectified_flow_training_config",
    "projects.teleworld.vfm.configs.base.defaults.parallelism.ParallelismConfig": "parallelism_config",
    "projects.teleworld.vfm.configs.base.defaults.quantization.QuantizationConfig": "quantization_config",
    "projects.teleworld.vfm.configs.base.defaults.vlm.PretrainedWeightsConfig": "pretrained_weights_config",
    "projects.teleworld.vfm.configs.base.defaults.vlm.VLMConfig": "vlm_config",
}

# Config objects can be serialized as either `_type` or `_target_` depending on
# whether they came from structured config metadata or LazyCall construction.
_TARGET_ALIASES.update(_TYPE_ALIASES)

_ALIAS_TARGETS = {alias: target for target, alias in _TARGET_ALIASES.items()}
_ALIAS_TYPES = {alias: target for target, alias in _TYPE_ALIASES.items()}


def build_public_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    """Build public HF model metadata from the internal LazyConfig model dict."""

    return _to_public_model_config(model_config)


def restore_model_config_from_public_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    """Restore the internal LazyConfig model dict from public HF model metadata."""

    return _from_public_model_config(model_config)


def model_config_uses_public_aliases(model_config: Any) -> bool:
    """Return whether a model config uses public aliases."""

    return _has_public_alias(model_config)


def load_model_config_from_hf_config(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Load internal model config from either legacy or public HF config."""

    if "model" in config_dict:
        model_config = config_dict["model"]
        if model_config_uses_public_aliases(model_config):
            return restore_model_config_from_public_model_config(model_config)
        return model_config
    raise KeyError("HF config must contain 'model'")


def _has_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_has_key(value, key) for value in obj.values())
    if isinstance(obj, list):
        return any(_has_key(value, key) for value in obj)
    return False


def _has_public_alias(obj: Any) -> bool:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in {_PUBLIC_TARGET_KEY, _CLASS_NAME_KEY, _CONFIG_NAME_KEY}:
                return True
            if key == _PUBLIC_TYPE_KEY and _is_type_alias(value):
                return True
            if _has_public_alias(value):
                return True
    elif isinstance(obj, list):
        return any(_has_public_alias(value) for value in obj)
    return False


def _to_public_model_config(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_to_public_model_config(item) for item in obj]
    if isinstance(obj, dict):
        data = {}
        for key, value in obj.items():
            if key == _TARGET_KEY:
                data[_PUBLIC_TARGET_KEY] = _target_to_alias(value)
            elif key == _TYPE_KEY:
                data[_PUBLIC_TYPE_KEY] = _type_to_alias(value)
            else:
                data[key] = _to_public_model_config(value)
        return data
    if isinstance(obj, str):
        return _to_public_string(obj)
    return copy.deepcopy(obj)


def _from_public_model_config(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_from_public_model_config(item) for item in obj]
    if isinstance(obj, dict):
        data = {}
        for key, value in obj.items():
            if key in {_PUBLIC_TARGET_KEY, _CLASS_NAME_KEY}:
                data[_TARGET_KEY] = _alias_to_runtime_target(value)
            elif key == _CONFIG_NAME_KEY or (key == _PUBLIC_TYPE_KEY and _is_type_alias(value)):
                data[_TYPE_KEY] = _alias_to_runtime_type(value)
            else:
                data[key] = _from_public_model_config(value)
        return data
    if isinstance(obj, str):
        return _from_public_string(obj)
    return copy.deepcopy(obj)


def _target_to_alias(target: Any) -> str:
    if not isinstance(target, str):
        raise TypeError(f"Expected target path string, got {type(target)}")
    canonical = _canonicalize_module_path(target)
    try:
        return _TARGET_ALIASES[canonical]
    except KeyError as exc:
        raise ValueError(f"No public alias registered for target path: {target}") from exc


def _type_to_alias(tp: Any) -> str:
    if not isinstance(tp, str):
        raise TypeError(f"Expected type path string, got {type(tp)}")
    canonical = _canonicalize_module_path(tp)
    try:
        return _TYPE_ALIASES[canonical]
    except KeyError as exc:
        raise ValueError(f"No public alias registered for type path: {tp}") from exc


def _alias_to_runtime_target(alias: Any) -> str:
    if not isinstance(alias, str):
        raise TypeError(f"Expected target alias string, got {type(alias)}")
    try:
        return _runtime_module_path(_ALIAS_TARGETS[alias])
    except KeyError as exc:
        raise ValueError(f"Unknown TeleWorld target alias: {alias}") from exc


def _alias_to_runtime_type(alias: Any) -> str:
    if not isinstance(alias, str):
        raise TypeError(f"Expected type alias string, got {type(alias)}")
    try:
        return _runtime_module_path(_ALIAS_TYPES[alias])
    except KeyError as exc:
        raise ValueError(f"Unknown TeleWorld type alias: {alias}") from exc


def _is_type_alias(value: Any) -> bool:
    return isinstance(value, str) and value in _ALIAS_TYPES


def _canonicalize_module_path(path: str) -> str:
    replacements = (
        # vlm → reasoner rename (upstream i4). Longer/more-specific rules first
        # so the reasoner subtree isn't shadowed by the general vfm rules below.
        ("teleworld.runtime.configs.base.defaults.reasoner.", "projects.teleworld.vfm.configs.base.defaults.vlm."),
        ("teleworld.runtime.configs.base.reasoner.", "projects.teleworld.vfm.configs.base.vlm."),
        ("teleworld.runtime.model.generator.reasoner.", "projects.teleworld.vfm.models.vlm."),
        ("teleworld.runtime.data.generator.reasoner.", "projects.teleworld.vfm.datasets.vlm."),
        ("teleworld.runtime.data.generator.augmentors.reasoner.", "projects.teleworld.vfm.datasets.augmentors.vlm."),
        ("teleworld.runtime.utils.generator.reasoner.", "projects.teleworld.vfm.utils.vlm."),
        ("teleworld._src.vfm.", "projects.teleworld.vfm."),
        ("teleworld.runtime.configs.base.", "projects.teleworld.vfm.configs.base."),
        ("teleworld.runtime.model.generator.tokenizers.", "projects.teleworld.vfm.tokenizers."),
        ("teleworld.runtime.model.generator.diffusion.", "projects.teleworld.vfm.diffusion."),
        ("teleworld.runtime.model.generator.", "projects.teleworld.vfm.models."),
        ("teleworld.runtime.data.generator.processors.", "projects.teleworld.vfm.processors."),
    )
    for old, new in replacements:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


def _runtime_module_path(canonical_path: str) -> str:
    if _module_exists("teleworld.runtime.model.generator"):
        return _replace_vfm_module_prefix(canonical_path, package="teleworld.runtime")
    if _module_exists("teleworld._src.vfm"):
        return canonical_path.replace("projects.teleworld.vfm.", "teleworld._src.vfm.", 1)
    return canonical_path


def _replace_vfm_module_prefix(canonical_path: str, *, package: str) -> str:
    replacements = (
        # vlm → reasoner (upstream rename). MUST precede the general vfm rules
        # so the specific vlm→reasoner subtree isn't shadowed by them.
        ("projects.teleworld.vfm.configs.base.defaults.vlm.", f"{package}.configs.base.defaults.reasoner."),
        ("projects.teleworld.vfm.configs.base.vlm.", f"{package}.configs.base.reasoner."),
        ("projects.teleworld.vfm.models.vlm.", f"{package}.model.generator.reasoner."),
        ("projects.teleworld.vfm.datasets.vlm.", f"{package}.data.generator.reasoner."),
        ("projects.teleworld.vfm.datasets.augmentors.vlm.", f"{package}.data.generator.augmentors.reasoner."),
        ("projects.teleworld.vfm.utils.vlm.", f"{package}.utils.generator.reasoner."),
        ("projects.teleworld.vfm.configs.base.", f"{package}.configs.base."),
        ("projects.teleworld.vfm.models.", f"{package}.model.generator."),
        ("projects.teleworld.vfm.tokenizers.", f"{package}.model.generator.tokenizers."),
        ("projects.teleworld.vfm.diffusion.", f"{package}.model.generator.diffusion."),
        ("projects.teleworld.vfm.processors.", f"{package}.data.generator.processors."),
        ("projects.teleworld.vfm.datasets.", f"{package}.data.generator."),
        ("projects.teleworld.vfm.scripts.action.", f"{package}.data.generator.action_scripts."),
        ("projects.teleworld.vfm.utils.", f"{package}.utils.generator."),
    )
    for old, new in replacements:
        if canonical_path.startswith(old):
            return new + canonical_path[len(old) :]
    return canonical_path


def _to_public_string(value: str) -> str:
    for prefix in ("projects/teleworld/vfm/", "teleworld/_src/vfm/"):
        if value.startswith(prefix):
            return _PUBLIC_VFM_URI_PREFIX + value[len(prefix) :]
    for package in ("teleworld.runtime",):
        public_value = _public_string_from_runtime_file_prefix(value, package=package)
        if public_value is not None:
            return public_value
    return value


def _public_string_from_runtime_file_prefix(value: str, *, package: str) -> str | None:
    replacements = (
        # reasoner → vlm (inverse of the upstream rename). MUST precede the
        # general vfm rules so the reasoner subtree isn't shadowed by them.
        # Mirrors the module-path rules in ``_canonicalize_module_path``.
        (f"{package}/configs/base/defaults/reasoner/", "configs/base/defaults/vlm/"),
        (f"{package}/configs/base/reasoner/", "configs/base/vlm/"),
        (f"{package}/model/generator/reasoner/", "models/vlm/"),
        (f"{package}/data/generator/augmentors/reasoner/", "datasets/augmentors/vlm/"),
        (f"{package}/data/generator/reasoner/", "datasets/vlm/"),
        (f"{package}/utils/generator/reasoner/", "utils/vlm/"),
        (f"{package}/configs/base/", "configs/base/"),
        (f"{package}/model/generator/tokenizers/", "tokenizers/"),
        (f"{package}/model/generator/diffusion/", "diffusion/"),
        (f"{package}/model/generator/", "models/"),
        (f"{package}/data/generator/processors/", "processors/"),
        (f"{package}/data/generator/action_scripts/", "scripts/action/"),
        (f"{package}/data/generator/", "datasets/"),
        (f"{package}/utils/generator/", "utils/"),
    )
    for old, new in replacements:
        if value.startswith(old):
            return _PUBLIC_VFM_URI_PREFIX + new + value[len(old) :]
    return None


def _from_public_string(value: str) -> str:
    if not value.startswith(_PUBLIC_VFM_URI_PREFIX):
        return value
    suffix = value[len(_PUBLIC_VFM_URI_PREFIX) :]
    if _module_exists("teleworld.runtime.model.generator"):
        return _replace_vfm_file_prefix(suffix, package="teleworld.runtime")
    if _module_exists("teleworld._src.vfm"):
        return f"teleworld/_src/vfm/{suffix}"
    return f"projects/teleworld/vfm/{suffix}"


def _replace_vfm_file_prefix(suffix: str, *, package: str) -> str:
    replacements = (
        # vlm → reasoner (upstream rename). MUST precede the general vfm rules
        # so the specific vlm→reasoner subtree isn't shadowed by them. Mirrors
        # the module-path rules in ``_replace_vfm_module_prefix``.
        ("configs/base/defaults/vlm/", f"{package}/configs/base/defaults/reasoner/"),
        ("configs/base/vlm/", f"{package}/configs/base/reasoner/"),
        ("models/vlm/", f"{package}/model/generator/reasoner/"),
        ("datasets/augmentors/vlm/", f"{package}/data/generator/augmentors/reasoner/"),
        ("datasets/vlm/", f"{package}/data/generator/reasoner/"),
        ("utils/vlm/", f"{package}/utils/generator/reasoner/"),
        ("configs/base/", f"{package}/configs/base/"),
        ("models/", f"{package}/model/generator/"),
        ("tokenizers/", f"{package}/model/generator/tokenizers/"),
        ("diffusion/", f"{package}/model/generator/diffusion/"),
        ("processors/", f"{package}/data/generator/processors/"),
        ("datasets/", f"{package}/data/generator/"),
        ("scripts/action/", f"{package}/data/generator/action_scripts/"),
        ("utils/", f"{package}/utils/generator/"),
    )
    for old, new in replacements:
        if suffix.startswith(old):
            return new + suffix[len(old) :]
    return f"{package}/_vfm_unmapped/{suffix}"


def _module_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False
