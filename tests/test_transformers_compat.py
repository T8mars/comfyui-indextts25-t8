from __future__ import annotations

from types import SimpleNamespace

import torch
from packaging.version import Version
from transformers import GenerationConfig, LogitsProcessorList, __version__ as transformers_version

from indextts.gpt._hf4_compat import DynamicCache, fill_generation_defaults
from indextts.gpt.model_v2 import GPT2InferenceModel
from indextts.gpt.transformers_generation_utils import GenerationMixin
from indextts.utils.jit_compat import jit_script


def test_supported_transformers_generation_api():
    version = Version(transformers_version)
    assert Version("4.52.1") <= version < Version("6")
    assert GenerationMixin in GPT2InferenceModel.__bases__

    model = GenerationMixin()
    model.config = SimpleNamespace(vocab_size=1024, is_encoder_decoder=False)
    generation_config = GenerationConfig()
    model._prepare_special_tokens(generation_config, device="cpu")
    processors = model._get_logits_processor(
        generation_config=generation_config,
        input_ids_seq_length=1,
        encoder_input_ids=None,
        prefix_allowed_tokens_fn=None,
        logits_processor=LogitsProcessorList(),
        device="cpu",
    )
    assert isinstance(processors, LogitsProcessorList)


def test_generation_defaults_match_transformers_v4():
    config = fill_generation_defaults(GenerationConfig(top_p=0.8))
    assert config.top_p == 0.8
    assert (config.num_beams, config.top_k, config.temperature) == (1, 50, 1.0)
    assert config.repetition_penalty == config.length_penalty == 1.0
    assert config.do_sample is False


def test_dynamic_cache_round_trips_legacy_tuples():
    legacy = tuple((torch.full((1, 2, 3, 4), layer), torch.full((1, 2, 3, 4), -layer)) for layer in (1.0, 2.0))
    cache = DynamicCache.from_legacy_cache(legacy)
    assert cache.get_seq_length() == 3
    for restored, original in zip(cache.to_legacy_cache(), legacy, strict=True):
        assert torch.equal(restored[0], original[0]) and torch.equal(restored[1], original[1])


def test_offloaded_generation_uses_modern_cache_without_legacy_symbol(monkeypatch):
    import transformers.cache_utils as caches
    from indextts.gpt import _hf4_compat

    class ModernCache:
        def __init__(self, *, offloading=False):
            self.offloading = offloading

    monkeypatch.delattr(caches, "OffloadedCache", raising=False)
    monkeypatch.setattr(_hf4_compat, "DynamicCache", ModernCache)
    model = GenerationMixin()
    model.config = SimpleNamespace(is_encoder_decoder=False)
    model._supports_cache_class = True
    kwargs = {}
    config = SimpleNamespace(use_cache=True, cache_implementation="offloaded")
    model._prepare_cache_for_generation(config, kwargs, None, 1, 32, torch.device("cpu"))
    assert kwargs["past_key_values"].offloading is True


def test_offloaded_generation_keeps_legacy_api(monkeypatch):
    import transformers.cache_utils as caches
    from indextts.gpt import _hf4_compat

    monkeypatch.setattr(_hf4_compat, "DynamicCache", object)
    monkeypatch.setattr(caches, "OffloadedCache", dict, raising=False)
    assert _hf4_compat.create_offloaded_cache() == {}


def test_jit_script_runs_eagerly_without_torchscript(monkeypatch):
    def double(value):
        return value * 2

    monkeypatch.delattr(torch.jit, "script", raising=False)
    assert jit_script(double) is double
