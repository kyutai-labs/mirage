"""Transformers 5.21 behavior needed by the vendored LFM3 code.

These helpers backport that behavior onto the pinned Transformers 5.10.1.
"""

import os
from collections.abc import Callable
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from transformers.cache_utils import (
    Cache,
    DynamicLayer,
    DynamicSlidingWindowLayer,
    LinearAttentionCacheLayerMixin,
)
from transformers.configuration_utils import PreTrainedConfig
from transformers.masking_utils import create_causal_mask as _create_causal_mask
from transformers.masking_utils import (
    create_sliding_window_causal_mask as _create_sliding_window_causal_mask,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.utils.import_utils import is_tracing
from transformers.vision_utils import get_vision_cu_seqlens

_CallableT = TypeVar("_CallableT", bound=Callable[..., Any])


def _axial_rope_parameters(
    config: PreTrainedConfig, device: torch.device | None = None, **kwargs: Any
) -> tuple[torch.Tensor, float]:
    spatial_dim = config.hidden_size // config.num_attention_heads // 2
    inv_freq = 1.0 / (
        config.rope_parameters["rope_theta"]
        ** (torch.arange(0, spatial_dim, 2, dtype=torch.float, device=device) / spatial_dim)
    )
    return inv_freq, 1.0


ROPE_INIT_FUNCTIONS.setdefault("axial", _axial_rope_parameters)


def use_kernel_func_from_hub_with_fallback(
    *args: Any, **kwargs: Any
) -> Callable[[_CallableT], _CallableT]:
    def decorator(function: _CallableT) -> _CallableT:
        return function

    return decorator


def force_accelerate_hooks(*args: Any, **kwargs: Any) -> Callable[[_CallableT], _CallableT]:
    def decorator(function: _CallableT) -> _CallableT:
        return function

    return decorator


def torch_compilable_check(
    cond: Any, msg: str | Callable[[], str], error_type: type[Exception] = ValueError
) -> None:
    if os.getenv("TRANSFORMERS_DISABLE_TORCH_CHECK", "0") == "1":
        return
    if is_tracing():
        if isinstance(cond, torch.Tensor):
            torch._check_tensor_all(cond)
        else:
            torch._check(cond)
        return
    msg_callable = (lambda: msg) if not callable(msg) else msg
    if callable(cond):
        cond = cond()
    if isinstance(cond, torch.Tensor):
        torch._check_tensor_all_with(error_type, cond, msg_callable)
    else:
        torch._check_with(error_type, cond, msg_callable)


class Lfm3ConvCacheLayer(LinearAttentionCacheLayerMixin):
    """Convolution cache layer with the Transformers 5.21 update semantics."""

    def __init__(self) -> None:
        super().__init__()
        self.conv_states: dict[int, torch.Tensor | None] = {  # pyright: ignore[reportIncompatibleVariableOverride]
            0: None
        }
        self.recurrent_states: dict[int, torch.Tensor | None] = {  # pyright: ignore[reportIncompatibleVariableOverride]
            0: None
        }
        self.is_conv_states_initialized: dict[int, bool] = {0: False}
        self.is_recurrent_states_initialized: dict[int, bool] = {0: False}
        self.has_previous_state: dict[int, bool] = {  # pyright: ignore[reportIncompatibleVariableOverride]
            0: False
        }
        self.conv_kernel_size: dict[int, int | None] = {0: None}
        self.record_past = False
        self.device: torch.device | None = None

    def lazy_initialization(
        self,
        conv_states: torch.Tensor | None = None,
        recurrent_states: torch.Tensor | None = None,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
    ) -> None:
        if conv_states is not None:
            self.device = conv_states.device
            kernel_size = conv_states.shape[-1] if conv_kernel_size is None else conv_kernel_size
            self.conv_kernel_size[state_idx] = kernel_size
            self.conv_states[state_idx] = torch.zeros(
                (*conv_states.shape[:-1], kernel_size),
                dtype=conv_states.dtype,
                device=conv_states.device,
            )
            self.is_conv_states_initialized[state_idx] = True
        if recurrent_states is not None:
            self.recurrent_states[state_idx] = torch.zeros_like(recurrent_states)
            self.is_recurrent_states_initialized[state_idx] = True

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not self.is_conv_states_initialized[state_idx]:
            self.lazy_initialization(
                conv_states, state_idx=state_idx, conv_kernel_size=conv_kernel_size
            )
        cached_state = self.conv_states[state_idx]
        kernel_size = self.conv_kernel_size[state_idx]
        assert cached_state is not None
        assert kernel_size is not None
        if not self.has_previous_state[state_idx]:
            full_conv_states = conv_states
            self.has_previous_state[state_idx] = True
            if not self.record_past and full_conv_states.shape[-1] < kernel_size:
                padding = kernel_size - full_conv_states.shape[-1]
                full_conv_states = F.pad(full_conv_states, (padding, 0))
        else:
            full_conv_states = torch.cat([cached_state, conv_states], dim=-1)
        if self.record_past:
            self.conv_states[state_idx] = full_conv_states
        else:
            cached_state.copy_(full_conv_states[..., -kernel_size:])
        return full_conv_states

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs: Any
    ) -> torch.Tensor:
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        cached_state = self.recurrent_states[state_idx]
        assert cached_state is not None
        cached_state.copy_(recurrent_states)
        return cached_state

    def reset(self) -> None:
        for state_idx in self.conv_states:
            if self.is_conv_states_initialized[state_idx]:
                conv_state = self.conv_states[state_idx]
                assert conv_state is not None
                conv_state.zero_()
            if self.is_recurrent_states_initialized[state_idx]:
                recurrent_state = self.recurrent_states[state_idx]
                assert recurrent_state is not None
                recurrent_state.zero_()
            self.has_previous_state[state_idx] = False

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for state_idx in self.conv_states:
            if self.is_conv_states_initialized[state_idx]:
                conv_state = self.conv_states[state_idx]
                assert conv_state is not None
                self.conv_states[state_idx] = conv_state.index_select(
                    0, beam_idx.to(conv_state.device)
                )
            if self.is_recurrent_states_initialized[state_idx]:
                recurrent_state = self.recurrent_states[state_idx]
                assert recurrent_state is not None
                self.recurrent_states[state_idx] = recurrent_state.index_select(
                    0, beam_idx.to(recurrent_state.device)
                )

    def offload(self) -> None:
        for state_idx in self.conv_states:
            if self.is_conv_states_initialized[state_idx]:
                conv_state = self.conv_states[state_idx]
                assert conv_state is not None
                self.conv_states[state_idx] = conv_state.to("cpu", non_blocking=True)
            if self.is_recurrent_states_initialized[state_idx]:
                recurrent_state = self.recurrent_states[state_idx]
                assert recurrent_state is not None
                self.recurrent_states[state_idx] = recurrent_state.to("cpu", non_blocking=True)

    def prefetch(self) -> None:
        assert self.device is not None
        for state_idx in self.conv_states:
            conv_state = self.conv_states[state_idx]
            if self.is_conv_states_initialized[state_idx] and conv_state is not None:
                self.conv_states[state_idx] = conv_state.to(self.device, non_blocking=True)
            recurrent_state = self.recurrent_states[state_idx]
            if self.is_recurrent_states_initialized[state_idx] and recurrent_state is not None:
                self.recurrent_states[state_idx] = recurrent_state.to(
                    self.device, non_blocking=True
                )


class Lfm3HybridCache(Cache):
    """Hybrid cache with one layer per LFM3 layer: convolution, sliding-window or full attention."""

    def __init__(self, config: PreTrainedConfig) -> None:
        layers: list[Any] = []
        for layer_type in config.layer_types:
            if layer_type == "conv":
                layers.append(Lfm3ConvCacheLayer())
            elif layer_type == "sliding_attention":
                layers.append(DynamicSlidingWindowLayer(sliding_window=config.sliding_window))
            else:
                layers.append(DynamicLayer())
        super().__init__(layers=layers)

    def has_previous_state(self, layer_idx: int | None = None) -> bool:
        if layer_idx is None:
            layer_idx = next(
                idx
                for idx in range(len(self.layers) - 1, -1, -1)
                if isinstance(self.layers[idx], Lfm3ConvCacheLayer)
            )
        layer = self.layers[layer_idx]
        if not isinstance(layer, Lfm3ConvCacheLayer):
            raise ValueError(f"Layer {layer_idx} is not an LFM3 convolution layer")
        return layer.has_previous_state[0]

    def reset(self) -> None:
        for layer in self.layers:
            if isinstance(layer, Lfm3ConvCacheLayer):
                layer.reset()
            elif isinstance(layer, DynamicLayer):
                # DynamicLayer.reset zeroes keys in place, keeping their length; drop them instead
                layer.keys = layer.values = None
                layer.is_initialized = False
                if isinstance(layer, DynamicSlidingWindowLayer):
                    layer.cumulative_length = 0


class _LayerCacheProxy:
    """Point 5.10.1 first-(non-)sliding mask sizing at the requested `layer_idx`."""

    def __init__(self, cache: Cache, layer_idx: int, sliding: bool) -> None:
        self.cache = cache
        self.is_sliding = [not sliding] * len(cache.layers)
        self.is_sliding[layer_idx] = sliding

    def __getattr__(self, name: str) -> Any:
        return getattr(self.cache, name)


def create_causal_mask(*args: Any, layer_idx: int | None = None, **kwargs: Any) -> Any:
    cache = kwargs.get("past_key_values")
    if cache is not None and layer_idx is not None:
        kwargs["past_key_values"] = _LayerCacheProxy(cache, layer_idx, False)
    return _create_causal_mask(*args, **kwargs)


def create_sliding_window_causal_mask(
    *args: Any, layer_idx: int | None = None, **kwargs: Any
) -> Any:
    cache = kwargs.get("past_key_values")
    if cache is not None and layer_idx is not None:
        kwargs["past_key_values"] = _LayerCacheProxy(cache, layer_idx, True)
    return _create_sliding_window_causal_mask(*args, **kwargs)


def create_recurrent_attention_mask(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs: Any,
) -> torch.Tensor | None:
    if attention_mask is None or attention_mask.ndim != 2 or inputs_embeds.shape[1] == 1:
        return None
    return attention_mask[:, -inputs_embeds.shape[1] :].contiguous()


def get_max_seqlen(
    cu_seqlens: torch.Tensor,
    config: PreTrainedConfig,
    kwargs: dict[str, Any] | None = None,
    kwarg_name: str = "max_seqlen",
) -> int | None:
    if kwargs is not None and (max_seqlen := kwargs.pop(kwarg_name, None)) is not None:
        return max_seqlen
    if "flash" not in (config._attn_implementation or ""):
        return None
    return int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())


def get_vision_attention_seqlens(
    grid_thw: torch.Tensor,
    config: PreTrainedConfig,
    merge_temporal: bool = False,
    kwargs: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, int | None]:
    cu_seqlens = get_vision_cu_seqlens(grid_thw, kwargs=kwargs)
    max_seqlen = get_max_seqlen(cu_seqlens, config, kwargs=kwargs)
    return cu_seqlens, max_seqlen
