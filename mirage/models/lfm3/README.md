# Vendored LFM3-VL code

The model files are copied from `LiquidAI/LFM3-VL-2B` at revision `f83d2b0a2296aaa277f394990a9b8b949ddf9691`. The code is Apache-2.0 licensed. The model weights use the LFM Open License v1.0.

Local edits:

- `modeling_lfm3.py`: imports the missing Transformers 5.21 helpers from `_compat.py`, and builds `Lfm3HybridCache` instead of `DynamicCache` when the model creates a cache.
- `modeling_lfm3_vl.py`: imports the missing mask, vision and compilation helpers from `_compat.py`.

The other vendored files are unchanged. `_compat.py` backports the Transformers 5.21 mask, vision, compilation-check, kernel-decorator, Accelerate-hook and convolution-cache behavior that the model needs on Transformers 5.10.1.
