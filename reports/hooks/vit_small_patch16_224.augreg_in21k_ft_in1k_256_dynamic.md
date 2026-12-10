# vit_small_patch16_224.augreg_in21k_ft_in1k at 256

- created with: dynamic_img_size=True (position embeddings resampled on every forward pass)
- crop: CS1_R0805_V2_1_WIN_20220330_13_37_02_Pro_1
- timm 1.0.29, torch 2.14.0+cpu
| module | output shape | implied stride |
| --- | --- | --- |
| patch_embed | (1, 16, 16, 384) | 16 |
| blocks.0 | (1, 257, 384) | 16 |
| blocks.5 | (1, 257, 384) | 16 |
| blocks.11 | (1, 257, 384) | 16 |
