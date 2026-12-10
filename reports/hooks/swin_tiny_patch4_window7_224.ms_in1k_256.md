# swin_tiny_patch4_window7_224.ms_in1k at 256

- created with: img_size=256 (position embeddings resampled once, at load)
- crop: CS1_R0805_V2_1_WIN_20220330_13_37_02_Pro_1
- timm 1.0.29, torch 2.14.0+cpu
| module | output shape | implied stride |
| --- | --- | --- |
| patch_embed | (1, 64, 64, 96) | 4 |
| layers.0 | (1, 64, 64, 96) | 4 |
| layers.1 | (1, 32, 32, 192) | 8 |
| layers.2 | (1, 16, 16, 384) | 16 |
| layers.3 | (1, 8, 8, 768) | 32 |
