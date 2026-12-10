"""Your hand-written attention (`pcbi.bench.attention.MyAttention`) must match timm's fused one."""

import timm
import torch
from pcbi.bench.attention import MyAttention


def test_my_attention_matches_timm_vit_s_block_0():
    torch.manual_seed(0)
    model = timm.create_model("vit_small_patch16_224", pretrained=False).eval().float()
    timm_attn = model.blocks[0].attn
    mine = MyAttention.from_timm(timm_attn).eval().float()

    x = torch.randn(2, 197, 384)
    with torch.no_grad():
        expected = timm_attn(x)
        got = mine(x)

    assert got.shape == expected.shape == (2, 197, 384)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-4)
