import pytest
import torch

from surge.ops import neighborhood_attention2d


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "kh, kw, dim, width, stride, scale",
    [
        (9, 9, 64, 9, 1, 0.0),
        (9, 9, 64, 13, 1, -0.125),
        (9, 9, 64, 23, 1, 0.125),
        (9, 9, 64, 17, 2, 0.125),
        (5, 3, 16, 5, 1, 0.25),
        (7, 11, 32, 19, 1, 0.125),
        (13, 13, 128, 15, 1, 0.125),
    ],
)
def test_shifted_neighborhood(kh, kw, dim, width, stride, scale, dtype):
    height = kh + 2
    data = torch.randn(2, height, width, 3, 2, dim * stride, generator=torch.Generator().manual_seed(7)).to(dtype)
    q, k, v = data.to("mps")[..., ::stride].unbind(3)
    result = neighborhood_attention2d(q, k, v, (kh, kw), scale=scale)
    assert result.dtype == dtype and result.is_contiguous()

    q, k, v = data[..., ::stride].float().unbind(3)
    y = (torch.arange(height) - kh // 2).clamp(0, height - kh)[:, None] + torch.arange(kh)
    x = (torch.arange(width) - kw // 2).clamp(0, width - kw)[:, None] + torch.arange(kw)
    keys = k[:, y[:, None, :, None], x[None, :, None, :]]
    values = v[:, y[:, None, :, None], x[None, :, None, :]]
    scores = torch.einsum("byxhd,byxijhd->byxhij", q, keys) * scale
    weights = scores.flatten(-2).softmax(-1).view_as(scores)
    expected = torch.einsum("byxhij,byxijhd->byxhd", weights, values)
    atol = {torch.float16: 1e-3, torch.float32: 1e-5, torch.bfloat16: 8e-3}
    torch.testing.assert_close(result.cpu().float(), expected, rtol=0, atol=atol[dtype])
