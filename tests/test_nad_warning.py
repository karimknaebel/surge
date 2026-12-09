import pytest
import torch

from surge.models.modules.heads.nad import NAD


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_bf16_warning_works_with_fullgraph():
    model = torch.compile(NAD(dim_in=[64], dim_out=[3], embed_dim=[64], depth=1).cuda().eval(), fullgraph=True)
    features = [torch.randn(1, 64, 9, 11, device="cuda")]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        with pytest.warns(UserWarning, match="BF16 autocast"):
            model(features)
        with (
            torch.compiler.set_stance("fail_on_recompile"),
            pytest.warns(UserWarning, match="BF16 autocast"),
        ):
            model(features)
