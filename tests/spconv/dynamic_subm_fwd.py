"""Run on CUDA: python tests/spconv/dynamic_subm_fwd.py."""
import torch
from flex_gemm.ops import spconv
from flex_gemm.ops.spconv.submanifold_conv3d import SubMConv3dFunction
from flex_gemm.kernels.triton.spconv.sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk import (
    sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk,
)


@torch.no_grad()
def main():
    torch.manual_seed(42)
    device = "cuda"
    weight = torch.randn(32, 3, 3, 3, 32, device=device, dtype=torch.float16) * 0.05
    bias = torch.randn(32, device=device, dtype=torch.float16) * 0.05
    shape = torch.Size([1, 32, 16, 16, 16])
    for n in (257, 319, 511, 513):
        xyz = torch.randperm(4096, device=device)[:n]
        coords = torch.stack([xyz * 0, xyz // 256, xyz // 16 % 16, xyz % 16], dim=1).int().contiguous()
        feats = torch.randn(n, 32, device=device, dtype=torch.float16)
        spconv.set_algorithm(spconv.Algorithm.EXPLICIT_GEMM)
        ref = spconv.sparse_submanifold_conv3d(feats, coords, shape, weight, bias)[0]
        spconv.set_algorithm(spconv.Algorithm.MASKED_IMPLICIT_GEMM_SPLITK)
        cache = SubMConv3dFunction._compute_neighbor_cache(coords, shape, (3, 3, 3), (1, 1, 1), False)
        for split in (1, 2):
            # Force both branches rather than relying on the outer tuning decision.
            result = sparse_submanifold_conv_fwd_masked_implicit_gemm_splitk.kernel(
                feats, weight.reshape(32, 27, 32), bias,
                cache.neighbor_map, cache.sorted_idx,
                cache.valid_kernel_callback, cache.valid_kernel_seg_callback, SPLITK=split,
            )
            torch.testing.assert_close(result, ref, atol=0.015, rtol=0.02)
        print(f"Passed N={n}", flush=True)


if __name__ == "__main__":
    main()
