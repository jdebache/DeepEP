import torch
from typing import Tuple


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double() + 1, y.double() + 1
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return (1 - sim).item()


def safe_div(a, b) -> float:
    try:
        return a / b
    except ZeroDivisionError as e:
        if a == 0:
            return 0
        else:
            raise


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


@torch.compile(dynamic=True)
def per_token_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    aligned_n = align(n, 128)
    x_padded = torch.nn.functional.pad(x, (0, aligned_n - n), mode='constant', value=0)
    x_padded_view = x_padded.view(m, -1, 128)
    x_amax = x_padded_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (x_padded_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(
        m, aligned_n)[:, :n].contiguous(), (x_amax / 448.0).view(m, -1)


@torch.compile(dynamic=True)
def per_token_cast_back(x_fp8: torch.Tensor, x_scales: torch.Tensor) -> torch.Tensor:
    if x_fp8.numel() == 0:
        return x_fp8.to(torch.bfloat16)

    assert x_fp8.dim() == 2
    m, n = x_fp8.shape
    aligned_n = align(n, 128)
    x_fp8_padded = torch.nn.functional.pad(x_fp8, (0, aligned_n - n), mode='constant', value=0)
    if x_scales.dtype == torch.int:
        x_scales = x_scales.view(dtype=torch.uint8).to(torch.int) << 23
        x_scales = x_scales.view(dtype=torch.float)
    x_fp32_padded = x_fp8_padded.to(torch.float32).view(x_fp8.shape[0], -1, 128)
    x_scales = x_scales.view(x_fp8.shape[0], -1, 1)
    return (x_fp32_padded * x_scales).view(x_fp8_padded.shape).to(torch.bfloat16)[:, :n].contiguous()


def low_latency_nvfp4_cast_back(x_nvfp4: torch.Tensor,
                                x_scales: torch.Tensor,
                                x_global_scale: torch.Tensor,
                                use_ue8m0_for_sf: bool = False) -> torch.Tensor:
    """Reference dequantizer for the swizzled tensors returned by low-latency NVFP4 dispatch."""
    assert x_nvfp4.dtype == torch.uint8 and x_nvfp4.dim() == 3
    assert x_scales.dim() == 6
    assert x_scales.shape[0] == 32 and x_scales.shape[1] == 4 and x_scales.shape[3] == 4
    assert x_global_scale.dtype == torch.float32 and x_global_scale.numel() == 1

    _, _, rounded_m, _, rounded_k, num_local_experts = x_scales.shape
    assert x_nvfp4.shape[2] == num_local_experts

    if use_ue8m0_for_sf:
        assert x_scales.dtype == torch.uint8
        scales = (x_scales.to(torch.int32) << 23).view(torch.float32)
    else:
        assert x_scales.dtype == torch.float8_e4m3fn
        scales = x_scales.to(torch.float32)

    # Convert the GEMM-facing logical scale layout back to physical order, then unswizzle it into
    # expert-major [expert, token, hidden / 16] order.
    scales = scales.permute(5, 2, 4, 0, 1, 3)
    scales = scales.permute(0, 1, 4, 3, 2, 5).reshape(num_local_experts, rounded_m * 128, rounded_k * 4)

    nvfp4_table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
                               dtype=torch.float32,
                               device=x_nvfp4.device)
    packed = x_nvfp4.permute(2, 0, 1)
    low = nvfp4_table[(packed & 0xF).long()]
    high = nvfp4_table[((packed >> 4) & 0xF).long()]
    x_fp32 = torch.stack((low, high), dim=-1).reshape(num_local_experts, packed.shape[1], -1)
    token_scales = scales.repeat_interleave(16, dim=-1)[:, :x_fp32.shape[1], :x_fp32.shape[2]]
    return (x_fp32 * token_scales * x_global_scale.reciprocal()).to(torch.bfloat16).contiguous()


def pack_8xnvfp4_to_int32(x: torch.Tensor) -> torch.Tensor:
    num_tokens, hidden = x.shape
    nvfp4_table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=x.device)
    nvfp4_int = torch.arange(8, dtype=torch.int32, device=x.device)
    sign = (x < 0).to(torch.int32)
    indices = (x.abs().unsqueeze(-1) - nvfp4_table.view(1, 1, 8)).abs().argmin(dim=-1)
    int32_elements = (sign << 3) + nvfp4_int[indices]
    int32_elements = int32_elements.reshape(num_tokens, hidden // 8, 8)
    shifts = torch.tensor([28, 24, 20, 16, 12, 8, 4, 0], dtype=torch.int32, device=x.device)
    return (int32_elements << shifts).view(torch.uint32).sum(dim=-1).to(torch.uint32).view(torch.int32)


def quantize_bfloat16_to_nvfp4(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference quantizer for the packed NVFP4 transport tests."""
    assert x.dim() == 2 and x.size(1) % 64 == 0
    m, n = x.shape
    x_global_amax = x.abs().float().amax(dim=1).view(m, 1).clamp(1e-4)
    sf_scales = (6.0 * 448.0) / x_global_amax
    x_view = (x * sf_scales).view(m, n).view(m, -1, 16)
    x_amax = x_view.abs().float().amax(dim=2).clamp(1e-4)
    x_quantized = (x_view * (6.0 / x_amax.unsqueeze(2))).view(m, n)
    x_nvfp4_packed = pack_8xnvfp4_to_int32(x_quantized)
    x_scales = (x_amax / 6.0).to(torch.float8_e4m3fn).view(torch.int32)
    return x_nvfp4_packed, x_scales, sf_scales


def int32_to_8floats_lookup(tensor: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    assert tensor.dtype == torch.int32
    assert table.ndim == 1 and table.numel() == 16
    values = []
    for i in range(8):
        indices = ((tensor >> ((7 - i) * 4)) & 0xF).long()
        values.append(table[indices].unsqueeze(-1))
    output = torch.cat(values, dim=-1)
    return output.reshape(*output.shape[:-2], -1) if output.ndim > 2 else output


def dequantize_nvfp4_back_to_bfloat16(x_nvfp4: torch.Tensor,
                                      x_scales: torch.Tensor,
                                      x_sf_scale: torch.Tensor,
                                      use_ue8m0_for_nvfp4_sf: bool = False) -> torch.Tensor:
    """Reference dequantizer for packed NVFP4 tensors returned by dispatch."""
    nvfp4_table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
                               dtype=torch.float32,
                               device=x_nvfp4.device)
    if use_ue8m0_for_nvfp4_sf:
        x_scales = (x_scales.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
    else:
        x_scales = x_scales.view(torch.float8_e4m3fn).to(torch.float32)
    x_scales = x_scales * x_sf_scale.reciprocal()
    x_fp32 = int32_to_8floats_lookup(x_nvfp4, nvfp4_table)
    x_fp32 = x_fp32.view(*x_fp32.shape[:-1], -1, 16)
    x_fp32 = x_fp32 * x_scales.view(*x_scales.shape[:-1], -1, 1)
    return x_fp32.view(*x_nvfp4.shape[:-1], -1).to(torch.bfloat16)


def inplace_unique(x: torch.Tensor, num_slots: int) -> None:
    assert x.dim() == 2
    mask = x < 0
    x_padded = x.masked_fill(mask, num_slots)
    bin_count = torch.zeros((x.size(0), num_slots + 1), dtype=x.dtype, device=x.device)
    bin_count.scatter_add_(1, x_padded, torch.ones_like(x_padded))
    bin_count = bin_count[:, :num_slots]
    sorted_bin_count, sorted_bin_idx = torch.sort(bin_count, dim=-1, descending=True)
    sorted_bin_idx.masked_fill_(sorted_bin_count == 0, -1)
    sorted_bin_idx = torch.sort(sorted_bin_idx, descending=True, dim=-1).values
    x[:, :].fill_(-1)
    valid_len = min(num_slots, x.size(1))
    x[:, :valid_len] = sorted_bin_idx[:, :valid_len]


def create_grouped_scores(scores: torch.Tensor, group_idx: torch.Tensor, num_groups: int) -> torch.Tensor:
    num_tokens, num_experts = scores.shape
    scores = scores.view(num_tokens, num_groups, -1)
    mask = torch.zeros((num_tokens, num_groups), dtype=torch.bool, device=scores.device)
    mask = mask.scatter_(1, group_idx, True).unsqueeze(-1).expand_as(scores)
    return (scores * mask).view(num_tokens, num_experts)


def hash_tensor(t: torch.Tensor) -> int:
    return t.view(torch.int).sum().item()


def hash_tensors(*tensors) -> int:
    value = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            value ^= hash_tensors(*t)
        elif t is not None and isinstance(t, torch.Tensor):
            value ^= hash_tensor(t)
    return value


def count_bytes(*tensors) -> int:
    total = 0
    for t in tensors:
        if isinstance(t, (tuple, list)):
            total += count_bytes(*t)
        elif t is not None:
            total += t.numel() * t.element_size()
    return total
