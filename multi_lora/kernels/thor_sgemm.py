"""Thor LoRA kernel;通过槽位元素偏移直接读取统一内存 bank."""

import torch
import triton
import triton.language as tl

from multi_lora.batch_info import KernelInputMetaData


@triton.jit
def _thor_lora_a_gemm_kernel(
    input_tensor,
    weight_bank,
    weight_offsets,
    output_tensor,
    max_rank,
    input_dim,
    input_stride_0,
    input_stride_1,
    output_stride_0,
    output_stride_1,
    seg_lens,
    seg_indptr,
    weight_indices,
    lora_ranks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    segment_id = tl.program_id(axis=1)
    slot = tl.load(weight_indices + segment_id)
    rank = tl.load(lora_ranks + slot)
    if rank == 0:
        return

    program_id = tl.program_id(axis=0)
    segment_start = tl.load(seg_indptr + segment_id)
    segment_length = tl.load(seg_lens + segment_id)
    output_columns = tl.minimum(max_rank, rank)
    num_pid_n = tl.cdiv(output_columns, BLOCK_N)
    pid_m = program_id // num_pid_n
    pid_n = program_id % num_pid_n

    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offset = tl.arange(0, BLOCK_K)
    input_ptrs = input_tensor + segment_start * input_stride_0 + (
        m_offset[:, None] * input_stride_0 + k_offset[None, :] * input_stride_1
    )
    bank_offset = tl.load(weight_offsets + slot)
    weight_ptrs = weight_bank + bank_offset + (
        n_offset[:, None] * input_dim + k_offset[None, :]
    )

    partial_sum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_index in range(0, tl.cdiv(input_dim, BLOCK_K)):
        input_tile = tl.load(
            input_ptrs,
            mask=(m_offset[:, None] < segment_length)
            & (k_offset[None, :] < input_dim - k_index * BLOCK_K),
            other=0.0,
        )
        weight_tile = tl.load(
            weight_ptrs,
            mask=(n_offset[:, None] < output_columns)
            & (k_offset[None, :] < input_dim - k_index * BLOCK_K),
            other=0.0,
        )
        partial_sum += tl.dot(input_tile, tl.trans(weight_tile))
        input_ptrs += BLOCK_K * input_stride_1
        weight_ptrs += BLOCK_K

    partial_sum = partial_sum.to(input_tensor.dtype.element_ty)
    output_ptrs = output_tensor + segment_start * output_stride_0 + (
        m_offset[:, None] * output_stride_0 + n_offset[None, :] * output_stride_1
    )
    output_mask = (m_offset[:, None] < segment_length) & (
        n_offset[None, :] < output_columns
    )
    tl.store(output_ptrs, partial_sum, mask=output_mask)


@triton.jit
def _thor_lora_a_gemv_kernel(
    input_tensor,
    weight_bank,
    weight_offsets,
    output_tensor,
    max_rank,
    input_dim,
    input_stride_0,
    input_stride_1,
    output_stride_0,
    output_stride_1,
    seg_indptr,
    weight_indices,
    lora_ranks,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    segment_id = tl.program_id(axis=1)
    slot = tl.load(weight_indices + segment_id)
    rank = tl.load(lora_ranks + slot)
    if rank == 0:
        return

    pid_n = tl.program_id(axis=0)
    output_columns = tl.minimum(max_rank, rank)
    if pid_n * BLOCK_N >= output_columns:
        return
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offset = tl.arange(0, BLOCK_K)
    segment_start = tl.load(seg_indptr + segment_id)
    bank_offset = tl.load(weight_offsets + slot)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_index in range(0, tl.cdiv(input_dim, BLOCK_K)):
        current_k = k_index * BLOCK_K + k_offset
        input_vector = tl.load(
            input_tensor + segment_start * input_stride_0 + current_k * input_stride_1,
            mask=k_offset < input_dim - k_index * BLOCK_K,
            other=0.0,
        )
        weight_tile = tl.load(
            weight_bank + bank_offset + n_offset[:, None] * input_dim + current_k[None, :],
            mask=(n_offset[:, None] < output_columns)
            & (k_offset[None, :] < input_dim - k_index * BLOCK_K),
            other=0.0,
        )
        acc += tl.sum(weight_tile * input_vector[None, :], axis=1)

    acc = acc.to(input_tensor.dtype.element_ty)
    tl.store(
        output_tensor + segment_start * output_stride_0 + n_offset * output_stride_1,
        acc,
        mask=n_offset < output_columns,
    )


@triton.jit
def _thor_lora_b_gemm_kernel(
    input_tensor,
    weight_bank,
    weight_offsets,
    output_tensor,
    output_dim,
    input_stride_0,
    input_stride_1,
    output_stride_0,
    output_stride_1,
    seg_lens,
    seg_indptr,
    weight_indices,
    lora_ranks,
    scalings,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    segment_id = tl.program_id(axis=1)
    slot = tl.load(weight_indices + segment_id)
    rank = tl.load(lora_ranks + slot)
    if rank == 0:
        return

    program_id = tl.program_id(axis=0)
    segment_start = tl.load(seg_indptr + segment_id)
    segment_length = tl.load(seg_lens + segment_id)
    scaling = tl.load(scalings + slot)
    num_pid_n = tl.cdiv(output_dim, BLOCK_N)
    pid_m = program_id // num_pid_n
    pid_n = program_id % num_pid_n

    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offset = tl.arange(0, BLOCK_K)
    input_ptrs = input_tensor + segment_start * input_stride_0 + (
        m_offset[:, None] * input_stride_0 + k_offset[None, :] * input_stride_1
    )
    bank_offset = tl.load(weight_offsets + slot)
    weight_ptrs = weight_bank + bank_offset + (
        n_offset[:, None] * rank + k_offset[None, :]
    )

    partial_sum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_index in range(0, tl.cdiv(rank, BLOCK_K)):
        input_tile = tl.load(
            input_ptrs,
            mask=(m_offset[:, None] < segment_length)
            & (k_offset[None, :] < rank - k_index * BLOCK_K),
            other=0.0,
        )
        weight_tile = tl.load(
            weight_ptrs,
            mask=(n_offset[:, None] < output_dim)
            & (k_offset[None, :] < rank - k_index * BLOCK_K),
            other=0.0,
        )
        partial_sum += tl.dot(input_tile, tl.trans(weight_tile))
        input_ptrs += BLOCK_K * input_stride_1
        weight_ptrs += BLOCK_K

    partial_sum *= scaling
    partial_sum = partial_sum.to(input_tensor.dtype.element_ty)
    output_ptrs = output_tensor + segment_start * output_stride_0 + (
        m_offset[:, None] * output_stride_0 + n_offset[None, :] * output_stride_1
    )
    output_mask = (m_offset[:, None] < segment_length) & (
        n_offset[None, :] < output_dim
    )
    partial_sum += tl.load(output_ptrs, mask=output_mask, other=0.0)
    tl.store(output_ptrs, partial_sum, mask=output_mask)


@triton.jit
def _thor_lora_b_gemv_kernel(
    input_tensor,
    weight_bank,
    weight_offsets,
    output_tensor,
    output_dim,
    input_stride_0,
    input_stride_1,
    output_stride_0,
    output_stride_1,
    seg_indptr,
    weight_indices,
    lora_ranks,
    scalings,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    segment_id = tl.program_id(axis=1)
    slot = tl.load(weight_indices + segment_id)
    rank = tl.load(lora_ranks + slot)
    if rank == 0:
        return

    pid_n = tl.program_id(axis=0)
    scaling = tl.load(scalings + slot)
    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offset = tl.arange(0, BLOCK_K)
    segment_start = tl.load(seg_indptr + segment_id)
    bank_offset = tl.load(weight_offsets + slot)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_index in range(0, tl.cdiv(rank, BLOCK_K)):
        current_k = k_index * BLOCK_K + k_offset
        input_vector = tl.load(
            input_tensor + segment_start * input_stride_0 + current_k * input_stride_1,
            mask=k_offset < rank - k_index * BLOCK_K,
            other=0.0,
        )
        weight_tile = tl.load(
            weight_bank + bank_offset + n_offset[:, None] * rank + current_k[None, :],
            mask=(n_offset[:, None] < output_dim)
            & (k_offset[None, :] < rank - k_index * BLOCK_K),
            other=0.0,
        )
        acc += tl.sum(weight_tile * input_vector[None, :], axis=1)

    acc *= scaling
    acc = acc.to(input_tensor.dtype.element_ty)
    output_ptrs = output_tensor + segment_start * output_stride_0 + n_offset * output_stride_1
    output_mask = n_offset < output_dim
    acc += tl.load(output_ptrs, mask=output_mask, other=0.0)
    tl.store(output_ptrs, acc, mask=output_mask)


def _validate_bank(weight_bank: torch.Tensor, weight_offsets: torch.Tensor) -> None:
    assert weight_bank.device.type == "cpu" and weight_bank.is_pinned()
    assert weight_bank.is_contiguous()
    assert weight_offsets.dtype == torch.int64 and weight_offsets.is_contiguous()


def thor_lora_a_fwd(
    input_tensor: torch.Tensor,
    weight_bank: torch.Tensor,
    weight_offsets: torch.Tensor,
    kernel_input_metadata: KernelInputMetaData,
    output: torch.Tensor,
    max_rank: int,
    input_dim: int,
) -> torch.Tensor:
    """A 阶段 bank 直读;weight_offsets 的元素单位与 bank 元素一致."""
    assert input_tensor.is_contiguous() and output.is_contiguous()
    _validate_bank(weight_bank, weight_offsets)
    block_m = 16
    block_n = 16
    block_k = 256
    grid = (
        triton.cdiv(kernel_input_metadata.max_len, block_m)
        * triton.cdiv(max_rank, block_n),
        kernel_input_metadata.bs,
    )
    if kernel_input_metadata.max_len == 1:
        _thor_lora_a_gemv_kernel[(triton.cdiv(max_rank, 16), kernel_input_metadata.bs)](
            input_tensor,
            weight_bank,
            weight_offsets,
            output,
            max_rank,
            input_dim,
            input_tensor.stride(0),
            input_tensor.stride(1),
            output.stride(0),
            output.stride(1),
            kernel_input_metadata.seg_indptr,
            kernel_input_metadata.weight_indices,
            kernel_input_metadata.lora_ranks,
            BLOCK_N=16,
            BLOCK_K=256,
        )
        return output
    _thor_lora_a_gemm_kernel[grid](
        input_tensor,
        weight_bank,
        weight_offsets,
        output,
        max_rank,
        input_dim,
        input_tensor.stride(0),
        input_tensor.stride(1),
        output.stride(0),
        output.stride(1),
        kernel_input_metadata.seg_lens,
        kernel_input_metadata.seg_indptr,
        kernel_input_metadata.weight_indices,
        kernel_input_metadata.lora_ranks,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return output


def thor_lora_b_fwd(
    input_tensor: torch.Tensor,
    weight_bank: torch.Tensor,
    weight_offsets: torch.Tensor,
    kernel_input_metadata: KernelInputMetaData,
    output_dim: int,
    base_output: torch.Tensor | None = None,
) -> torch.Tensor:
    """B 阶段 bank 直读;实际行 stride 使用该槽位的 rank."""
    assert input_tensor.is_contiguous()
    _validate_bank(weight_bank, weight_offsets)
    if base_output is None:
        base_output = torch.zeros(
            (input_tensor.shape[0], output_dim),
            device=input_tensor.device,
            dtype=input_tensor.dtype,
        )
    block_m = 16
    block_n = 256
    block_k = 16
    grid = (
        triton.cdiv(kernel_input_metadata.max_len, block_m)
        * triton.cdiv(output_dim, block_n),
        kernel_input_metadata.bs,
    )
    if kernel_input_metadata.max_len == 1:
        _thor_lora_b_gemv_kernel[(triton.cdiv(output_dim, 256), kernel_input_metadata.bs)](
            input_tensor,
            weight_bank,
            weight_offsets,
            base_output,
            output_dim,
            input_tensor.stride(0),
            input_tensor.stride(1),
            base_output.stride(0),
            base_output.stride(1),
            kernel_input_metadata.seg_indptr,
            kernel_input_metadata.weight_indices,
            kernel_input_metadata.lora_ranks,
            kernel_input_metadata.scalings,
            BLOCK_N=256,
            BLOCK_K=64,
        )
        return base_output
    _thor_lora_b_gemm_kernel[grid](
        input_tensor,
        weight_bank,
        weight_offsets,
        base_output,
        output_dim,
        input_tensor.stride(0),
        input_tensor.stride(1),
        base_output.stride(0),
        base_output.stride(1),
        kernel_input_metadata.seg_lens,
        kernel_input_metadata.seg_indptr,
        kernel_input_metadata.weight_indices,
        kernel_input_metadata.lora_ranks,
        kernel_input_metadata.scalings,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return base_output
