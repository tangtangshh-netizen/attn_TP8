"""TileLang AscendC implementation of explicit-sparse MLA.

The first implementation is deliberately correctness oriented.  One TileLang
preprocess program gathers and dequantizes each selected paged KV record into
a BF16 workspace.  A second program owns one (query row, local head) and runs
the 128-token online-softmax recurrence from the DS41 CPU golden.

Only quant_mode=1, TND queries and PA_BBND KV records are covered.  ORI rows
contain 512 E4M3 values followed by 16 BF16 group32 scales; CMP rows contain
256 packed E2M1 bytes followed by 32 BF16 group16 scales.
"""

import math
import threading

import torch
import tilelang
from tilelang.ascend import language as T

HEAD_DIM = 512
TILE_N = 128
ORI_ROW_BYTES = 544
CMP_ROW_BYTES = 320
ORI_DATA_BYTES = 512
CMP_DATA_BYTES = 256
METADATA_SIZE = 1024

_LOCK = threading.Lock()
_GATHER_KERNELS = {}
_ATTENTION_KERNELS = {}


def _gather_key(
    rows,
    index_width,
    padded_width,
    total_width,
    col_offset,
    batch,
    table_width,
    page_size,
    pages,
    side,
):
    return (
        rows,
        index_width,
        padded_width,
        total_width,
        col_offset,
        batch,
        table_width,
        page_size,
        pages,
        side,
    )


def _attention_key(rows, heads, ori_width, cmp_width, has_cmp, scale):
    return (rows, heads, ori_width, cmp_width, has_cmp, scale)


@tilelang.jit(out_idx=[])
def _build_gather(
    rows: int,
    index_width: int,
    padded_width: int,
    total_width: int,
    col_offset: int,
    batch: int,
    table_width: int,
    page_size: int,
    pages: int,
    side: str,
):
    is_ori = side == "ori"
    row_bytes = ORI_ROW_BYTES if is_ori else CMP_ROW_BYTES
    data_bytes = ORI_DATA_BYTES if is_ori else CMP_DATA_BYTES
    group_size = 32 if is_ori else 16
    scale_offset = data_bytes
    programs = rows * padded_width

    @T.prim_func
    def gather_dequant(
        kv: T.Tensor((pages, page_size, 1, row_bytes), "uint8"),
        indices: T.Tensor((rows, 1, index_width), "int32"),
        lengths: T.Tensor((rows, 1), "int32"),
        cu_seqlens_q: T.Tensor((batch + 1,), "int32"),
        block_table: T.Tensor((batch, table_width), "int32"),
        workspace: T.Tensor((rows, total_width, HEAD_DIM), "bfloat16"),
    ):
        with T.Kernel(programs) as pid:
            row = pid // padded_width
            col = pid % padded_width
            raw = T.alloc_shared((row_bytes,), "uint8")
            out = T.alloc_shared((HEAD_DIM,), "bfloat16")
            cu = T.alloc_shared((batch + 1,), "int32")
            length = T.alloc_shared((1,), "int32")
            index = T.alloc_shared((1,), "int32")
            physical = T.alloc_shared((1,), "int32")
            batch_id = T.alloc_shared((1,), "int32")

            T.copy(cu_seqlens_q, cu)
            T.copy(lengths[row, 0], length[0])
            with T.SimtVF(threads=128):
                for d in T.Parallel(HEAD_DIM):
                    T.buffer_store(out, T.cast(0.0, "bfloat16"), d)
            if col < T.min(index_width, length[0]):
                T.buffer_store(batch_id, 0, 0)
                for b in range(batch):
                    if row >= cu[b + 1]:
                        T.buffer_store(batch_id, b + 1, 0)

                T.copy(indices[row, 0, col], index[0])
                logical = index[0]
                logical_page = logical // page_size
                page_offset = logical % page_size
                T.copy(block_table[batch_id[0], logical_page], physical[0])

                T.copy(
                    kv[physical[0], page_offset, 0, 0:row_bytes],
                    raw[0:row_bytes],
                )

                with T.SimtVF(threads=128):
                    for d in T.Parallel(HEAD_DIM):
                        group = d // group_size
                        scale_lo = T.Cast(
                            "uint16", raw[scale_offset + 2 * group]
                        )
                        scale_hi = T.Cast(
                            "uint16", raw[scale_offset + 2 * group + 1]
                        )
                        scale_bits = scale_lo | (scale_hi << 8)
                        scale = T.reinterpret("bfloat16", scale_bits)

                        if is_ori:
                            code = T.reinterpret("float8_e4m3fn", raw[d])
                            value = T.cast(code, "bfloat16")
                        else:
                            packed = T.Cast("int32", raw[d // 2])
                            code = T.if_then_else(
                                d % 2 == 0,
                                packed & 15,
                                (packed >> 4) & 15,
                            )
                            magnitude = code & 7
                            value_f32 = T.if_then_else(
                                magnitude == 1, 0.5, 0.0
                            )
                            value_f32 = T.if_then_else(
                                magnitude == 2, 1.0, value_f32
                            )
                            value_f32 = T.if_then_else(
                                magnitude == 3, 1.5, value_f32
                            )
                            value_f32 = T.if_then_else(
                                magnitude == 4, 2.0, value_f32
                            )
                            value_f32 = T.if_then_else(
                                magnitude == 5, 3.0, value_f32
                            )
                            value_f32 = T.if_then_else(
                                magnitude == 6, 4.0, value_f32
                            )
                            value_f32 = T.if_then_else(
                                magnitude == 7, 6.0, value_f32
                            )
                            value_f32 = T.if_then_else(
                                code >= 8, -value_f32, value_f32
                            )
                            value = T.cast(value_f32, "bfloat16")

                        scaled = T.cast(value, "float32") * T.cast(
                            scale, "float32"
                        )
                        out[d] = T.cast(scaled, "bfloat16")

            # Every padded column is owned by exactly one program, including
            # columns beyond the actual index tensor and beyond row length.
            T.copy(out, workspace[row, col_offset + col, :])

    return gather_dequant


def _emit_attention_side(
    *,
    kv,
    lengths,
    row,
    base,
    tile_count,
    q_ub,
    k_ub,
    product,
    acc,
    scores,
    dot,
    tile_max,
    tile_sum,
    m_state,
    l_state,
    alpha,
    length,
    softmax_scale,
):
    """Emit one ORI/CMP prefix in the current eager TileLang builder.

    The gather kernel zero-fills 128-column padding.  All lanes can therefore
    execute unconditionally; invalid scores are -inf and probabilities are 0.
    An empty trailing tile keeps the previous row maximum unchanged.
    """
    T.buffer_store(length, lengths[row, 0], 0)
    with T.serial(tile_count) as tile_id:
        start = tile_id * TILE_N
        count = T.max(0, T.min(TILE_N, length[0] - start))
        with T.SimtVF(threads=128):
            with T.Parallel(TILE_N) as t:
                T.buffer_store(scores, -T.infinity("float32"), t)

        with T.serial(TILE_N) as t:
            T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
            with T.SimtVF(threads=128):
                with T.Parallel(HEAD_DIM) as d:
                    T.buffer_store(
                        product,
                        T.cast(q_ub[d], "float32")
                        * T.cast(k_ub[d], "float32"),
                        d,
                    )
                T.reduce_sum(product, dot, dim=0, clear=True)
                T.buffer_store(
                    scores,
                    T.if_then_else(
                        t < count,
                        dot[0] * softmax_scale,
                        -T.infinity("float32"),
                    ),
                    t,
                )

        with T.SimtVF(threads=128):
            T.reduce_max(scores, tile_max, dim=0, clear=True)
            old_m = m_state[0]
            candidate_m = T.max(old_m, T.max(tile_max[0], 0.0))
            new_m = T.if_then_else(count > 0, candidate_m, old_m)
            rescale = T.exp(old_m - new_m)
            # Also covers old_m == new_m == -inf for an empty -inf-sink row.
            rescale = T.if_then_else(old_m == new_m, 1.0, rescale)
            T.buffer_store(alpha, rescale, 0)
            T.buffer_store(m_state, new_m, 0)
            with T.Parallel(HEAD_DIM) as d:
                T.buffer_store(acc, acc[d] * alpha[0], d)
            with T.Parallel(TILE_N) as t:
                probability = T.if_then_else(
                    t < count, T.exp(scores[t] - new_m), 0.0
                )
                T.buffer_store(scores, probability, t)
            T.reduce_sum(scores, tile_sum, dim=0, clear=True)
            T.buffer_store(
                l_state, l_state[0] * alpha[0] + tile_sum[0], 0
            )

        # The denominator uses FP32 exp values; PV explicitly rounds each
        # probability through BF16 before multiplying the BF16 KV values.
        with T.serial(TILE_N) as t:
            T.evaluate(T.copy(kv[row, base + start + t, :], k_ub))
            with T.SimtVF(threads=128):
                p_bf16 = T.cast(T.cast(scores[t], "bfloat16"), "float32")
                with T.Parallel(HEAD_DIM) as d:
                    T.buffer_store(
                        acc,
                        acc[d] + p_bf16 * T.cast(k_ub[d], "float32"),
                        d,
                    )


@tilelang.jit(out_idx=[-2, -1])
def _build_attention(
    rows: int,
    heads: int,
    ori_width: int,
    cmp_width: int,
    has_cmp: bool,
    softmax_scale: float,
):
    programs = rows * heads
    total_width = ori_width + (cmp_width if has_cmp else 0)
    ori_tiles = (ori_width + TILE_N - 1) // TILE_N
    cmp_tiles = (cmp_width + TILE_N - 1) // TILE_N if has_cmp else 0

    @T.prim_func
    def row_head_attention(
        q: T.Tensor((rows, heads, HEAD_DIM), "bfloat16"),
        kv: T.Tensor((rows, total_width, HEAD_DIM), "bfloat16"),
        ori_lengths: T.Tensor((rows, 1), "int32"),
        cmp_lengths: T.Tensor((rows, 1), "int32"),
        sinks: T.Tensor((heads,), "float32"),
        out: T.Tensor((rows, heads, HEAD_DIM), "bfloat16"),
        lse: T.Tensor((1, rows, heads), "float32"),
    ):
        with T.Kernel(programs) as pid:
            row = pid // heads
            head = pid % heads

            q_ub = T.alloc_shared((HEAD_DIM,), "bfloat16")
            k_ub = T.alloc_shared((HEAD_DIM,), "bfloat16")
            product = T.alloc_shared((HEAD_DIM,), "float32")
            acc = T.alloc_shared((HEAD_DIM,), "float32")
            out_ub = T.alloc_shared((HEAD_DIM,), "bfloat16")
            scores = T.alloc_shared((TILE_N,), "float32")
            dot = T.alloc_shared((1,), "float32")
            tile_max = T.alloc_shared((1,), "float32")
            tile_sum = T.alloc_shared((1,), "float32")
            m_state = T.alloc_shared((1,), "float32")
            l_state = T.alloc_shared((1,), "float32")
            alpha = T.alloc_shared((1,), "float32")
            length = T.alloc_shared((1,), "int32")
            lse_ub = T.alloc_shared((1,), "float32")

            T.copy(q[row, head, :], q_ub)
            T.copy(sinks[head], m_state[0])
            with T.SimtVF(threads=128):
                l_state[0] = 1.0
                for d in T.Parallel(HEAD_DIM):
                    acc[d] = 0.0

            side_args = dict(
                kv=kv,
                row=row,
                q_ub=q_ub,
                k_ub=k_ub,
                product=product,
                acc=acc,
                scores=scores,
                dot=dot,
                tile_max=tile_max,
                tile_sum=tile_sum,
                m_state=m_state,
                l_state=l_state,
                alpha=alpha,
                length=length,
                softmax_scale=softmax_scale,
            )
            _emit_attention_side(
                lengths=ori_lengths,
                base=0,
                tile_count=ori_tiles,
                **side_args,
            )
            if has_cmp:
                _emit_attention_side(
                    lengths=cmp_lengths,
                    base=ori_width,
                    tile_count=cmp_tiles,
                    **side_args,
                )

            with T.SimtVF(threads=128):
                lse_ub[0] = m_state[0] + T.log(l_state[0])
                for d in T.Parallel(HEAD_DIM):
                    out_ub[d] = T.cast(acc[d] / l_state[0], "bfloat16")
            T.copy(out_ub, out[row, head, :])
            T.copy(lse_ub, lse[0, row, head : head + 1])

    return row_head_attention


def _validate_common(q, ori_kv, ori_indices, ori_table, cu, sinks, metadata):
    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    if q.dtype != torch.bfloat16 or q.dim() != 3 or q.shape[-1] != HEAD_DIM:
        raise ValueError("q must be BF16 [T,H,512]")
    if ori_kv is None or ori_indices is None or ori_table is None:
        raise ValueError("ORI KV, indices and block table are required")
    if cu is None or cu.dtype != torch.int32 or cu.dim() != 1:
        raise ValueError("cu_seqlens_q must be int32 [B+1]")
    if sinks is None or sinks.dtype != torch.float32 or sinks.shape != (q.shape[1],):
        raise ValueError("sinks must be FP32 [H]")
    if (
        metadata is None
        or metadata.dtype != torch.int32
        or metadata.dim() != 1
        or metadata.numel() != METADATA_SIZE
    ):
        raise ValueError("metadata must be int32 [1024]; its FD fields are not consumed")


def _run_side_gather(
    *,
    side,
    kv,
    indices,
    lengths,
    cu,
    table,
    workspace,
    padded_width,
    total_width,
    col_offset,
):
    rows, _, index_width = indices.shape
    pages, page_size, _, row_bytes = kv.shape
    expected_bytes = ORI_ROW_BYTES if side == "ori" else CMP_ROW_BYTES
    if kv.dtype != torch.uint8 or row_bytes != expected_bytes:
        raise ValueError(f"{side}_kv must be uint8 [...,{expected_bytes}]")
    if indices.dtype != torch.int32 or indices.shape[1] != 1:
        raise ValueError(f"{side}_sparse_indices must be int32 [T,1,K]")
    if lengths.dtype != torch.int32 or tuple(lengths.shape) != (rows, 1):
        raise ValueError(f"{side}_topk_length must be int32 [T,1]")
    if table.dtype != torch.int32 or table.dim() != 2:
        raise ValueError(f"{side}_block_table must be int32 [B,W]")

    key = _gather_key(
        rows,
        index_width,
        padded_width,
        total_width,
        col_offset,
        table.shape[0],
        table.shape[1],
        page_size,
        pages,
        side,
    )
    with _LOCK:
        fn = _GATHER_KERNELS.get(key)
        if fn is None:
            fn = _build_gather(
                rows,
                index_width,
                padded_width,
                total_width,
                col_offset,
                table.shape[0],
                table.shape[1],
                page_size,
                pages,
                side,
            )
            _GATHER_KERNELS[key] = fn
    fn(kv, indices, lengths, cu, table, workspace)


def mixed_quant_sparse_flash_mla_tilelang(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    quant_mode=1,
    softmax_scale=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
    out=None,
    lse=None,
):
    """DS41-compatible entry for the supported explicit-prefix path.

    seqused_q/seqused_ori_kv/seqused_cmp_kv are accepted because the DS41
    Python wrapper validates their shapes but does not pass them to device.
    Other torch-schema/mask options are not silently ignored; unsupported
    keywords fail at the Python call boundary.
    """
    import torch

    del seqused_q, seqused_ori_kv, seqused_cmp_kv

    if int(quant_mode) != 1:
        raise ValueError("only quant_mode=1 is supported")
    if str(layout_q).upper() != "TND" or str(layout_kv).upper() != "PA_BBND":
        raise ValueError("only TND / PA_BBND are supported")
    _validate_common(
        q,
        ori_kv,
        ori_sparse_indices,
        ori_block_table,
        cu_seqlens_q,
        sinks,
        metadata,
    )

    rows, heads, dim = q.shape
    ori_width = int(ori_sparse_indices.shape[2])
    if ori_width <= 0:
        raise ValueError("ORI index width must be positive")
    has_cmp = cmp_kv is not None
    if has_cmp:
        if cmp_sparse_indices is None or cmp_block_table is None:
            raise ValueError("CMP KV, indices and table must be supplied together")
        cmp_width = int(cmp_sparse_indices.shape[2])
        if cmp_width <= 0:
            raise ValueError("CMP index width must be positive")
    else:
        if cmp_sparse_indices is not None or cmp_block_table is not None:
            raise ValueError("partial CMP inputs are not supported")
        cmp_width = 1

    if ori_topk_length is None:
        ori_lengths = torch.full(
            (rows, 1), ori_width, dtype=torch.int32, device=q.device
        )
    else:
        ori_lengths = ori_topk_length
    if has_cmp:
        if cmp_topk_length is None:
            cmp_lengths = torch.full(
                (rows, 1), cmp_width, dtype=torch.int32, device=q.device
            )
        else:
            cmp_lengths = cmp_topk_length
    else:
        cmp_lengths = torch.zeros((rows, 1), dtype=torch.int32, device=q.device)

    scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else 1.0 / math.sqrt(HEAD_DIM)
    )
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")

    ori_padded = ((ori_width + TILE_N - 1) // TILE_N) * TILE_N
    cmp_padded = (
        ((cmp_width + TILE_N - 1) // TILE_N) * TILE_N if has_cmp else 0
    )
    total_width = ori_padded + cmp_padded
    # Every workspace column is written by the gather kernel, including all
    # padding columns, so no host-side zero initialization is required.
    workspace = torch.empty(
        (rows, total_width, HEAD_DIM), dtype=torch.bfloat16, device=q.device
    )
    _run_side_gather(
        side="ori",
        kv=ori_kv,
        indices=ori_sparse_indices,
        lengths=ori_lengths,
        cu=cu_seqlens_q,
        table=ori_block_table,
        workspace=workspace,
        padded_width=ori_padded,
        total_width=total_width,
        col_offset=0,
    )
    if has_cmp:
        _run_side_gather(
            side="cmp",
            kv=cmp_kv,
            indices=cmp_sparse_indices,
            lengths=cmp_lengths,
            cu=cu_seqlens_q,
            table=cmp_block_table,
            workspace=workspace,
            padded_width=cmp_padded,
            total_width=total_width,
            col_offset=ori_padded,
        )

    key = _attention_key(
        rows, heads, ori_padded, cmp_padded, has_cmp, scale
    )
    with _LOCK:
        fn = _ATTENTION_KERNELS.get(key)
        if fn is None:
            fn = _build_attention(
                rows, heads, ori_padded, cmp_padded, has_cmp, scale
            )
            _ATTENTION_KERNELS[key] = fn
    actual_out, actual_lse = fn(
        q,
        workspace,
        ori_lengths,
        cmp_lengths,
        sinks,
    )

    if out is None:
        result_out = actual_out
    else:
        if (
            not isinstance(out, torch.Tensor)
            or out.shape != q.shape
            or out.dtype != torch.bfloat16
        ):
            raise ValueError("out must be BF16 and have the same shape as q")
        out.copy_(actual_out)
        result_out = out

    if not return_softmax_lse:
        if lse is not None and lse.numel() != 0:
            raise ValueError("lse must be empty when return_softmax_lse=False")
        return result_out, torch.empty((0,), dtype=torch.float32, device=q.device)

    if lse is None:
        result_lse = actual_lse
    else:
        expected_lse_shape = (1, rows, heads)
        if (
            not isinstance(lse, torch.Tensor)
            or tuple(lse.shape) != expected_lse_shape
            or lse.dtype != torch.float32
        ):
            raise ValueError("lse must be FP32 [1,T,H]")
        lse.copy_(actual_lse)
        result_lse = lse
    return result_out, result_lse


__all__ = ["mixed_quant_sparse_flash_mla_tilelang"]
