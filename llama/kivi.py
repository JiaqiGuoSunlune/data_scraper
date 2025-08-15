import math
from typing import Optional, Dict, Any, Tuple, List

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.cache_utils import Cache
from transformers.utils import is_torchdynamo_compiling, logging
from pickdata import pickdata

logger = logging.get_logger(__name__)

BLOCKSIZE = 32

datatype = "int4" # "int8" or "uint8" or "int4" or "uint4"
inf_datatype = torch.bfloat16

def quant_kernel(data, dim = 0):
    bsz, n_head, qlblock, dhblock = data.shape[0 : 4]
    assert data.dtype == inf_datatype and (data.shape[-2], data.shape[-1]) == (32, 32), f"data.shape: {data.shape}"
    bit = 8 if datatype == "int8" or datatype == "uint8" else 4
    sign = True if datatype == "int8" or datatype == "int4" else False
    data = data.float()
    if dim == 0:
        dim = -2
    elif dim == 1:
        dim = -1
    data_max = torch.max(data, dim = dim, keepdim = True)[0]
    data_min = torch.min(data, dim = dim, keepdim = True)[0]
    scale = (data_max - data_min) / (2 ** bit - 1)
    bias = (data_min 
            if datatype == "uint8" or datatype == "uint4" 
            else data_min + scale * (2 ** (bit - 1)))
    assert torch.allclose(scale * (2 ** bit - 1) + data_min, data_max, rtol=1e-2, atol=1e-2), f"scale: {scale}, data_max: {data_max}, data_min: {data_min}, scale * (2 ** bit - 1) + data_min: {scale * (2 ** bit - 1) + data_min}, diff: {scale * (2 ** bit - 1) + data_min - data_max}, relative diff: {(scale * (2 ** bit - 1) + data_min - data_max) / data_max}"
    data_quant = (data - bias) / scale
    data_quant = torch.round(data_quant)
    if sign:
        quant_max = 2 ** (bit - 1) - 1
        quant_min = - (2 ** (bit - 1))
    else:
        quant_max = 2 ** bit - 1
        quant_min = 0
    assert torch.max(data_quant) <= quant_max and torch.min(data_quant) >= quant_min, f"max: {torch.max(data_quant)}, min: {torch.min(data_quant)}"
    data_quant = data_quant.to(torch.int8 if sign else torch.uint8)
    assert data_quant.shape == (bsz, n_head, qlblock, dhblock, 32, 32), f"data_quant.shape: {data_quant.shape}"
    if bit == 4:
        # data_quant = ((data_quant[:, 1::2] & 0xf) << 4) | (data_quant[:, ::2] & 0xf) # change
        data_quant = ((data_quant[:, :, :, :, :, 1::2] & 0xf) << 4) | (data_quant[:, :, :, :, :, ::2] & 0xf)
    data_quant = data_quant.contiguous().view(bsz, n_head, qlblock, dhblock, -1)
    data_quant = data_quant.view(torch.uint8).reshape(bsz, n_head, qlblock, dhblock, -1)
    assert data_quant.shape == (bsz, n_head, qlblock, dhblock, 32 * 32 // (8 // bit)), f"data_quant.shape: {data_quant.shape}"
    bias = bias.to(inf_datatype)
    scale = scale.to(inf_datatype)
    scale = scale.view(torch.uint8).reshape(bsz, n_head, qlblock, dhblock, 64)
    bias = bias.view(torch.uint8).reshape(bsz, n_head, qlblock, dhblock, 64)
    result = torch.cat([scale, bias, data_quant], dim=-1)
    assert result.shape == (bsz, n_head, qlblock, dhblock, 32 * 2 + 32 * 2 + 1024 // (8 // bit)), f"result.shape: {result.shape}"
    return result

def k_dequant_kernel(k_quant):
    bit = 8 if datatype == "int8" or datatype == "uint8" else 4
    sign = True if datatype == "int8" or datatype == "int4" else False
    assert k_quant.shape[-1] == 1024 // (8 // bit) + 32 * 2 + 32 * 2 and k_quant.dtype == torch.uint8, f"k_quant.shape: {k_quant.shape}, k_quant.dtype: {k_quant.dtype}"
    k_scale = k_quant[:, :, :, :, 0 : 32*2].contiguous().view(inf_datatype)
    k_mn = k_quant[:, :, :, :, 32*2 : 32*4].contiguous().view(inf_datatype)
    k_uint = k_quant[:, :, :, :, 32*4 : 32*4 + 1024 // (8 // bit)].contiguous()
    bsz, n_head, qlblock, dhblock, _ = k_quant.shape
    if bit == 4:
        k_uint_odd = k_uint & 0xf # change
        k_uint_even = (k_uint >> 4) & 0xf # change
        k_uint = torch.stack([k_uint_odd, k_uint_even], dim=-1).reshape(bsz, n_head, qlblock, dhblock, 32, 32)
    else:
        k_uint = k_uint.reshape(bsz, n_head, qlblock, dhblock, 32, 32)
    if datatype == "int8":
        k_qdata = k_uint.view(torch.int8)
    elif not sign:
        k_qdata = k_uint.view(torch.uint8)
    else:
        condimask = ((k_uint & 0x08) == 0x08)
        k_qdata = k_uint.view(torch.int8)
        k_qdata[condimask] = k_qdata[condimask] | 0xf0
    k_scale = k_scale.view(inf_datatype).reshape(bsz, n_head, qlblock, dhblock, 1, 32)
    k_mn = k_mn.view(inf_datatype).reshape(bsz, n_head, qlblock, dhblock, 1, 32)
    k = k_scale * k_qdata.to(inf_datatype) + k_mn
    # k.shape: (bsz, n_head, qlblock, dhblock, 32, 32)
    k = k.transpose(-3, -2).contiguous().view(bsz, n_head, qlblock * 32, dhblock * 32)
    return k

def v_dequant_kernel(v_quant):
    bit = 8 if datatype == "int8" or datatype == "uint8" else 4
    sign = True if datatype == "int8" or datatype == "int4" else False
    assert v_quant.shape[-1] == 1024 // (8 // bit) + 32 * 2 + 32 * 2 and v_quant.dtype == torch.uint8, f"v_quant.shape: {v_quant.shape}, v_quant.dtype: {v_quant.dtype}"
    v_scale = v_quant[:, :, :, :, 0 : 32*2].contiguous().view(inf_datatype)
    v_mn = v_quant[:, :, :, :, 32*2 : 32*4].contiguous().view(inf_datatype)
    v_uint = v_quant[:, :, :, :, 32*4 : 32*4 + 1024 // (8 // bit)].contiguous()
    bsz, n_head, qlblock, dhblock, _ = v_quant.shape
    if bit == 4:
        v_uint_odd = (v_uint) & 0xf # change
        v_uint_even = (v_uint >> 4) & 0xf # change
        v_uint = torch.stack([v_uint_odd, v_uint_even], dim=-1).reshape(bsz, n_head, qlblock, dhblock, 32, 32)
    else:
        v_uint = v_uint.reshape(bsz, n_head, qlblock, dhblock, 32, 32)
    if datatype == "int8":
        v_qdata = v_uint.view(torch.int8)
    elif not sign:
        v_qdata = v_uint.view(torch.uint8)
    else:
        condimask = ((v_uint & 0x08) == 0x08)
        v_qdata = v_uint.view(torch.int8)
        v_qdata[condimask] = v_qdata[condimask] | 0xf0
    v_scale = v_scale.view(inf_datatype).reshape(bsz, n_head, qlblock, dhblock, 32, 1)
    v_mn = v_mn.view(inf_datatype).reshape(bsz, n_head, qlblock, dhblock, 32, 1)
    v = v_scale * v_qdata.to(inf_datatype) + v_mn
    # v.shape: (bsz, n_head, qlblock, dhblock, 32, 32)
    v = v.transpose(-3, -2).contiguous().view(bsz, n_head, qlblock * 32, dhblock * 32)
    return v

class KIVICache(Cache):
    def __init__(self, config: PretrainedConfig, layer_num):
        # (bsz, n_head, seqblock_id, dimblock_id, quantsize)
        self.kq = [None for _ in range(layer_num)]
        self.kr = [None for _ in range(layer_num)]
        self.vq = [None for _ in range(layer_num)]
        self.vr = [None for _ in range(layer_num)]

    def quant_rest(self, layer_idx : int):
        # rest: (bsz, n_head, seqlen, d_head)
        if self.kr[layer_idx] is None and self.vr[layer_idx] is None:
            return
        assert self.kr[layer_idx] is not None and self.vr[layer_idx] is not None
        bsz, n_head, rlen, d_head = self.kr[layer_idx].shape
        qlen = rlen - (rlen % 32)
        if qlen > 0:
            qlblock = qlen // 32
            dhblock = d_head // 32
            bit = 8 if datatype == "int8" or datatype == "uint8" else 4
            sign = True if datatype == "int8" or datatype == "int4" else False
            blocklen = 1024 // (8 // bit) + 32 * 2 + 32 * 2
            # new_kq = torch.zeros((bsz, n_head, qlblock, dhblock, blocklen), device = self.kr[layer_idx].device, dtype = torch.uint8)
            k_to_quant = self.kr[layer_idx][:, :, :qlen, :].contiguous()
            k_to_quant = k_to_quant.view(bsz, n_head, qlblock, 32, dhblock, 32).transpose(-3, -2).contiguous().view(bsz, n_head, qlblock, dhblock, 32, 32)
            new_kq = quant_kernel(k_to_quant, dim=0)
            if self.kq[layer_idx] is None:
                self.kq[layer_idx] = new_kq
            else:
                self.kq[layer_idx] = torch.cat([self.kq[layer_idx], new_kq], dim=2)
            # new_vq = torch.zeros((bsz, n_head, qlblock, dhblock, blocklen), device = self.kr[layer_idx].device, dtype = torch.uint8)
            # for bsz_id in range(bsz):
            #     for n_head_id in range(n_head):
            #         for i in range(qlblock):
            #             for j in range(dhblock):
            #                 new_vq[bsz_id, n_head_id, i, j, :] = quant_kernel(self.vr[layer_idx][bsz_id, n_head_id, i*32:(i+1)*32, j*32:(j+1)*32], dim=1)
            v_to_quant = self.vr[layer_idx][:, :, :qlen, :].contiguous()
            v_to_quant = v_to_quant.view(bsz, n_head, qlblock, 32, dhblock, 32).transpose(-3, -2).contiguous().view(bsz, n_head, qlblock, dhblock, 32, 32)
            new_vq = quant_kernel(v_to_quant, dim=1)
            if self.vq[layer_idx] is None:
                self.vq[layer_idx] = new_vq
            else:
                self.vq[layer_idx] = torch.cat([self.vq[layer_idx], new_vq], dim=2)
        rlen = rlen % 32
        if rlen == 0:
            self.kr[layer_idx] = None
            self.vr[layer_idx] = None
        else:
            self.kr[layer_idx] = self.kr[layer_idx][:, :, qlen:, :].contiguous()
            self.vr[layer_idx] = self.vr[layer_idx][:, :, qlen:, :].contiguous()

    def requant(self, layer_idx: int):
        assert self.kq[layer_idx] != None and self.vq[layer_idx] != None
        bsz, n_head, qlblock, dhblock, blocklen = self.kq[layer_idx].shape
        qlen = qlblock * 32
        d_head = dhblock * 32
        kq_requant = k_dequant_kernel(self.kq[layer_idx])
        vq_requant = v_dequant_kernel(self.vq[layer_idx])
        return kq_requant, vq_requant


    def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # update
        if self.kr[layer_idx] is None:
            self.kr[layer_idx] = key_states
        else:
            self.kr[layer_idx] = torch.cat([self.kr[layer_idx], key_states], dim=2)
        if self.vr[layer_idx] is None:
            self.vr[layer_idx] = value_states
        else:
            self.vr[layer_idx] = torch.cat([self.vr[layer_idx], value_states], dim=2)

        # quant
        self.quant_rest(layer_idx=layer_idx)

        # save
        if self.kq[layer_idx] != None:
            pickdata("kv_cache_k_quant_after_update", layer_idx, self.kq[layer_idx])
        if self.vq[layer_idx] != None:
            pickdata("kv_cache_v_quant_after_update", layer_idx, self.vq[layer_idx])
        if self.kr[layer_idx] != None:
            pickdata("kv_cache_k_rest_after_update", layer_idx, self.kr[layer_idx])
        if self.vr[layer_idx] != None:
            pickdata("kv_cache_v_rest_after_update", layer_idx, self.vr[layer_idx])

        # output
        if self.kq[layer_idx] != None:
            key_all, value_all = self.requant(layer_idx=layer_idx)
            if self.kr[layer_idx] is not None:
                key_all = torch.cat([self.kr[layer_idx], key_all], dim=2)
            if self.vr[layer_idx] is not None:
                value_all = torch.cat([self.vr[layer_idx], value_all], dim=2)
        else:
            key_all = self.kr[layer_idx]
            value_all = self.vr[layer_idx]

        return key_all, value_all

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        qlblock = self.kq[layer_idx].shape[2] if self.kq[layer_idx] is not None else 0
        qlen = qlblock * 32
        rlen = self.kr[layer_idx].shape[2] if self.kr[layer_idx] is not None else 0
        return qlen + rlen

    def get_max_cache_shape(self) -> Optional[int]:
        """Returns the maximum sequence length (i.e. max capacity) of the cache object"""
        raise None
        