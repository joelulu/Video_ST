#!/usr/bin/env python3
"""Patch AISBench third_party vbench for numpy 2.x, timm 1.x, and transformers 5.x compatibility."""
from pathlib import Path

vbench_root = Path("/data/mllm_test/joe/eval_vbench/AISBench/ais_bench/third_party/vbench")

for rel in [
    "third_party/umt/datasets/kinetics.py",
    "third_party/umt/datasets/kinetics_sparse.py",
]:
    p = vbench_root / rel
    text = p.read_text(encoding="utf-8")
    old = "from numpy.lib.function_base import disp"
    new = (
        "try:\n"
        "    from numpy.lib.function_base import disp\n"
        "except ImportError:\n"
        "    disp = None"
    )
    if old in text and "disp = None" not in text:
        p.write_text(text.replace(old, new, 1), encoding="utf-8")
        print("Patched", rel)

mf = vbench_root / "third_party/umt/models/modeling_finetune.py"
mf_text = mf.read_text(encoding="utf-8")
old_mf = "    kwargs.pop('pretrained_cfg_overlay', None) # added by Ziqi to accommodate timm=0.9.12"
if old_mf in mf_text and "kwargs.pop('cache_dir', None)" not in mf_text:
    mf.write_text(mf_text.replace(old_mf, old_mf + "\n    kwargs.pop('cache_dir', None)", 1), encoding="utf-8")
    print("Patched modeling_finetune.py")

med = vbench_root / "third_party/tag2Text/med.py"
med_text = med.read_text(encoding="utf-8")
start_marker = "from transformers.modeling_utils import PreTrainedModel"
end_marker = "from transformers.utils import logging"
s_idx = med_text.find(start_marker)
e_idx = med_text.find(end_marker)
if s_idx != -1 and e_idx != -1 and "GenerationMixin" not in med_text[:e_idx]:
    replacement = (
        "from transformers.modeling_utils import PreTrainedModel\n"
        "try:\n"
        "    from transformers.generation import GenerationMixin\n"
        "except ImportError:\n"
        "    class GenerationMixin: pass\n"
        "try:\n"
        "    from transformers.pytorch_utils import apply_chunking_to_forward\n"
        "except ImportError:\n"
        "    from transformers.modeling_utils import apply_chunking_to_forward\n"
        "try:\n"
        "    from transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer\n"
        "except ImportError:\n"
        "    def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):\n"
        "        mask = torch.ones(n_heads, head_size)\n"
        "        heads = set(heads) - already_pruned_heads\n"
        "        for head in heads:\n"
        "            head = head - sum(1 if h < head else 0 for h in already_pruned_heads)\n"
        "            mask[head] = 0\n"
        "        mask = mask.view(-1).contiguous().eq(1)\n"
        "        index = torch.arange(len(mask))[mask].long()\n"
        "        return heads, index\n"
        "    def prune_linear_layer(layer, index, dim=0):\n"
        "        index = index.to(layer.weight.device)\n"
        "        W = layer.weight.index_select(dim, index).clone().detach()\n"
        "        new_size = list(layer.weight.size())\n"
        "        new_size[dim] = len(index)\n"
        "        new_layer = nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)\n"
        "        new_layer.weight.requires_grad = False\n"
        "        new_layer.weight.copy_(W.contiguous())\n"
        "        new_layer.weight.requires_grad = True\n"
        "        if layer.bias is not None:\n"
        "            b = layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()\n"
        "            new_layer.bias.requires_grad = False\n"
        "            new_layer.bias.copy_(b.contiguous())\n"
        "            new_layer.bias.requires_grad = True\n"
        "        return new_layer\n"
    )
    med_text = med_text[:s_idx] + replacement + med_text[e_idx:]

anchor = '    _keys_to_ignore_on_load_missing = [r"position_ids"]'
if anchor in med_text and "def invert_attention_mask" not in med_text:
    methods = (
        anchor
        + "\n    all_tied_weights_keys = {}\n\n"
        "    def invert_attention_mask(self, encoder_attention_mask: torch.Tensor) -> torch.Tensor:\n"
        "        if encoder_attention_mask.dim() == 3:\n"
        "            encoder_extended_attention_mask = encoder_attention_mask[:, None, :, :]\n"
        "        elif encoder_attention_mask.dim() == 2:\n"
        "            encoder_extended_attention_mask = encoder_attention_mask[:, None, None, :]\n"
        "        else:\n"
        "            raise ValueError(f'Wrong shape for encoder_attention_mask: {encoder_attention_mask.shape}')\n"
        "        encoder_extended_attention_mask = encoder_extended_attention_mask.to(dtype=self.dtype)\n"
        "        return (1.0 - encoder_extended_attention_mask) * torch.finfo(self.dtype).min\n\n"
        "    def get_extended_attention_mask(self, attention_mask: torch.Tensor, input_shape, device=None) -> torch.Tensor:\n"
        "        if attention_mask.dim() == 3:\n"
        "            extended_attention_mask = attention_mask[:, None, :, :]\n"
        "        elif attention_mask.dim() == 2:\n"
        "            if getattr(self.config, 'is_decoder', False):\n"
        "                bs, seq_len = input_shape\n"
        "                seq_ids = torch.arange(seq_len, device=attention_mask.device)\n"
        "                causal_mask = seq_ids[None, None, :].repeat(bs, seq_len, 1) <= seq_ids[None, :, None]\n"
        "                causal_mask = causal_mask.to(attention_mask.dtype)\n"
        "                extended_attention_mask = causal_mask[:, None, :, :] * attention_mask[:, None, None, :]\n"
        "            else:\n"
        "                extended_attention_mask = attention_mask[:, None, None, :]\n"
        "        else:\n"
        "            raise ValueError(f'Wrong shape for attention_mask: {attention_mask.shape}')\n"
        "        extended_attention_mask = extended_attention_mask.to(dtype=self.dtype)\n"
        "        return (1.0 - extended_attention_mask) * torch.finfo(self.dtype).min\n\n"
        "    def get_head_mask(self, head_mask, num_hidden_layers: int, is_attention_chunked: bool = False):\n"
        "        if head_mask is not None:\n"
        "            if head_mask.dim() == 1:\n"
        "                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(num_hidden_layers, -1, -1, -1, -1)\n"
        "            elif head_mask.dim() == 2:\n"
        "                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)\n"
        "            if is_attention_chunked:\n"
        "                head_mask = head_mask.unsqueeze(-1)\n"
        "            return head_mask.to(dtype=self.dtype)\n"
        "        return [None] * num_hidden_layers"
    )
    med_text = med_text.replace(anchor, methods, 1)

if "class BertLMHeadModel(BertPreTrainedModel):" in med_text:
    med_text = med_text.replace(
        "class BertLMHeadModel(BertPreTrainedModel):",
        "class BertLMHeadModel(BertPreTrainedModel, GenerationMixin):",
        1,
    )
med.write_text(med_text, encoding="utf-8")

tag2text = vbench_root / "third_party/tag2Text/tag2text.py"
t_text = tag2text.read_text(encoding="utf-8")
old_t = "    tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]"
new_t = "    tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0] if hasattr(tokenizer, 'additional_special_tokens_ids') else tokenizer.convert_tokens_to_ids('[ENC]')"
if old_t in t_text and "convert_tokens_to_ids" not in t_text:
    tag2text.write_text(t_text.replace(old_t, new_t, 1), encoding="utf-8")
    print("Patched tag2Text/tag2text.py")
