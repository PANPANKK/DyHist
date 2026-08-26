from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SourceFusionConfig:
    source_mode: str
    pre_weight: float
    global_residual_weight: float
    layer_norm: bool


def apply_source_fusion(local_emb, global_emb, cfg: SourceFusionConfig, source_gate_layer=None):
    gate = None
    if cfg.source_mode == "decoder-fixed":
        return local_emb, global_emb, cfg.pre_weight, gate
    if cfg.source_mode == "local-only":
        fused = local_emb
    elif cfg.source_mode == "global-only":
        fused = global_emb
    elif cfg.source_mode == "fixed":
        fused = cfg.pre_weight * local_emb + (1.0 - cfg.pre_weight) * global_emb
    elif cfg.source_mode == "global-residual":
        fused = local_emb + max(0.0, cfg.global_residual_weight) * global_emb
    elif cfg.source_mode == "global-residual-gate":
        gate = torch.sigmoid(source_gate_layer(torch.cat([local_emb, global_emb], dim=1)))
        gate = max(0.0, cfg.global_residual_weight) * gate
        fused = local_emb + gate * global_emb
    elif cfg.source_mode in ("source-gate", "global-delta"):
        gate = torch.sigmoid(source_gate_layer(torch.cat([local_emb, global_emb], dim=1)))
        if cfg.source_mode == "global-delta":
            fused = global_emb + gate * (local_emb - global_emb)
        else:
            fused = gate * local_emb + (1.0 - gate) * global_emb
    else:
        raise ValueError("Unknown source_mode: {}".format(cfg.source_mode))
    fused = F.normalize(fused) if cfg.layer_norm else fused
    return fused, fused, 1.0, gate
