from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LocalHistoryConfig:
    use_sparse_snapshot_gate: bool
    snapshot_gate_mode: str
    snapshot_gate_temp: float
    snapshot_topk: int
    local_history_mode: str
    local_recent_window: int
    local_medium_window: int
    local_window_fusion_mode: str
    use_relation_validity_gate: bool
    relation_validity_weight: float
    use_fast_slow_disent: bool
    dual_rate_mode: str
    fast_window: int
    local_validity_scale: float
    local_recent_residual_scale: float


@dataclass
class LocalHistoryState:
    last_recent_ctx: torch.Tensor | None = None
    last_medium_ctx: torch.Tensor | None = None
    last_recent_anchor: torch.Tensor | None = None
    last_medium_anchor: torch.Tensor | None = None
    last_window_gate: torch.Tensor | None = None
    last_snapshot_gate: torch.Tensor | None = None
    snapshot_gate_reg: torch.Tensor | None = None
    last_query_recent_weights: torch.Tensor | None = None


def _sparse_snapshot_aggregate(att_embs, snap_scores, cfg: LocalHistoryConfig, state: LocalHistoryState):
    if (not cfg.use_sparse_snapshot_gate) or len(att_embs) <= 1:
        state.last_snapshot_gate = None
        state.snapshot_gate_reg = torch.zeros(1, device=att_embs[0].device)
        return torch.mean(torch.cat(att_embs, dim=0), dim=0)

    scores = torch.stack(snap_scores, dim=0)
    probs = F.softmax(scores / cfg.snapshot_gate_temp, dim=0)
    if cfg.snapshot_gate_mode == "topk":
        k = min(cfg.snapshot_topk, scores.shape[0])
        mask = torch.zeros_like(scores)
        top_idx = torch.topk(scores, k=k).indices
        mask[top_idx] = 1.0
        weights = probs * mask
    else:
        gate = torch.sigmoid((scores - scores.mean()) / cfg.snapshot_gate_temp)
        weights = probs * gate
    weights = weights / weights.sum().clamp_min(1e-8)
    att_stack = torch.cat(att_embs, dim=0)
    state.last_snapshot_gate = weights.detach()
    state.snapshot_gate_reg = (weights * (1.0 - weights)).mean().unsqueeze(0)
    return torch.sum(weights.view(-1, 1, 1) * att_stack, dim=0)


def build_local_history_summary(att_embs, snap_scores, history_embs, cfg: LocalHistoryConfig, local_window_gate, relation_validity_bias=None):
    state = LocalHistoryState()
    if cfg.local_history_mode == "base" or len(att_embs) <= 1:
        if cfg.use_fast_slow_disent and cfg.dual_rate_mode == "disjoint" and len(history_embs) > cfg.fast_window:
            fast_span = min(cfg.fast_window, len(history_embs))
            long_att_embs = att_embs[:-fast_span]
            long_scores = snap_scores[:-fast_span]
            att_ent = _sparse_snapshot_aggregate(long_att_embs, long_scores, cfg, state)
            slow_anchor = history_embs[-fast_span - 1]
        else:
            att_ent = _sparse_snapshot_aggregate(att_embs, snap_scores, cfg, state)
            slow_anchor = history_embs[-1]
        return att_ent, slow_anchor, state

    if cfg.local_history_mode == "transition-gate":
        state_ctx = _sparse_snapshot_aggregate(att_embs, snap_scores, cfg, state)
        slow_anchor = history_embs[-1]
        if len(history_embs) < 2:
            return state_ctx, slow_anchor, state
        diff_seq = []
        for idx in range(1, len(history_embs)):
            diff_seq.append((history_embs[idx] - history_embs[idx - 1]).unsqueeze(0))
        diff_seq = torch.cat(diff_seq, dim=0)
        diff_span = min(cfg.local_recent_window, diff_seq.shape[0])
        diff_ctx = torch.mean(diff_seq[-diff_span:], dim=0)
        gate = torch.sigmoid(local_window_gate(torch.cat([state_ctx, diff_ctx], dim=1)))
        att_ent = state_ctx + gate * diff_ctx
        return att_ent, slow_anchor, state

    recent_k = min(cfg.local_recent_window, len(att_embs))
    recent_att = att_embs[-recent_k:]
    recent_scores = snap_scores[-recent_k:]
    recent_ctx = _sparse_snapshot_aggregate(recent_att, recent_scores, cfg, state)
    recent_anchor = history_embs[-1]
    state.last_recent_ctx = recent_ctx
    state.last_recent_anchor = recent_anchor

    medium_end = len(att_embs) - recent_k
    if medium_end <= 0:
        medium_ctx = recent_ctx
        medium_anchor = recent_anchor
    else:
        medium_k = min(cfg.local_medium_window, medium_end)
        medium_att = att_embs[max(0, medium_end - medium_k):medium_end]
        medium_scores = snap_scores[max(0, medium_end - medium_k):medium_end]
        medium_ctx = _sparse_snapshot_aggregate(medium_att, medium_scores, cfg, state)
        medium_anchor = history_embs[medium_end - 1]
    state.last_medium_ctx = medium_ctx
    state.last_medium_anchor = medium_anchor

    if cfg.local_history_mode == "recent-only":
        state.last_window_gate = None
        return recent_ctx, recent_anchor, state
    if cfg.local_history_mode == "medium-only":
        state.last_window_gate = None
        return medium_ctx, medium_anchor, state

    if cfg.local_history_mode == "validity-gate":
        # History evidence validity: when recent and medium contexts agree,
        # recent evidence is considered more reliable and can be injected into
        # the background state; when they disagree, preserve medium as the
        # backbone and let the downstream delta branch capture the deviation.
        sim = F.cosine_similarity(recent_ctx, medium_ctx, dim=1).unsqueeze(1)
        gate_logits = cfg.local_validity_scale * sim
        if cfg.use_relation_validity_gate and relation_validity_bias is not None:
            gate_logits = gate_logits + cfg.relation_validity_weight * relation_validity_bias.to(gate_logits.device)
        gate = torch.sigmoid(gate_logits)
    elif cfg.local_history_mode == "medium-anchor":
        gate_logits = local_window_gate(torch.cat([recent_ctx, medium_ctx], dim=1))
        if cfg.use_relation_validity_gate and relation_validity_bias is not None:
            gate_logits = gate_logits + cfg.relation_validity_weight * relation_validity_bias.to(gate_logits.device)
        gate = cfg.local_recent_residual_scale * torch.sigmoid(gate_logits)
        att_ent = medium_ctx + gate * (recent_ctx - medium_ctx)
        slow_anchor = medium_anchor
        return att_ent, slow_anchor, state
    else:
        if cfg.local_window_fusion_mode == "mean":
            gate = torch.full_like(recent_ctx, 0.5)
        else:
            gate_logits = local_window_gate(torch.cat([recent_ctx, medium_ctx], dim=1))
            if cfg.use_relation_validity_gate and relation_validity_bias is not None:
                gate_logits = gate_logits + cfg.relation_validity_weight * relation_validity_bias.to(gate_logits.device)
            gate = torch.sigmoid(gate_logits)
    state.last_window_gate = gate
    att_ent = gate * recent_ctx + (1.0 - gate) * medium_ctx
    slow_anchor = 0.5 * (recent_anchor + medium_anchor)
    return att_ent, slow_anchor, state
