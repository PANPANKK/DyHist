import math
from dataclasses import dataclass

import torch


@dataclass
class HistoryPriorConfig:
    num_ents: int
    num_rels: int
    history_mask_alpha: float
    history_mask_mode: str
    history_mask_decay: float
    history_mask_apply: str
    history_alpha_mode: str
    history_dynamic_window: int
    history_dynamic_trend_weight: float
    history_rel_validity_scale: float
    history_prior_power: float
    history_logit_bias_cap: float
    history_prior_topk: int
    history_surge_recent_only: bool


def build_history_mask_prob(triples, g_list, cfg: HistoryPriorConfig, history_rel_trend=None, history_rel_mix=None, history_rel_decay=None):
    if cfg.history_mask_alpha <= 0 or not g_list:
        return None
    device = triples.device
    hist_weight = torch.zeros(triples.shape[0], cfg.num_ents, device=device)
    if cfg.history_mask_mode in ("dynamic-frequency", "dynamic-frequency-rel", "dynamic-mix-rel", "temporal-validity-rel", "temporal-validity-mix"):
        recent_count = torch.zeros_like(hist_weight)
        long_count = torch.zeros_like(hist_weight)
        decay_count = torch.zeros_like(hist_weight)
        recent_window = min(cfg.history_dynamic_window, len(g_list))
        long_window = max(1, len(g_list) - recent_window)
    q_s = triples[:, 0]
    q_r = triples[:, 1]
    for graph_idx, graph in enumerate(g_list):
        src, dst = graph.edges(order="eid")
        src = src.to(device)
        dst = dst.to(device)
        rel = graph.edata["type"].to(device)
        lag = max(1, len(g_list) - graph_idx)
        graph_weight = 1.0
        for row in range(triples.shape[0]):
            hit = (src == q_s[row]) & (rel == q_r[row])
            if not torch.any(hit):
                continue
            if cfg.history_mask_mode in ("decay-log-count", "dynamic-frequency", "dynamic-frequency-rel", "dynamic-mix-rel"):
                graph_weight = math.exp(-cfg.history_mask_decay * lag)
            elif cfg.history_mask_mode in ("temporal-validity-rel", "temporal-validity-mix"):
                rel_id = int(q_r[row].item())
                rel_id = max(0, min(cfg.num_rels * 2 - 1, rel_id))
                decay_delta = torch.tanh(history_rel_decay.weight[rel_id]).squeeze()
                rel_decay = max(1e-4, cfg.history_mask_decay * (1.0 + cfg.history_rel_validity_scale * float(decay_delta.item())))
                graph_weight = math.exp(-rel_decay * lag)
            if cfg.history_mask_mode == "binary":
                hist_weight[row, dst[hit]] = 1.0
            elif cfg.history_mask_mode in ("count", "log-count", "decay-log-count"):
                hit_dst = dst[hit]
                inc = torch.full((hit_dst.shape[0],), graph_weight, device=device, dtype=hist_weight.dtype)
                hist_weight[row].index_add_(0, hit_dst, inc)
            elif cfg.history_mask_mode in ("dynamic-frequency", "dynamic-frequency-rel", "dynamic-mix-rel", "temporal-validity-rel", "temporal-validity-mix"):
                hit_dst = dst[hit]
                inc = torch.full((hit_dst.shape[0],), graph_weight, device=device, dtype=hist_weight.dtype)
                decay_count[row].index_add_(0, hit_dst, inc)
                one = torch.ones(hit_dst.shape[0], device=device, dtype=hist_weight.dtype)
                if lag <= recent_window:
                    recent_count[row].index_add_(0, hit_dst, one)
                else:
                    long_count[row].index_add_(0, hit_dst, one)
            else:
                raise ValueError("Unknown history_mask_mode: {}".format(cfg.history_mask_mode))
    if cfg.history_mask_mode in ("log-count", "decay-log-count"):
        hist_weight = torch.log1p(hist_weight)
    elif cfg.history_mask_mode in ("dynamic-frequency", "dynamic-frequency-rel", "dynamic-mix-rel", "temporal-validity-rel", "temporal-validity-mix"):
        recent_rate = recent_count / float(recent_window)
        long_rate = long_count / float(long_window)
        trend = torch.relu(recent_rate - long_rate)
        if cfg.history_surge_recent_only:
            trend = trend * (recent_count > 0).to(trend.dtype)
        if cfg.history_mask_mode == "dynamic-frequency-rel":
            rel = triples[:, 1].clamp_min(0).clamp_max(cfg.num_rels * 2 - 1)
            rel_trend_scale = 2.0 * torch.sigmoid(history_rel_trend(rel))
            hist_weight = torch.log1p(decay_count) + cfg.history_dynamic_trend_weight * rel_trend_scale * trend
        elif cfg.history_mask_mode == "temporal-validity-rel":
            rel = triples[:, 1].clamp_min(0).clamp_max(cfg.num_rels * 2 - 1)
            rel_trend_scale = 2.0 * torch.sigmoid(history_rel_trend(rel))
            hist_weight = torch.log1p(decay_count) + cfg.history_dynamic_trend_weight * rel_trend_scale * trend
        elif cfg.history_mask_mode == "temporal-validity-mix":
            rel = triples[:, 1].clamp_min(0).clamp_max(cfg.num_rels * 2 - 1)
            stable = torch.log1p(decay_count)
            surge = cfg.history_dynamic_trend_weight * (2.0 * torch.sigmoid(history_rel_trend(rel))) * trend
            mix = torch.sigmoid(history_rel_mix(rel))
            hist_weight = mix * stable + (1.0 - mix) * surge
        elif cfg.history_mask_mode == "dynamic-mix-rel":
            rel = triples[:, 1].clamp_min(0).clamp_max(cfg.num_rels * 2 - 1)
            stable = torch.log1p(decay_count)
            surge = cfg.history_dynamic_trend_weight * trend
            stable = stable / stable.sum(dim=1, keepdim=True).clamp_min(1e-12)
            surge = surge / surge.sum(dim=1, keepdim=True).clamp_min(1e-12)
            mix = torch.sigmoid(history_rel_mix(rel))
            hist_weight = mix * stable + (1.0 - mix) * surge
        else:
            hist_weight = torch.log1p(decay_count) + cfg.history_dynamic_trend_weight * trend
    if cfg.history_prior_topk > 0:
        k = min(cfg.history_prior_topk, hist_weight.shape[1])
        _, top_idx = torch.topk(hist_weight, k=k, dim=1)
        mask = torch.zeros_like(hist_weight)
        mask.scatter_(1, top_idx, 1.0)
        hist_weight = hist_weight * mask
    denom = hist_weight.sum(dim=1, keepdim=True)
    valid = denom.squeeze(1) > 0
    if not torch.any(valid):
        return None
    prob = hist_weight / denom.clamp_min(1e-12)
    return prob, valid


def calibrate_history_prob(hist_prob, cfg: HistoryPriorConfig):
    if abs(cfg.history_prior_power - 1.0) < 1e-6:
        return hist_prob
    calibrated = hist_prob.clamp_min(0.0).pow(cfg.history_prior_power)
    return calibrated / calibrated.sum(dim=1, keepdim=True).clamp_min(1e-12)


def history_prior_strength(triples, cfg: HistoryPriorConfig, history_rel_strength=None, for_prob=True):
    base = max(0.0, float(cfg.history_mask_alpha))
    if cfg.history_alpha_mode == "fixed":
        strength = torch.full((triples.shape[0], 1), base, device=triples.device, dtype=torch.float32)
    elif cfg.history_alpha_mode == "relation":
        rel = triples[:, 1].clamp_min(0).clamp_max(cfg.num_rels * 2 - 1)
        strength = base * 2.0 * torch.sigmoid(history_rel_strength(rel))
    else:
        raise ValueError("Unknown history_alpha_mode: {}".format(cfg.history_alpha_mode))
    if for_prob:
        strength = strength.clamp(0.0, 1.0)
    return strength


def mix_history_mask_scores(score_prob, triples, g_list, cfg: HistoryPriorConfig, history_rel_strength=None, history_rel_trend=None, history_rel_mix=None, history_rel_decay=None):
    hist = build_history_mask_prob(triples, g_list, cfg, history_rel_trend=history_rel_trend, history_rel_mix=history_rel_mix, history_rel_decay=history_rel_decay)
    if hist is None:
        return score_prob
    hist_prob, valid = hist
    hist_prob = calibrate_history_prob(hist_prob, cfg)
    alpha = history_prior_strength(triples, cfg, history_rel_strength=history_rel_strength, for_prob=True)
    mixed = score_prob.clone()
    mixed[valid] = (1.0 - alpha[valid]) * score_prob[valid] + alpha[valid] * hist_prob[valid]
    return mixed.clamp_min(1e-12)


def apply_history_mask_logits(logits, triples, g_list, cfg: HistoryPriorConfig, history_rel_strength=None, history_rel_trend=None, history_rel_mix=None, history_rel_decay=None):
    hist = build_history_mask_prob(triples, g_list, cfg, history_rel_trend=history_rel_trend, history_rel_mix=history_rel_mix, history_rel_decay=history_rel_decay)
    if hist is None:
        return logits
    hist_prob, valid = hist
    hist_prob = calibrate_history_prob(hist_prob, cfg)
    beta = history_prior_strength(triples, cfg, history_rel_strength=history_rel_strength, for_prob=False)
    bias = torch.log1p(hist_prob * float(cfg.num_ents))
    if cfg.history_logit_bias_cap > 0:
        bias = bias.clamp(max=cfg.history_logit_bias_cap)
    out = logits.clone()
    out[valid] = logits[valid] + beta[valid] * bias[valid]
    return out


def apply_history_mask_logits_conf(logits, triples, g_list, cfg: HistoryPriorConfig, history_rel_strength=None, history_rel_trend=None, history_rel_mix=None, history_rel_decay=None):
    hist = build_history_mask_prob(triples, g_list, cfg, history_rel_trend=history_rel_trend, history_rel_mix=history_rel_mix, history_rel_decay=history_rel_decay)
    if hist is None:
        return logits
    hist_prob, valid = hist
    hist_prob = calibrate_history_prob(hist_prob, cfg)
    beta = history_prior_strength(triples, cfg, history_rel_strength=history_rel_strength, for_prob=False)
    bias = torch.log1p(hist_prob * float(cfg.num_ents))
    if cfg.history_logit_bias_cap > 0:
        bias = bias.clamp(max=cfg.history_logit_bias_cap)
    decoder_conf = torch.softmax(logits, dim=1).max(dim=1, keepdim=True).values
    uncertainty = 1.0 - decoder_conf
    out = logits.clone()
    out[valid] = logits[valid] + (beta[valid] * uncertainty[valid]) * bias[valid]
    return out


def score_with_history_prior(logits, triples, g_list, cfg: HistoryPriorConfig, history_rel_strength=None, history_rel_trend=None, history_rel_mix=None, history_rel_decay=None):
    if cfg.history_mask_apply == "logit":
        logits = apply_history_mask_logits(
            logits, triples, g_list, cfg,
            history_rel_strength=history_rel_strength,
            history_rel_trend=history_rel_trend,
            history_rel_mix=history_rel_mix,
            history_rel_decay=history_rel_decay,
        )
        return torch.softmax(logits, dim=1)
    if cfg.history_mask_apply == "logit-conf":
        logits = apply_history_mask_logits_conf(
            logits, triples, g_list, cfg,
            history_rel_strength=history_rel_strength,
            history_rel_trend=history_rel_trend,
            history_rel_mix=history_rel_mix,
            history_rel_decay=history_rel_decay,
        )
        return torch.softmax(logits, dim=1)
    if cfg.history_mask_apply == "prob":
        prob = torch.softmax(logits, dim=1)
        return mix_history_mask_scores(
            prob, triples, g_list, cfg,
            history_rel_strength=history_rel_strength,
            history_rel_trend=history_rel_trend,
            history_rel_mix=history_rel_mix,
            history_rel_decay=history_rel_decay,
        )
    raise ValueError("Unknown history_mask_apply: {}".format(cfg.history_mask_apply))
