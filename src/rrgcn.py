import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# from rgcn.layers import RGCNBlockLayer as RGCNLayer
from rgcn.layers import UnionRGCNLayer, RGCNBlockLayer, RGAT, UnionRGCNLayer2, UnionRGATLayer, CompGCNLayer
from src.model import BaseRGCN
from src.decoder import ConvTransE, ConvTransR
from src.modules import (
    HistoryPriorConfig,
    LocalHistoryConfig,
    LocalHistoryState,
    SourceFusionConfig,
    apply_source_fusion as source_fusion_forward,
    build_local_history_summary,
    apply_history_mask_logits,
    build_history_mask_prob,
    calibrate_history_prob,
    history_prior_strength,
    mix_history_mask_scores,
    score_with_history_prior,
)
from src.modules.local_history import _sparse_snapshot_aggregate
from collections import defaultdict

class MLPLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(MLPLinear, self).__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.act = nn.LeakyReLU(0.2)
        self.reset_parameters()
    
    def reset_parameters(self):
        self.linear1.reset_parameters()
        self.linear2.reset_parameters()

    def forward(self, x):
        x = self.act(F.normalize(self.linear1(x), p=2, dim=1))
        x = self.act(F.normalize(self.linear2(x), p=2, dim=1))

        return x

class RGCNCell(BaseRGCN):
    def build_hidden_layer(self, idx):
        act = F.rrelu
        if idx:
            self.num_basis = 0
        print("activate function: {}".format(act))
        if self.skip_connect:
            sc = False if idx == 0 else True
        else:
            sc = False
        if self.encoder_name == "uvrgcn":
            return UnionRGCNLayer(self.h_dim, self.h_dim, self.num_rels, self.num_bases,
                             activation=act, self_loop=self.self_loop, dropout=self.dropout, skip_connect=sc, rel_emb=self.rel_emb)
        elif self.encoder_name == "kbat":
            return UnionRGATLayer(self.h_dim, self.h_dim, self.num_rels, self.num_bases,
                             activation=act, self_loop=self.self_loop, dropout=self.dropout, skip_connect=sc, rel_emb=self.rel_emb)
        elif self.encoder_name == "compgcn":
            return CompGCNLayer(self.h_dim, self.h_dim, self.num_rels, self.opn, self.num_bases,
                            activation=act, self_loop=self.self_loop, dropout=self.dropout, skip_connect=sc, rel_emb=self.rel_emb)
        else:
            raise NotImplementedError


    def forward(self, g, init_ent_emb, init_rel_emb):
        if self.encoder_name == "uvrgcn" or self.encoder_name == "kbat" or self.encoder_name == "compgcn":
            node_id = g.ndata['id'].squeeze()
            g.ndata['h'] = init_ent_emb[node_id]
            x, r = init_ent_emb, init_rel_emb
            for i, layer in enumerate(self.layers):
                layer(g, [], r[i])
            return g.ndata.pop('h')
        else:
            if self.features is not None:
                print("----------------Feature is not None, Attention ------------")
                g.ndata['id'] = self.features
            node_id = g.ndata['id'].squeeze()
            g.ndata['h'] = init_ent_emb[node_id]
            if self.skip_connect:
                prev_h = []
                for layer in self.layers:
                    prev_h = layer(g, prev_h)
            else:
                for layer in self.layers:
                    layer(g, [])
            return g.ndata.pop('h')


class RGCNCell2(BaseRGCN):
    def build_hidden_layer(self, idx):
        act = F.rrelu
        if idx:
            self.num_basis = 0
        print("activate function: {}".format(act))
        if self.skip_connect:
            sc = False if idx == 0 else True
        else:
            sc = False
        if self.encoder_name == "uvrgcn":
            return UnionRGCNLayer2(self.h_dim, self.h_dim, self.num_rels, self.num_bases,
                             activation=act, dropout=self.dropout, self_loop=self.self_loop, skip_connect=sc, rel_emb=self.rel_emb)
        else:
            raise NotImplementedError


    def forward(self, g, init_ent_emb, init_rel_emb):
        if self.encoder_name == "uvrgcn":
            node_id = g.ndata['id'].squeeze()
            g.ndata['h'] = init_ent_emb[node_id]
            x, r = init_ent_emb, init_rel_emb
            for i, layer in enumerate(self.layers):
                layer(g, [], r[i])
            return g.ndata.pop('h')
        else:
            if self.features is not None:
                print("----------------Feature is not None, Attention ------------")
                g.ndata['id'] = self.features
            node_id = g.ndata['id'].squeeze()
            g.ndata['h'] = init_ent_emb[node_id]
            if self.skip_connect:
                prev_h = []
                for layer in self.layers:
                    prev_h = layer(g, prev_h)
            else:
                for layer in self.layers:
                    layer(g, [])
            return g.ndata.pop('h')




class RecurrentRGCN(nn.Module):
    def __init__(self, decoder_name, encoder_name, num_ents, num_rels, num_static_rels, num_words, h_dim, opn, sequence_len, num_bases=-1, num_basis=-1,
                 num_hidden_layers=1, dropout=0, self_loop=False, skip_connect=False, layer_norm=False, input_dropout=0, 
                 hidden_dropout=0, feat_dropout=0, aggregation='cat', weight=1,pre_weight=0.7, discount=0, angle=0, use_static=False, pre_type = 'short', 
                 use_cl= False, temperature=0.007, cl_mode="contrastive", cl_temporal_span=2, entity_prediction=False, relation_prediction=False, use_cuda=False,
                 gpu = 0, analysis=False, variant="base", use_fast_slow_disent=False, fast_window=2,
                 disent_weight=0.0, use_rel_hyper=False, rel_hyper_temp=1.0, gate_placement="fusion", gate_temp=1.0,
                 gate_sparse_weight=0.0, gate_mid_weight=0.0, use_sparse_snapshot_gate=False,
                 snapshot_gate_mode="soft", snapshot_gate_temp=1.0, snapshot_topk=3,
                 snapshot_sparse_weight=0.0, dual_rate_mode="full", source_mode="decoder-fixed",
                 decoder_head_mode="fixed", decoder_bank_mode="local-only", decoder_residual_scale=0.25,
                 global_mode="none", global_decay_alpha=0.3, global_mix_weight=1.0,
                 global_residual_weight=0.15, freq_decomp_mode="none", freq_cutoff=1,
                 freq_mask_temp=1.0, freq_reg_weight=0.0, freq_init_scale=3.0,
                 freq_dropout=0.1, freq_mid_ratio=0.35, freq_high_ratio=0.75,
                 fast_branch_mode="mean", fast_ema_alpha=0.7, fast_residual_scale=0.25,
                 hhg_mode="none", hhg_weight=0.25, hhg_scale_mode="fixed", rhs_mode="none",
                 history_mask_alpha=0.0, history_mask_mode="binary", history_mask_decay=0.25,
                 history_mask_apply="prob", history_alpha_mode="fixed",
                 history_dynamic_window=3, history_dynamic_trend_weight=0.5,
                 history_rel_validity_scale=0.5,
                 history_prior_power=1.0, history_logit_bias_cap=0.0,
                 history_prior_topk=0, history_surge_recent_only=False,
                 local_history_mode="base", local_recent_window=3, local_medium_window=4,
                 local_window_fusion_mode="gate",
                 local_validity_scale=4.0, local_recent_residual_scale=0.5,
                 dual_scale_div_weight=0.0,
                 local_spec_diff_weight=0.0, local_spec_margin_weight=0.0,
                 local_spec_margin=0.1,
                 use_relation_validity_gate=False, relation_validity_weight=0.0,
                 query_time_emb=True, local_time_emb=True, relation_state_mode="time-gate",
                 query_time_mode="bias", query_interact_mode="concat", total_time_steps=1,
                 dual_rate_sep_weight=0.0, dual_rate_novelty_weight=0.0,
                 dual_rate_compact_weight=0.0,
                 relation_dyn_align_weight=0.0, relation_dyn_smooth_weight=0.0,
                 relation_dyn_sep_weight=0.0,
                 use_rel_conditioned_gate=False, rel_gate_weight=0.0,
                 hard_neg_loss_mode="none", hard_neg_weight=0.0,
                 hard_neg_margin=0.2, hard_neg_k=8,
                 rl_policy_mode="none", rl_policy_weight=0.0, rl_policy_temp=1.0,
                 local_window_policy_mode="none", local_window_descriptor_mode="full", local_window_policy_weight=0.0,
                 local_window_policy_temp=1.0, local_window_candidate_span=0,
                 local_window_adv_mode="ema",
                 local_window_query_context_mode="mean",
                 local_window_recent_query_context_mode="shared",
                 local_window_medium_query_context_mode="shared",
                 local_query_recent_mode="none",
                 local_query_recent_temp=1.0,
                 local_window_role_diversity_weight=0.0,
                 local_window_lag_reward_weight=0.0,
                 local_window_entropy_weight=0.01,
                 local_window_reward_mode="nll",
                 local_window_margin_reward_weight=1.0,
                 local_window_nll_reward_weight=1.0,
                 rl_snapshot_k=3, rl_snapshot_margin_weight=1.0,
                 rl_snapshot_sparse_weight=0.0):
        super(RecurrentRGCN, self).__init__()

        self.decoder_name = decoder_name
        self.encoder_name = encoder_name
        self.num_rels = num_rels
        self.num_ents = num_ents
        self.opn = opn
        self.num_words = num_words
        self.num_static_rels = num_static_rels
        self.sequence_len = sequence_len
        self.h_dim = h_dim
        self.layer_norm = layer_norm
        self.h = None
        self.run_analysis = analysis
        self.aggregation = aggregation
        self.relation_evolve = False
        self.weight = weight
        self.pre_weight = pre_weight
        self.discount = discount
        self.use_static = use_static
        self.pre_type = pre_type
        self.use_cl = use_cl
        self.temp =temperature
        self.cl_mode = cl_mode
        self.cl_temporal_span = max(1, int(cl_temporal_span))
        self.angle = angle
        self.relation_prediction = relation_prediction
        self.entity_prediction = entity_prediction
        self.emb_rel = None
        self.gpu = gpu
        self.variant = variant
        self.use_fast_slow_disent = use_fast_slow_disent
        self.fast_window = max(1, fast_window)
        self.dual_rate_mode = dual_rate_mode
        self.disent_weight = disent_weight
        self.use_rel_hyper = use_rel_hyper
        self.rel_hyper_temp = rel_hyper_temp
        self.gate_placement = gate_placement
        self.gate_temp = max(1e-4, float(gate_temp))
        self.gate_sparse_weight = float(gate_sparse_weight)
        self.gate_mid_weight = float(gate_mid_weight)
        self.use_sparse_snapshot_gate = use_sparse_snapshot_gate
        self.snapshot_gate_mode = snapshot_gate_mode
        self.snapshot_gate_temp = max(1e-4, float(snapshot_gate_temp))
        self.snapshot_topk = max(1, int(snapshot_topk))
        self.snapshot_sparse_weight = float(snapshot_sparse_weight)
        self.source_mode = source_mode
        self.decoder_head_mode = decoder_head_mode
        self.decoder_bank_mode = decoder_bank_mode
        self.decoder_residual_scale = float(decoder_residual_scale)
        self.global_mode = global_mode
        self.global_decay_alpha = float(global_decay_alpha)
        self.global_mix_weight = float(global_mix_weight)
        self.global_residual_weight = float(global_residual_weight)
        self.freq_decomp_mode = freq_decomp_mode
        self.freq_cutoff = max(0, int(freq_cutoff))
        self.freq_mask_temp = max(1e-4, float(freq_mask_temp))
        self.freq_reg_weight = float(freq_reg_weight)
        self.freq_init_scale = float(freq_init_scale)
        self.freq_dropout_p = float(freq_dropout)
        self.freq_mid_ratio = float(freq_mid_ratio)
        self.freq_high_ratio = float(freq_high_ratio)
        self.fast_branch_mode = fast_branch_mode
        self.fast_ema_alpha = min(0.999, max(1e-4, float(fast_ema_alpha)))
        self.fast_residual_scale = float(fast_residual_scale)
        self.hhg_mode = hhg_mode
        self.hhg_weight = float(hhg_weight)
        self.hhg_scale_mode = hhg_scale_mode
        self.rhs_mode = rhs_mode
        self.history_mask_alpha = float(history_mask_alpha)
        self.history_mask_mode = history_mask_mode
        self.history_mask_decay = max(0.0, float(history_mask_decay))
        self.history_mask_apply = history_mask_apply
        self.history_alpha_mode = history_alpha_mode
        self.history_dynamic_window = max(1, int(history_dynamic_window))
        self.history_dynamic_trend_weight = max(0.0, float(history_dynamic_trend_weight))
        self.history_rel_validity_scale = max(0.0, float(history_rel_validity_scale))
        self.history_prior_power = max(1e-4, float(history_prior_power))
        self.history_logit_bias_cap = max(0.0, float(history_logit_bias_cap))
        self.history_prior_topk = max(0, int(history_prior_topk))
        self.history_surge_recent_only = bool(history_surge_recent_only)
        self.local_history_mode = local_history_mode
        self.local_recent_window = max(1, int(local_recent_window))
        self.local_medium_window = max(1, int(local_medium_window))
        self.local_window_fusion_mode = local_window_fusion_mode
        self.local_validity_scale = float(local_validity_scale)
        self.local_recent_residual_scale = float(local_recent_residual_scale)
        self.dual_scale_div_weight = float(dual_scale_div_weight)
        self.local_spec_diff_weight = float(local_spec_diff_weight)
        self.local_spec_margin_weight = float(local_spec_margin_weight)
        self.local_spec_margin = float(local_spec_margin)
        self.use_relation_validity_gate = bool(use_relation_validity_gate)
        self.relation_validity_weight = float(relation_validity_weight)
        self.query_time_emb = bool(query_time_emb)
        self.local_time_emb = bool(local_time_emb)
        self.relation_state_mode = relation_state_mode
        self.query_time_mode = query_time_mode
        self.query_interact_mode = query_interact_mode
        self.total_time_steps = max(1, int(total_time_steps))
        self.hard_neg_loss_mode = hard_neg_loss_mode
        self.hard_neg_weight = float(hard_neg_weight)
        self.hard_neg_margin = float(hard_neg_margin)
        self.hard_neg_k = max(1, int(hard_neg_k))
        self.rl_policy_mode = rl_policy_mode
        self.rl_policy_weight = float(rl_policy_weight)
        self.rl_policy_temp = max(1e-4, float(rl_policy_temp))
        self.local_window_policy_mode = local_window_policy_mode
        self.local_window_descriptor_mode = local_window_descriptor_mode
        self.local_window_policy_weight = float(local_window_policy_weight)
        self.local_window_policy_temp = max(1e-4, float(local_window_policy_temp))
        self.local_window_candidate_span = max(0, int(local_window_candidate_span))
        self.local_window_adv_mode = local_window_adv_mode
        self.local_window_query_context_mode = local_window_query_context_mode
        self.local_window_recent_query_context_mode = local_window_recent_query_context_mode
        self.local_window_medium_query_context_mode = local_window_medium_query_context_mode
        self.local_query_recent_mode = local_query_recent_mode
        self.local_query_recent_temp = max(1e-4, float(local_query_recent_temp))
        self.local_window_role_diversity_weight = max(0.0, float(local_window_role_diversity_weight))
        self.local_window_lag_reward_weight = max(0.0, float(local_window_lag_reward_weight))
        self.local_window_entropy_weight = max(0.0, float(local_window_entropy_weight))
        self.local_window_reward_mode = local_window_reward_mode
        self.local_window_margin_reward_weight = float(local_window_margin_reward_weight)
        self.local_window_nll_reward_weight = float(local_window_nll_reward_weight)
        self.rl_snapshot_k = max(1, int(rl_snapshot_k))
        self.rl_snapshot_margin_weight = float(rl_snapshot_margin_weight)
        self.rl_snapshot_sparse_weight = float(rl_snapshot_sparse_weight)
        self.dual_rate_sep_weight = float(dual_rate_sep_weight)
        self.dual_rate_novelty_weight = float(dual_rate_novelty_weight)
        self.dual_rate_compact_weight = float(dual_rate_compact_weight)
        self.relation_dyn_align_weight = float(relation_dyn_align_weight)
        self.relation_dyn_smooth_weight = float(relation_dyn_smooth_weight)
        self.relation_dyn_sep_weight = float(relation_dyn_sep_weight)
        self.use_rel_conditioned_gate = bool(use_rel_conditioned_gate)
        self.rel_gate_weight = float(rel_gate_weight)
        self.decouple_aux_loss = None
        self.inject_gate_reg = None
        self.snapshot_gate_reg = None
        self.last_fast_slow_gate = None
        self.last_snapshot_gate = None
        self.last_long_short_cos = None
        self.last_source_gate = None
        self.last_freq_low_mask = None
        self.last_slow_emb = None
        self.last_fast_emb = None
        self.last_temporal_novelty = None
        self.last_relation_change = None
        self.last_relation_prev = None
        self.last_relation_current = None
        self.current_query_rel_context = None
        self.current_query_rel_bank = None
        self.current_query_entity_ids = None
        self.current_query_emb = None
        self.current_relation_validity_bias = None
        self.current_group_deviation = None
        self.last_recent_ctx = None
        self.last_medium_ctx = None
        self.last_recent_anchor = None
        self.last_medium_anchor = None
        self.local_history_state = None
        self.last_local_window_policy_logprob = None
        self.last_local_window_policy_entropy = None
        self.last_local_window_policy_info = None
        self.last_local_window_policy_bonus = None
        self._gate_monitor = None
        self.rl_snapshot_logprob = None
        self.rl_snapshot_selected_ratio = 0.0
        self.register_buffer("local_window_policy_baseline", torch.zeros(1))
        self.register_buffer("local_window_policy_var", torch.ones(1))

        self.w1 = nn.Linear(self.h_dim*2, self.h_dim)
        self.query_cat3 = nn.Linear(self.h_dim * 3, self.h_dim)
        self.query_cat4 = nn.Linear(self.h_dim * 4, self.h_dim)
        self.query_film_gamma = nn.Linear(self.h_dim, self.h_dim)
        self.query_film_beta = nn.Linear(self.h_dim, self.h_dim)
        self.query_pair_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.local_window_recent_policy = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.local_window_medium_policy = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.local_window_recent_query = nn.Linear(2, 1)
        self.local_window_medium_query = nn.Linear(2, 1)
        self.temporal_diff_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.temporal_diff_score = nn.Linear(self.h_dim * 2 + 1, 1)
        self.temporal_diff_norm = nn.LayerNorm(self.h_dim, eps=1e-12)
        for layer in (self.local_window_recent_policy[0], self.local_window_medium_policy[0]):
            nn.init.kaiming_uniform_(layer.weight, a=0.0, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        for layer in (self.local_window_recent_policy[2], self.local_window_medium_policy[2]):
            nn.init.xavier_uniform_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)
        for layer in (self.local_window_recent_query, self.local_window_medium_query):
            nn.init.xavier_uniform_(layer.weight, gain=0.1)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.temporal_diff_gate.weight, gain=0.1)
        nn.init.zeros_(self.temporal_diff_gate.bias)
        nn.init.xavier_uniform_(self.temporal_diff_score.weight, gain=0.1)
        nn.init.zeros_(self.temporal_diff_score.bias)
        
        self.w2 = nn.Linear(self.h_dim, self.h_dim)
        self.w3 = nn.Linear(self.h_dim, self.h_dim)
        self.w4 = nn.Linear(self.h_dim*2, self.h_dim)
        self.w5 = nn.Linear(self.h_dim, self.h_dim)
        self.w6 = nn.Linear(self.h_dim,self.h_dim)
        self.w7 = nn.Linear(self.h_dim, self.h_dim)
        self.w_cl = nn.Linear(self.h_dim*2, self.h_dim)
        self.ds_cl_proj = nn.Linear(self.h_dim, self.h_dim)

        self.weight_t2 = nn.parameter.Parameter(torch.randn(1, h_dim))
        self.bias_t2 = nn.parameter.Parameter(torch.randn(1, h_dim))

        max_freq_bins = max(2, sequence_len // 2 + 1)
        freq_pos = torch.arange(max_freq_bins).float()
        # 初始化成近似低通滤波器：低频 bin 的 mask 接近 1，高频 bin 接近 0。
        freq_init = self.freq_init_scale * (float(self.freq_cutoff) + 0.5 - freq_pos)
        self.freq_low_mask_logits = nn.Parameter(freq_init)
        self.freq_beta = nn.Parameter(torch.randn(1, 1, h_dim) * 0.02)
        self.freq_beta_low = nn.Parameter(torch.randn(1, 1, h_dim) * 0.02)
        self.freq_beta_mid = nn.Parameter(torch.randn(1, 1, h_dim) * 0.02)
        self.freq_beta_high = nn.Parameter(torch.randn(1, 1, h_dim) * 0.02)
        self.freq_dropout = nn.Dropout(self.freq_dropout_p)
        self.freq_norm = nn.LayerNorm(h_dim, eps=1e-12)
        self.freq_pool_query = nn.Parameter(torch.randn(h_dim) * 0.02)
        self.freq_pool_proj = nn.Linear(h_dim, h_dim)
        self.freq_pool_norm = nn.LayerNorm(h_dim, eps=1e-12)
        self.freq_fusion_mlp = nn.Linear(h_dim * 3, 3)
        self.freq_band_gate = nn.Linear(h_dim, 3)
        self.fast_lpf_logits = nn.Parameter(torch.zeros(sequence_len))

        self.weight_1 = nn.Linear(self.h_dim*2, self.h_dim)
        self.weight_2 = nn.Linear(self.h_dim*2, self.h_dim)
        self.bias = nn.Parameter(torch.zeros(1))

        self.weight_3 = nn.Linear(self.h_dim, 1)
        self.weight_4 = nn.Linear(self.h_dim, 1)
        self.bias_r = nn.Parameter(torch.zeros(1))

        self.emb_rel = torch.nn.Parameter(torch.Tensor(self.num_rels * 2, self.h_dim), requires_grad=True).float()
        torch.nn.init.xavier_normal_(self.emb_rel)

        self.dynamic_emb = torch.nn.Parameter(torch.Tensor(num_ents, h_dim), requires_grad=True).float()
        torch.nn.init.normal_(self.dynamic_emb)

        if self.use_static:
            self.words_emb = torch.nn.Parameter(torch.Tensor(self.num_words, h_dim), requires_grad=True).float()
            torch.nn.init.xavier_normal_(self.words_emb)
            self.statci_rgcn_layer = RGCNBlockLayer(self.h_dim, self.h_dim, self.num_static_rels*2, num_bases,
                                                    activation=F.rrelu, dropout=dropout, self_loop=False, skip_connect=False)
            self.static_loss = torch.nn.MSELoss()

        self.loss_r = torch.nn.CrossEntropyLoss()
        self.loss_e = torch.nn.CrossEntropyLoss()

        self.rgcn = RGCNCell(num_ents,
                             h_dim,
                             h_dim,
                             num_rels * 2,
                             num_bases,
                             num_basis,
                             num_hidden_layers,
                             dropout,
                             self_loop,
                             skip_connect,
                             encoder_name,
                             self.opn,
                             self.emb_rel,
                             use_cuda,
                             analysis)
        
        self.his_rgcn_layer = RGCNCell2(num_ents,
                             h_dim,
                             h_dim,
                             num_rels * 2,
                             num_bases,
                             num_basis,
                             num_hidden_layers,
                             dropout,
                             self_loop,
                             skip_connect,
                             encoder_name,
                             self.opn,
                             self.emb_rel,
                             use_cuda,
                             analysis)
        
        self.rgat_layer = RGAT(self.h_dim, self.h_dim, activation=F.rrelu, dropout=dropout, self_loop=True)
        self.projection_model = MLPLinear(self.h_dim, self.h_dim)

        self.time_gate_weight = nn.Parameter(torch.Tensor(h_dim, h_dim))    
        nn.init.xavier_uniform_(self.time_gate_weight, gain=nn.init.calculate_gain('relu'))
        self.time_gate_bias = nn.Parameter(torch.Tensor(h_dim))
        nn.init.zeros_(self.time_gate_bias)   
        self.fast_slow_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.rel_gate_proj = nn.Linear(self.h_dim, self.h_dim)
        self.source_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.decoder_rel_gate = nn.Linear(self.h_dim, 1)
        self.decoder_pair_gate = nn.Linear(self.h_dim * 3, 1)
        if self.rl_policy_mode == "neg-bandit":
            self.rl_neg_policy = nn.Linear(self.h_dim * 2, 2)
        else:
            self.rl_neg_policy = None
        if self.rl_policy_mode == "snapshot-topk":
            self.rl_snapshot_policy = nn.Sequential(
                nn.Linear(4, self.h_dim // 2),
                nn.ReLU(),
                nn.Linear(self.h_dim // 2, 1),
            )
            self.register_buffer("rl_reward_baseline", torch.zeros(1))
        else:
            self.rl_snapshot_policy = None
        self.inject_struct_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.rel_hyper_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.rel_hyper_proj = nn.Linear(self.h_dim, self.h_dim)
        self.local_hyper_proj = nn.Linear(self.h_dim, self.h_dim)
        self.local_hyper_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.group_dev_proj = nn.Linear(self.h_dim, self.h_dim)
        self.local_window_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.rhs_gate = nn.Linear(self.h_dim * 2, self.h_dim)
        self.history_rel_strength = nn.Embedding(num_rels * 2, 1)
        self.history_rel_trend = nn.Embedding(num_rels * 2, 1)
        self.history_rel_mix = nn.Embedding(num_rels * 2, 1)
        self.history_rel_decay = nn.Embedding(num_rels * 2, 1)
        self.hhg_rel_scale = nn.Embedding(num_rels * 2, 1)
        nn.init.zeros_(self.history_rel_strength.weight)
        nn.init.zeros_(self.history_rel_trend.weight)
        nn.init.zeros_(self.history_rel_mix.weight)
        nn.init.zeros_(self.history_rel_decay.weight)
        nn.init.zeros_(self.hhg_rel_scale.weight)

        self.pre_gate_weight = nn.Parameter(torch.Tensor(h_dim, h_dim))    
        nn.init.xavier_uniform_(self.pre_gate_weight, gain=nn.init.calculate_gain('relu'))
        # self.pre_gate_weight = nn.Parameter(torch.Tensor(h_dim))
        # nn.init.xavier_uniform_(self.pre_gate_weight, gain=nn.init.calculate_gain('relu'))                      

        # GRU cell for relation evolving
        self.entity_cell = nn.GRUCell(self.h_dim, self.h_dim)
        self.relation_cell = nn.GRUCell(self.h_dim, self.h_dim)

        # decoder
        if decoder_name == "convtranse":
            self.decoder_ob = ConvTransE(num_ents, h_dim, input_dropout, hidden_dropout, feat_dropout)
            # self.decoder_ob1 = ConvTransE(num_ents, h_dim, input_dropout, hidden_dropout, feat_dropout)
            self.rdecoder = ConvTransR(num_rels, h_dim, input_dropout, hidden_dropout, feat_dropout)
        else:
            raise NotImplementedError 

    def reset_gate_monitor(self):
        self._gate_monitor = {
            "sum": 0.0,
            "count": 0,
            "lt01": 0,
            "mid": 0,
            "gt09": 0,
            "rel_sum": defaultdict(float),
            "rel_count": defaultdict(int),
            "rep_cos_sum": 0.0,
            "rep_cos_count": 0,
            "source_sum": 0.0,
            "source_count": 0,
            "source_lt01": 0,
            "source_mid": 0,
            "source_gt09": 0,
            "window_recent_lag_sum": 0.0,
            "window_recent_lag_count": 0,
            "window_medium_lag_sum": 0.0,
            "window_medium_lag_count": 0,
            "window_recent_score_sum": 0.0,
            "window_recent_score_count": 0,
            "window_medium_score_sum": 0.0,
            "window_medium_score_count": 0,
        }

    def _update_local_window_policy_monitor(self, info):
        if info is None or self._gate_monitor is None:
            return
        recent_lags = info.get("recent_lags")
        medium_lags = info.get("medium_lags")
        recent_scores = info.get("recent_scores")
        medium_scores = info.get("medium_scores")
        if recent_lags is not None and recent_lags.numel() > 0:
            self._gate_monitor["window_recent_lag_sum"] += float(recent_lags.sum().item())
            self._gate_monitor["window_recent_lag_count"] += int(recent_lags.numel())
        if medium_lags is not None and medium_lags.numel() > 0:
            self._gate_monitor["window_medium_lag_sum"] += float(medium_lags.sum().item())
            self._gate_monitor["window_medium_lag_count"] += int(medium_lags.numel())
        if recent_scores is not None and recent_scores.numel() > 0:
            self._gate_monitor["window_recent_score_sum"] += float(recent_scores.sum().item())
            self._gate_monitor["window_recent_score_count"] += int(recent_scores.numel())
        if medium_scores is not None and medium_scores.numel() > 0:
            self._gate_monitor["window_medium_score_sum"] += float(medium_scores.sum().item())
            self._gate_monitor["window_medium_score_count"] += int(medium_scores.numel())

    def _update_gate_monitor(self, gate, subject_ids=None, relation_ids=None):
        if gate is None or self._gate_monitor is None:
            return
        flat = gate.detach().reshape(-1)
        self._gate_monitor["sum"] += float(flat.sum().item())
        self._gate_monitor["count"] += int(flat.numel())
        self._gate_monitor["lt01"] += int((flat < 0.1).sum().item())
        self._gate_monitor["mid"] += int(((flat >= 0.4) & (flat <= 0.6)).sum().item())
        self._gate_monitor["gt09"] += int((flat > 0.9).sum().item())

        if subject_ids is None or relation_ids is None:
            return
        rel_ids = relation_ids.detach().view(-1)
        sub_ids = subject_ids.detach().view(-1)
        if rel_ids.numel() == 0 or sub_ids.numel() == 0:
            return
        unique_rel = torch.unique(rel_ids)
        for rel in unique_rel.tolist():
            mask = rel_ids == rel
            rel_subjects = torch.unique(sub_ids[mask])
            if rel_subjects.numel() == 0:
                continue
            rel_gate_mean = float(gate[rel_subjects].mean().item())
            self._gate_monitor["rel_sum"][int(rel)] += rel_gate_mean * int(rel_subjects.numel())
            self._gate_monitor["rel_count"][int(rel)] += int(rel_subjects.numel())

    def get_gate_monitor(self, topk=8):
        if self._gate_monitor is None:
            return {}
        has_any = any([
            self._gate_monitor["count"] > 0,
            self._gate_monitor["source_count"] > 0,
            self._gate_monitor["window_recent_lag_count"] > 0,
            self._gate_monitor["window_medium_lag_count"] > 0,
        ])
        if not has_any:
            return {}
        stats = {}
        count = max(1, self._gate_monitor["count"])
        if self._gate_monitor["count"] > 0:
            stats.update({
                "gate_mean": self._gate_monitor["sum"] / float(count),
                "gate_lt_0_1": self._gate_monitor["lt01"] / float(count),
                "gate_mid_0_4_0_6": self._gate_monitor["mid"] / float(count),
                "gate_gt_0_9": self._gate_monitor["gt09"] / float(count),
                "gate_count": int(count),
            })
        rel_items = []
        for rel_id, rel_count in self._gate_monitor["rel_count"].items():
            if rel_count <= 0:
                continue
            rel_mean = self._gate_monitor["rel_sum"][rel_id] / float(rel_count)
            rel_items.append((rel_id, rel_count, rel_mean))
        rel_items.sort(key=lambda x: x[1], reverse=True)
        stats["gate_rel_top"] = rel_items[:max(0, int(topk))]
        if self._gate_monitor["rep_cos_count"] > 0:
            stats["long_short_cos"] = (
                self._gate_monitor["rep_cos_sum"] / float(self._gate_monitor["rep_cos_count"])
            )
        if self._gate_monitor["source_count"] > 0:
            source_count = max(1, self._gate_monitor["source_count"])
            stats["source_gate_mean"] = self._gate_monitor["source_sum"] / float(source_count)
            stats["source_gate_lt_0_1"] = self._gate_monitor["source_lt01"] / float(source_count)
            stats["source_gate_mid_0_4_0_6"] = self._gate_monitor["source_mid"] / float(source_count)
            stats["source_gate_gt_0_9"] = self._gate_monitor["source_gt09"] / float(source_count)
            stats["source_gate_count"] = int(source_count)
        if self.last_freq_low_mask is not None:
            mask = self.last_freq_low_mask.detach().float().cpu()
            stats["freq_low_mask"] = [round(float(x), 6) for x in mask.tolist()]
            stats["freq_low_mask_mean"] = float(mask.mean().item())
        if self._gate_monitor["window_recent_lag_count"] > 0:
            stats["window_recent_lag_mean"] = (
                self._gate_monitor["window_recent_lag_sum"]
                / float(self._gate_monitor["window_recent_lag_count"])
            )
        if self._gate_monitor["window_medium_lag_count"] > 0:
            stats["window_medium_lag_mean"] = (
                self._gate_monitor["window_medium_lag_sum"]
                / float(self._gate_monitor["window_medium_lag_count"])
            )
        if self._gate_monitor["window_recent_score_count"] > 0:
            stats["window_recent_score_mean"] = (
                self._gate_monitor["window_recent_score_sum"]
                / float(self._gate_monitor["window_recent_score_count"])
            )
        if self._gate_monitor["window_medium_score_count"] > 0:
            stats["window_medium_score_mean"] = (
                self._gate_monitor["window_medium_score_sum"]
                / float(self._gate_monitor["window_medium_score_count"])
            )
        return stats

    def _update_long_short_monitor(self, long_emb, short_emb):
        if self._gate_monitor is None or long_emb is None or short_emb is None:
            return
        cos = F.cosine_similarity(long_emb.detach(), short_emb.detach(), dim=1)
        self._gate_monitor["rep_cos_sum"] += float(cos.sum().item())
        self._gate_monitor["rep_cos_count"] += int(cos.numel())

    def _update_source_gate_monitor(self, gate):
        if gate is None or self._gate_monitor is None:
            return
        flat = gate.detach().reshape(-1)
        self._gate_monitor["source_sum"] += float(flat.sum().item())
        self._gate_monitor["source_count"] += int(flat.numel())
        self._gate_monitor["source_lt01"] += int((flat < 0.1).sum().item())
        self._gate_monitor["source_mid"] += int(((flat >= 0.4) & (flat <= 0.6)).sum().item())
        self._gate_monitor["source_gt09"] += int((flat > 0.9).sum().item())

    def _source_fusion_config(self):
        return SourceFusionConfig(
            source_mode=self.source_mode,
            pre_weight=self.pre_weight,
            global_residual_weight=self.global_residual_weight,
            layer_norm=self.layer_norm,
        )

    def _local_history_config(self):
        return LocalHistoryConfig(
            use_sparse_snapshot_gate=self.use_sparse_snapshot_gate,
            snapshot_gate_mode=self.snapshot_gate_mode,
            snapshot_gate_temp=self.snapshot_gate_temp,
            snapshot_topk=self.snapshot_topk,
            local_history_mode=self.local_history_mode,
            local_recent_window=self.local_recent_window,
            local_medium_window=self.local_medium_window,
            local_window_fusion_mode=self.local_window_fusion_mode,
            use_relation_validity_gate=self.use_relation_validity_gate,
            relation_validity_weight=self.relation_validity_weight,
            use_fast_slow_disent=self.use_fast_slow_disent,
            dual_rate_mode=self.dual_rate_mode,
            fast_window=self.fast_window,
            local_validity_scale=self.local_validity_scale,
            local_recent_residual_scale=self.local_recent_residual_scale,
        )

    def _history_prior_config(self):
        return HistoryPriorConfig(
            num_ents=self.num_ents,
            num_rels=self.num_rels,
            history_mask_alpha=self.history_mask_alpha,
            history_mask_mode=self.history_mask_mode,
            history_mask_decay=self.history_mask_decay,
            history_mask_apply=self.history_mask_apply,
            history_alpha_mode=self.history_alpha_mode,
            history_dynamic_window=self.history_dynamic_window,
            history_dynamic_trend_weight=self.history_dynamic_trend_weight,
            history_rel_validity_scale=self.history_rel_validity_scale,
            history_prior_power=self.history_prior_power,
            history_logit_bias_cap=self.history_logit_bias_cap,
            history_prior_topk=self.history_prior_topk,
            history_surge_recent_only=self.history_surge_recent_only,
        )

    def _apply_source_fusion(self, local_emb, global_emb):
        self.last_source_gate = None
        fused, fused_global, pre_weight, gate = source_fusion_forward(
            local_emb,
            global_emb,
            self._source_fusion_config(),
            source_gate_layer=self.source_gate,
        )
        if gate is not None:
            self.last_source_gate = gate.detach()
            self._update_source_gate_monitor(gate)
        elif self.source_mode == "global-residual" and self._gate_monitor is not None:
            coef = max(0.0, self.global_residual_weight)
            pseudo_gate = torch.full_like(local_emb, min(1.0, coef))
            self._update_source_gate_monitor(pseudo_gate)
        return fused, fused_global, pre_weight

    def _apply_global_history_mode(self, base_h, sub_graph, g_list, use_cuda):
        base_global, subg_index = self.all_GCN(base_h, sub_graph, use_cuda)
        if self.global_mode == "none" or not g_list:
            return base_global, subg_index
        if self.global_mode not in ("time-decay", "time-decay-mix"):
            raise ValueError("Unknown global_mode: {}".format(self.global_mode))

        weighted_global = None
        weight_sum = 0.0
        total = len(g_list)
        for i, g in enumerate(g_list):
            lag = max(1, total - i)
            weight = math.exp(-self.global_decay_alpha * float(lag - 1))
            snap_global, _ = self.all_GCN(base_h, g, use_cuda)
            weighted_global = weight * snap_global if weighted_global is None else weighted_global + weight * snap_global
            weight_sum += weight
        decayed_global = weighted_global / max(weight_sum, 1e-8)
        if self.global_mode == "time-decay-mix":
            mix = min(1.0, max(0.0, self.global_mix_weight))
            decayed_global = mix * decayed_global + (1.0 - mix) * base_global
        return F.normalize(decayed_global) if self.layer_norm else decayed_global, subg_index

    def _current_query_entity_emb(self, time_index=None):
        """Entity state used by query construction.

        The original training path used a current-lag time encoding while the
        predict path used raw dynamic embeddings. Keeping the current lag at 0
        preserves the relative-time interpretation and removes train/test drift.
        """
        if not self.query_time_emb:
            return self.dynamic_emb
        if self.query_time_mode == "bias":
            time_value = 0.0
        elif self.query_time_mode == "abs":
            time_value = float(0 if time_index is None else time_index)
        elif self.query_time_mode == "abs-norm":
            raw_index = float(0 if time_index is None else time_index)
            time_value = raw_index / float(max(1, self.total_time_steps - 1))
        else:
            raise ValueError("Unknown query_time_mode: {}".format(self.query_time_mode))
        q_t = torch.cos(self.weight_t2 * time_value + self.bias_t2).repeat(self.num_ents, 1)
        return self.w4(torch.cat([self.dynamic_emb, q_t], dim=1))

    def _build_query_embedding(self, entity_emb, rel_emb):
        if self.query_interact_mode == "concat":
            return self.w1(torch.cat([entity_emb, rel_emb], dim=1))
        if self.query_interact_mode == "concat-prod":
            return self.query_cat3(torch.cat([entity_emb, rel_emb, entity_emb * rel_emb], dim=1))
        if self.query_interact_mode == "concat-prod-diff":
            return self.query_cat4(torch.cat([entity_emb, rel_emb, entity_emb * rel_emb, entity_emb - rel_emb], dim=1))
        if self.query_interact_mode == "film":
            gamma = torch.sigmoid(self.query_film_gamma(rel_emb))
            beta = self.query_film_beta(rel_emb)
            return (1.0 + gamma) * entity_emb + beta
        if self.query_interact_mode == "pair-gate":
            gate = torch.sigmoid(self.query_pair_gate(torch.cat([entity_emb, rel_emb], dim=1)))
            return gate * entity_emb + (1.0 - gate) * rel_emb
        if self.query_interact_mode == "film-prod":
            gamma = torch.sigmoid(self.query_film_gamma(rel_emb))
            beta = self.query_film_beta(rel_emb)
            mod = (1.0 + gamma) * entity_emb + beta
            return self.query_cat3(torch.cat([mod, rel_emb, mod * rel_emb], dim=1))
        raise ValueError("Unknown query_interact_mode: {}".format(self.query_interact_mode))

    def _apply_rhs_screen(self, his_ent, query_mask):
        """Query-relevant global history screening.

        `his_ent` is produced from the sampled global history graph.  This gate
        suppresses global evidence that is not compatible with the current
        query embedding, while leaving the original decoder-side global branch
        intact.
        """
        if self.rhs_mode == "none":
            return his_ent
        if self.rhs_mode == "gate":
            gate = torch.sigmoid(self.rhs_gate(torch.cat([his_ent, query_mask], dim=1)))
            screened = gate * his_ent
        elif self.rhs_mode == "residual-gate":
            gate = torch.sigmoid(self.rhs_gate(torch.cat([his_ent, query_mask], dim=1)))
            screened = his_ent + 0.25 * gate * query_mask
        else:
            raise ValueError("Unknown rhs_mode: {}".format(self.rhs_mode))
        return F.normalize(screened) if self.layer_norm else screened

    def _compute_local_hyper_context(self, entity_emb, graph):
        """Relation-hyperedge aggregation for local snapshots.

        Each relation type is treated as a hyperedge over all entities that
        participate in that relation in the current snapshot.  The resulting
        relation states are sent back to their incident entities, giving the
        local branch a cheap high-order group-interaction signal in addition to
        RGCN's pairwise message passing.
        """
        device = entity_emb.device
        src, dst = graph.edges(order='eid')
        src = src.to(device)
        dst = dst.to(device)
        rel = graph.edata['type'].to(device)
        if rel.numel() == 0:
            return torch.zeros_like(entity_emb)

        rel_state = torch.zeros(self.num_rels * 2, self.h_dim, device=device)
        rel_count = torch.zeros(self.num_rels * 2, 1, device=device)
        edge_feat = 0.5 * (entity_emb[src] + entity_emb[dst])
        rel_state.index_add_(0, rel, edge_feat)
        rel_count.index_add_(0, rel, torch.ones(rel.shape[0], 1, device=device))
        rel_state = self.local_hyper_proj(rel_state / rel_count.clamp_min(1.0))
        if self.hhg_scale_mode == "relation":
            rel_ids = torch.arange(self.num_rels * 2, device=device)
            rel_scale = 2.0 * torch.sigmoid(self.hhg_rel_scale(rel_ids))
            rel_state = rel_state * rel_scale
        elif self.hhg_scale_mode != "fixed":
            raise ValueError("Unknown hhg_scale_mode: {}".format(self.hhg_scale_mode))

        node_ctx = torch.zeros_like(entity_emb)
        node_count = torch.zeros(self.num_ents, 1, device=device)
        edge_ctx = rel_state[rel]
        node_ctx.index_add_(0, src, edge_ctx)
        node_ctx.index_add_(0, dst, edge_ctx)
        ones = torch.ones(rel.shape[0], 1, device=device)
        node_count.index_add_(0, src, ones)
        node_count.index_add_(0, dst, ones)
        node_ctx = node_ctx / node_count.clamp_min(1.0)
        return F.normalize(node_ctx) if self.layer_norm else node_ctx

    def _compute_group_consensus_deviation(self, entity_emb, graph):
        consensus = self._compute_local_hyper_context(entity_emb, graph)
        deviation = entity_emb - consensus
        return consensus, deviation

    def _apply_local_hhg(self, current_h, graph):
        if self.hhg_mode == "none":
            return current_h
        hyper_ctx = self._compute_local_hyper_context(current_h, graph)
        gate = torch.sigmoid(self.local_hyper_gate(torch.cat([current_h, hyper_ctx], dim=1)))
        if self.hhg_mode == "local-hyper":
            fused = gate * current_h + (1.0 - gate) * hyper_ctx
        elif self.hhg_mode == "local-hyper-res":
            fused = current_h + max(0.0, self.hhg_weight) * gate * hyper_ctx
        else:
            raise ValueError("Unknown hhg_mode: {}".format(self.hhg_mode))
        return F.normalize(fused) if self.layer_norm else fused

    def _build_history_mask_prob(self, triples, g_list):
        return build_history_mask_prob(
            triples,
            g_list,
            self._history_prior_config(),
            history_rel_trend=self.history_rel_trend,
            history_rel_mix=self.history_rel_mix,
            history_rel_decay=self.history_rel_decay,
        )

    def _calibrate_history_prob(self, hist_prob):
        return calibrate_history_prob(hist_prob, self._history_prior_config())

    def _history_prior_strength(self, triples, for_prob=True):
        return history_prior_strength(
            triples,
            self._history_prior_config(),
            history_rel_strength=self.history_rel_strength,
            for_prob=for_prob,
        )

    def _mix_history_mask_scores(self, score_prob, triples, g_list):
        return mix_history_mask_scores(
            score_prob,
            triples,
            g_list,
            self._history_prior_config(),
            history_rel_strength=self.history_rel_strength,
            history_rel_trend=self.history_rel_trend,
            history_rel_mix=self.history_rel_mix,
            history_rel_decay=self.history_rel_decay,
        )

    def _apply_history_mask_logits(self, logits, triples, g_list):
        return apply_history_mask_logits(
            logits,
            triples,
            g_list,
            self._history_prior_config(),
            history_rel_strength=self.history_rel_strength,
            history_rel_trend=self.history_rel_trend,
            history_rel_mix=self.history_rel_mix,
            history_rel_decay=self.history_rel_decay,
        )

    def _margin_logits_with_prior(self, logits, triples, g_list):
        if self.history_mask_apply == "logit":
            return self._apply_history_mask_logits(logits, triples, g_list)
        return logits

    def _history_supported_negative_prob(self, triples, g_list):
        hist = build_history_mask_prob(
            triples,
            g_list,
            self._history_prior_config(),
            history_rel_trend=self.history_rel_trend,
            history_rel_mix=self.history_rel_mix,
            history_rel_decay=self.history_rel_decay,
        )
        if hist is None:
            return None
        hist_prob, _ = hist
        return calibrate_history_prob(hist_prob, self._history_prior_config())

    def _hard_negative_margin_components(self, logits, triples, g_list):
        true_idx = triples[:, 2]
        batch_size, num_ents = logits.shape
        topk = min(self.hard_neg_k, max(1, num_ents - 1))
        pos_scores = logits.gather(1, true_idx.unsqueeze(1))

        masked_logits = logits.clone()
        masked_logits.scatter_(1, true_idx.unsqueeze(1), float("-inf"))
        out = {}

        top_vals, _ = torch.topk(masked_logits, k=topk, dim=1)
        valid_top = torch.isfinite(top_vals)
        top_margin = torch.relu(self.hard_neg_margin - pos_scores + top_vals)
        top_per = torch.zeros(batch_size, device=logits.device)
        if valid_top.any():
            top_per = torch.where(valid_top.any(dim=1), torch.where(valid_top, top_margin, 0.0).sum(dim=1) / valid_top.sum(dim=1).clamp_min(1), top_per)
        out["top"] = top_per

        hist_prob = self._history_supported_negative_prob(triples, g_list)
        hist_per = torch.zeros(batch_size, device=logits.device)
        if hist_prob is not None:
            hist_prob = hist_prob.clone()
            hist_prob.scatter_(1, true_idx.unsqueeze(1), 0.0)
            hist_vals, hist_idx = torch.topk(hist_prob, k=topk, dim=1)
            valid_hist = hist_vals > 0
            if valid_hist.any():
                row_ids = torch.arange(batch_size, device=logits.device).unsqueeze(1).expand_as(hist_idx)
                hist_neg_scores = logits[row_ids, hist_idx]
                hist_margin = torch.relu(self.hard_neg_margin - pos_scores + hist_neg_scores)
                hist_per = torch.where(valid_hist.any(dim=1), torch.where(valid_hist, hist_margin, 0.0).sum(dim=1) / valid_hist.sum(dim=1).clamp_min(1), hist_per)
        out["history"] = hist_per
        return out

    def _hard_negative_margin_loss(self, logits, triples, g_list):
        if self.hard_neg_loss_mode == "none" or self.hard_neg_weight <= 0:
            return logits.new_zeros(1)

        comps = self._hard_negative_margin_components(logits, triples, g_list)
        losses = []
        if self.hard_neg_loss_mode in ("top", "mixed"):
            losses.append(comps["top"].mean())
        if self.hard_neg_loss_mode in ("history", "mixed"):
            losses.append(comps["history"].mean())

        if not losses:
            return logits.new_zeros(1)
        return sum(losses) / float(len(losses))

    def _rl_negative_bandit_loss(self, logits, triples, g_list, source_embedding, r_emb):
        if self.rl_policy_mode != "neg-bandit" or self.rl_policy_weight <= 0 or self.rl_neg_policy is None:
            return logits.new_zeros(1), logits.new_zeros(1)
        comps = self._hard_negative_margin_components(logits, triples, g_list)
        state = torch.cat([source_embedding[triples[:, 0]].detach(), r_emb[triples[:, 1]].detach()], dim=1)
        policy_logits = self.rl_neg_policy(state) / self.rl_policy_temp
        dist = torch.distributions.Categorical(logits=policy_logits)
        action = dist.sample()
        top_loss = comps["top"]
        hist_loss = comps["history"]
        selected = torch.where(action == 0, top_loss, hist_loss)
        reward = -selected.detach()
        advantage = reward - reward.mean()
        policy_loss = -(dist.log_prob(action) * advantage).mean()
        return selected.mean(), policy_loss

    def _build_snapshot_policy_features(self, att_embs, snap_scores, history_embs):
        device = att_embs[0].device
        num_steps = len(att_embs)
        scores = torch.stack(snap_scores, dim=0).to(device)
        if num_steps == 1:
            ages = torch.ones(1, device=device)
        else:
            ages = torch.linspace(1.0 / num_steps, 1.0, steps=num_steps, device=device)
        att_strength = torch.stack(
            [emb.squeeze(0).norm(p=2, dim=1).mean() for emb in att_embs], dim=0
        ).to(device)
        transition = []
        prev = None
        for hist in history_embs:
            if prev is None:
                transition.append(torch.zeros(1, device=device).squeeze(0))
            else:
                transition.append((hist - prev).norm(p=2, dim=1).mean())
            prev = hist
        transition = torch.stack(transition, dim=0).to(device)
        feat = torch.stack([scores, ages, att_strength, transition], dim=1)
        feat = (feat - feat.mean(dim=0, keepdim=True)) / feat.std(dim=0, keepdim=True).clamp_min(1e-6)
        return feat

    def _select_snapshot_subset(self, att_embs, snap_scores, history_embs):
        self.rl_snapshot_logprob = None
        self.rl_snapshot_selected_ratio = 0.0
        if self.rl_policy_mode != "snapshot-topk" or self.rl_policy_weight <= 0 or self.rl_snapshot_policy is None:
            return att_embs, snap_scores, history_embs
        num_steps = len(att_embs)
        if num_steps <= 1:
            return att_embs, snap_scores, history_embs
        feat = self._build_snapshot_policy_features(att_embs, snap_scores, history_embs)
        logits = self.rl_snapshot_policy(feat).squeeze(1) / self.rl_policy_temp
        probs = torch.softmax(logits, dim=0)
        k = min(self.rl_snapshot_k, num_steps)
        if self.training:
            picked = torch.multinomial(probs, num_samples=k, replacement=False)
        else:
            picked = torch.topk(probs, k=k).indices
        picked, _ = torch.sort(picked)
        self.rl_snapshot_logprob = torch.log(probs[picked].clamp_min(1e-8)).mean()
        self.rl_snapshot_selected_ratio = float(k) / float(num_steps)
        kept_att = [att_embs[i] for i in picked.tolist()]
        kept_scores = [snap_scores[i] for i in picked.tolist()]
        kept_hist = [history_embs[i] for i in picked.tolist()]
        return kept_att, kept_scores, kept_hist

    def _rl_snapshot_policy_loss(self, logits, triples):
        if self.rl_policy_mode != "snapshot-topk" or self.rl_policy_weight <= 0 or self.rl_snapshot_logprob is None:
            return logits.new_zeros(1)
        true_idx = triples[:, 2]
        pos_scores = logits.gather(1, true_idx.unsqueeze(1)).squeeze(1)
        masked_logits = logits.clone()
        masked_logits.scatter_(1, true_idx.unsqueeze(1), float("-inf"))
        hardest_neg = masked_logits.max(dim=1).values
        margin_term = pos_scores - hardest_neg
        reward = (
            pos_scores.mean()
            + self.rl_snapshot_margin_weight * margin_term.mean()
            - self.rl_snapshot_sparse_weight * logits.new_tensor(self.rl_snapshot_selected_ratio)
        )
        baseline = self.rl_reward_baseline.detach().clone()
        with torch.no_grad():
            self.rl_reward_baseline.mul_(0.9).add_(0.1 * reward.detach())
        advantage = reward.detach() - baseline
        return -(self.rl_snapshot_logprob * advantage)

    def _score_with_history_prior(self, logits, triples, g_list):
        return score_with_history_prior(
            logits,
            triples,
            g_list,
            self._history_prior_config(),
            history_rel_strength=self.history_rel_strength,
            history_rel_trend=self.history_rel_trend,
            history_rel_mix=self.history_rel_mix,
            history_rel_decay=self.history_rel_decay,
        )

    def _apply_fast_slow_fusion(self, history_emb, history_embs):
        if self.freq_decomp_mode != "none":
            return self._apply_frequency_local_fusion(history_emb, history_embs)
        if (not self.use_fast_slow_disent) or len(history_embs) < 2:
            self.decouple_aux_loss = torch.zeros(1, device=history_emb.device)
            self.last_fast_slow_gate = None
            self.last_long_short_cos = None
            self.last_slow_emb = history_emb.detach()
            self.last_fast_emb = torch.zeros_like(history_emb)
            self.last_temporal_novelty = torch.zeros(history_emb.shape[0], 1, device=history_emb.device)
            return history_emb
        fast_span = min(self.fast_window, len(history_embs))
        seq = torch.stack(history_embs, dim=0)
        short_mean = torch.mean(seq[-fast_span:], dim=0)
        latest = seq[-1]
        previous = seq[-2]
        residual_mode = self.fast_branch_mode != "mean"
        recent_ctx = self.last_recent_ctx if self.last_recent_ctx is not None else None
        medium_ctx = self.last_medium_ctx if self.last_medium_ctx is not None else None
        has_window_ctx = recent_ctx is not None and medium_ctx is not None

        if self.fast_branch_mode == "mean":
            fast_emb = short_mean
        elif self.fast_branch_mode == "short-long-delta":
            fast_emb = short_mean - history_emb
        elif self.fast_branch_mode == "window-delta":
            fast_emb = (recent_ctx - medium_ctx) if has_window_ctx else (short_mean - history_emb)
        elif self.fast_branch_mode == "window-delta-scaled":
            base_delta = (recent_ctx - medium_ctx) if has_window_ctx else (short_mean - history_emb)
            fast_emb = self.fast_residual_scale * base_delta
        elif self.fast_branch_mode == "window-delta-innovation":
            if has_window_ctx:
                innovation = 1.0 - F.cosine_similarity(recent_ctx, medium_ctx, dim=1, eps=1e-8).unsqueeze(1)
                fast_emb = innovation * (recent_ctx - medium_ctx)
            else:
                innovation = 1.0 - F.cosine_similarity(short_mean, history_emb, dim=1, eps=1e-8).unsqueeze(1)
                fast_emb = innovation * (short_mean - history_emb)
        elif self.fast_branch_mode == "window-delta-tanh":
            base_delta = (recent_ctx - medium_ctx) if has_window_ctx else (short_mean - history_emb)
            fast_emb = torch.tanh(base_delta)
        elif self.fast_branch_mode == "window-delta-norm":
            base_delta = (recent_ctx - medium_ctx) if has_window_ctx else (short_mean - history_emb)
            fast_emb = F.normalize(base_delta, dim=1) if self.layer_norm else F.normalize(base_delta, dim=1)
        elif self.fast_branch_mode == "window-delta-shortmix":
            if has_window_ctx:
                fast_emb = (recent_ctx - medium_ctx) + self.fast_residual_scale * (short_mean - history_emb)
            else:
                fast_emb = short_mean - history_emb
        elif self.fast_branch_mode == "window-delta-latestmix":
            if has_window_ctx:
                fast_emb = (recent_ctx - medium_ctx) + self.fast_residual_scale * (latest - history_emb)
            else:
                fast_emb = latest - history_emb
        elif self.fast_branch_mode == "hybrid-short-long":
            fast_emb = short_mean + self.fast_residual_scale * (short_mean - history_emb)
        elif self.fast_branch_mode == "latest-long-delta":
            fast_emb = latest - history_emb
        elif self.fast_branch_mode == "hybrid-latest-long":
            fast_emb = short_mean + self.fast_residual_scale * (latest - history_emb)
        elif self.fast_branch_mode == "ema-delta":
            lags = torch.arange(len(history_embs) - 1, -1, -1, device=seq.device, dtype=seq.dtype)
            weights = torch.pow(torch.tensor(self.fast_ema_alpha, device=seq.device, dtype=seq.dtype), lags)
            weights = weights / weights.sum().clamp_min(1e-8)
            lowpass = torch.sum(seq * weights.view(-1, 1, 1), dim=0)
            fast_emb = latest - lowpass
        elif self.fast_branch_mode == "hybrid-ema":
            lags = torch.arange(len(history_embs) - 1, -1, -1, device=seq.device, dtype=seq.dtype)
            weights = torch.pow(torch.tensor(self.fast_ema_alpha, device=seq.device, dtype=seq.dtype), lags)
            weights = weights / weights.sum().clamp_min(1e-8)
            lowpass = torch.sum(seq * weights.view(-1, 1, 1), dim=0)
            fast_emb = short_mean + self.fast_residual_scale * (latest - lowpass)
        elif self.fast_branch_mode == "diff-mean":
            diffs = seq[1:] - seq[:-1]
            diff_span = min(self.fast_window, diffs.shape[0])
            fast_emb = torch.mean(diffs[-diff_span:], dim=0)
        elif self.fast_branch_mode == "learned-lpf-delta":
            logits = self.fast_lpf_logits[-len(history_embs):].to(seq.device)
            weights = F.softmax(logits, dim=0).to(seq.dtype)
            lowpass = torch.sum(seq * weights.view(-1, 1, 1), dim=0)
            fast_emb = latest - lowpass
        elif self.fast_branch_mode == "hybrid-learned-lpf":
            logits = self.fast_lpf_logits[-len(history_embs):].to(seq.device)
            weights = F.softmax(logits, dim=0).to(seq.dtype)
            lowpass = torch.sum(seq * weights.view(-1, 1, 1), dim=0)
            fast_emb = short_mean + self.fast_residual_scale * (latest - lowpass)
        else:
            raise ValueError("Unknown fast_branch_mode: {}".format(self.fast_branch_mode))
        if self.current_group_deviation is not None and self.hhg_mode in ("gcm-bg-delta", "gcm-devdelta", "gcm-devmix"):
            fast_emb = fast_emb + max(0.0, self.hhg_weight) * self.current_group_deviation
        novelty = torch.norm(latest - previous, p=2, dim=1, keepdim=True)
        novelty_scale = novelty.mean().clamp_min(1e-6)
        novelty = 1.0 - torch.exp(-novelty / novelty_scale)
        self.last_slow_emb = history_emb.detach()
        self.last_fast_emb = fast_emb.detach()
        self.last_temporal_novelty = novelty.detach()
        self.last_long_short_cos = F.cosine_similarity(history_emb.detach(), fast_emb.detach(), dim=1).mean()
        self._update_long_short_monitor(history_emb, fast_emb)
        decomp_loss = torch.abs(F.cosine_similarity(history_emb, fast_emb, dim=1)).mean()
        if self.dual_rate_mode == "long-only":
            self.last_fast_slow_gate = None
            self.decouple_aux_loss = decomp_loss.unsqueeze(0)
            return F.normalize(history_emb) if self.layer_norm else history_emb
        if self.dual_rate_mode == "short-only":
            self.last_fast_slow_gate = None
            self.decouple_aux_loss = decomp_loss.unsqueeze(0)
            return F.normalize(fast_emb) if self.layer_norm else fast_emb
        if self.dual_rate_mode == "add":
            self.last_fast_slow_gate = None
            self.decouple_aux_loss = decomp_loss.unsqueeze(0)
            fused = history_emb + 0.5 * fast_emb if residual_mode else 0.5 * fast_emb + 0.5 * history_emb
            return F.normalize(fused) if self.layer_norm else fused
        if self.gate_placement == "inject":
            # Gate is used earlier at historical-structure injection stage; keep a fixed fast/slow merge here.
            fused = history_emb + 0.5 * fast_emb if residual_mode else 0.5 * fast_emb + 0.5 * history_emb
            extra_reg = self.inject_gate_reg if self.inject_gate_reg is not None else torch.zeros(1, device=history_emb.device)
            self.decouple_aux_loss = (decomp_loss + extra_reg.squeeze()).unsqueeze(0)
            return F.normalize(fused) if self.layer_norm else fused

        gate_input = torch.cat([history_emb, fast_emb], dim=1)
        gate_logits = self.fast_slow_gate(gate_input) / self.gate_temp
        if self.current_group_deviation is not None and self.hhg_mode in ("gcm-bg-devgate", "gcm-devgate", "gcm-devmix"):
            gate_logits = gate_logits + max(0.0, self.hhg_weight) * self.group_dev_proj(self.current_group_deviation)
        if self.use_rel_conditioned_gate and self.current_query_rel_context is not None:
            rel_gate_bias = self.rel_gate_proj(self.current_query_rel_context).to(gate_logits.device)
            gate_logits = gate_logits + self.rel_gate_weight * rel_gate_bias
        gate = torch.sigmoid(gate_logits)
        if residual_mode:
            fused = history_emb + gate * fast_emb
        elif self.gate_placement == "delta":
            fused = history_emb + gate * (fast_emb - history_emb)
        else:
            fused = gate * fast_emb + (1.0 - gate) * history_emb
        self.last_fast_slow_gate = gate.detach()
        sparse_loss = (gate * (1.0 - gate)).mean()
        mid_penalty = torch.clamp(0.2 - torch.abs(gate - 0.5), min=0.0).mean()
        self.decouple_aux_loss = (decomp_loss + self.gate_sparse_weight * sparse_loss + self.gate_mid_weight * mid_penalty).unsqueeze(0)
        return F.normalize(fused) if self.layer_norm else fused

    def _cache_relation_dynamics(self, his_rel_embs):
        self.last_relation_change = None
        self.last_relation_prev = None
        self.last_relation_current = None
        if his_rel_embs is None or len(his_rel_embs) == 0:
            return
        self.last_relation_current = his_rel_embs[-1]
        if len(his_rel_embs) < 2:
            return
        self.last_relation_prev = his_rel_embs[-2]
        rel_steps = min(self.fast_window, len(his_rel_embs) - 1)
        rel_deltas = []
        for idx in range(1, rel_steps + 1):
            rel_deltas.append((his_rel_embs[-idx] - his_rel_embs[-idx - 1]).norm(p=2, dim=1, keepdim=True))
        rel_change = torch.stack(rel_deltas, dim=0).mean(dim=0)
        rel_change = rel_change / rel_change.mean().clamp_min(1e-6)
        rel_change = 1.0 - torch.exp(-rel_change)
        self.last_relation_change = rel_change

    def _set_query_relation_context(self, rel_emb):
        self.current_query_rel_context = None
        self.current_query_rel_bank = None
        if rel_emb is None or rel_emb.numel() == 0:
            return
        rel_bank = rel_emb.detach()
        self.current_query_rel_bank = rel_bank
        self.current_query_rel_context = rel_bank.mean(dim=0, keepdim=True)

    def _set_query_instance_context(self, query_entity_ids, query_emb):
        self.current_query_entity_ids = None
        self.current_query_emb = None
        if query_entity_ids is None or query_emb is None:
            return
        if query_emb.numel() == 0:
            return
        self.current_query_entity_ids = query_entity_ids.detach()
        self.current_query_emb = query_emb.detach()

    def _set_query_relation_validity_bias(self, rel_ids):
        self.current_relation_validity_bias = None
        if rel_ids is None or rel_ids.numel() == 0:
            return
        rel = rel_ids.clamp_min(0).clamp_max(self.num_rels * 2 - 1)
        # High mix => stable relation => prefer medium branch.
        # Low mix => surge relation => prefer recent branch.
        mix = torch.sigmoid(self.history_rel_mix(rel))
        bias = (1.0 - 2.0 * mix).mean().view(1, 1)
        self.current_relation_validity_bias = bias.detach()

    def _apply_group_consensus_memory(self, att_ent, slow_anchor, state, group_consensus_embs, group_deviation_embs):
        self.current_group_deviation = None
        if self.hhg_mode not in ("gcm-bg", "gcm-bg-devgate", "gcm-bg-delta",
                                 "gcm-devgate", "gcm-devdelta", "gcm-devmix"):
            return att_ent, slow_anchor
        if not group_consensus_embs or state.last_medium_ctx is None:
            return att_ent, slow_anchor

        recent_k = min(self.local_recent_window, len(group_consensus_embs))
        recent_group = torch.mean(torch.stack(group_consensus_embs[-recent_k:], dim=0), dim=0)
        recent_dev = torch.mean(torch.stack(group_deviation_embs[-recent_k:], dim=0), dim=0)

        medium_end = len(group_consensus_embs) - recent_k
        if medium_end <= 0:
            medium_group = recent_group
        else:
            medium_k = min(self.local_medium_window, medium_end)
            medium_group = torch.mean(
                torch.stack(group_consensus_embs[max(0, medium_end - medium_k):medium_end], dim=0),
                dim=0,
            )
        if self.hhg_mode in ("gcm-devgate", "gcm-devdelta", "gcm-devmix"):
            self.current_group_deviation = F.normalize(recent_dev, dim=1) if self.layer_norm else recent_dev
            return att_ent, slow_anchor

        medium_ctx = state.last_medium_ctx
        recent_ctx = state.last_recent_ctx if state.last_recent_ctx is not None else att_ent
        gate = state.last_window_gate

        bg_gate = torch.sigmoid(self.local_hyper_gate(torch.cat([medium_ctx, medium_group], dim=1)))
        medium_ctx = medium_ctx + max(0.0, self.hhg_weight) * bg_gate * medium_group
        if gate is not None:
            att_ent = gate * recent_ctx + (1.0 - gate) * medium_ctx
        else:
            att_ent = medium_ctx

        self.current_group_deviation = F.normalize(recent_dev, dim=1) if self.layer_norm else recent_dev
        return att_ent, slow_anchor

    def _get_frequency_low_mask(self, freq_bins, device):
        if self.freq_decomp_mode == "fixed":
            mask = torch.zeros(freq_bins, device=device)
            mask[:min(freq_bins, self.freq_cutoff + 1)] = 1.0
            return mask
        logits = self.freq_low_mask_logits[:freq_bins].to(device)
        return torch.sigmoid(logits / self.freq_mask_temp)

    def _temporal_frequency_pool(self, x):
        score = torch.einsum("ntd,d->nt", x, self.freq_pool_query) / math.sqrt(x.size(-1))
        attn = F.softmax(score, dim=1)
        pooled = torch.sum(attn.unsqueeze(-1) * x, dim=1)
        pooled = self.freq_pool_proj(self.freq_dropout(pooled))
        return self.freq_pool_norm(pooled + x[:, -1, :])

    def _apply_fft_enhance_fusion(self, history_emb, history_embs):
        seq = torch.stack(history_embs, dim=1).float()  # [N, T, H]
        if seq.size(1) <= 1:
            self.decouple_aux_loss = torch.zeros(1, device=history_emb.device)
            return history_emb

        seq_fft = torch.fft.rfft(seq, dim=1, norm="ortho")
        low_fft = seq_fft.clone()
        cutoff = max(1, min(self.freq_cutoff, low_fft.size(1)))
        low_fft[:, cutoff:, :] = 0
        low = torch.fft.irfft(low_fft, n=seq.size(1), dim=1, norm="ortho")
        high = seq - low
        enhanced = low + (self.freq_beta ** 2) * high
        enhanced = self.freq_norm(self.freq_dropout(enhanced) + seq)

        fft_state = enhanced[:, -1, :]
        pool_state = self._temporal_frequency_pool(enhanced)
        fusion_weight = F.softmax(self.freq_fusion_mlp(torch.cat([history_emb, fft_state, pool_state], dim=1)), dim=1)
        fused = (
            fusion_weight[:, 0:1] * history_emb
            + fusion_weight[:, 1:2] * fft_state
            + fusion_weight[:, 2:3] * pool_state
        )

        self.last_fast_slow_gate = fusion_weight.detach()
        self.last_freq_low_mask = torch.cat([
            torch.ones(cutoff, device=history_emb.device),
            torch.zeros(max(0, low_fft.size(1) - cutoff), device=history_emb.device)
        ]).detach()
        self.last_long_short_cos = F.cosine_similarity(fft_state.detach(), pool_state.detach(), dim=1).mean()
        self._update_long_short_monitor(fft_state, pool_state)
        self.last_slow_emb = fft_state.detach()
        self.last_fast_emb = pool_state.detach()
        self.last_temporal_novelty = torch.zeros(history_emb.shape[0], 1, device=history_emb.device)
        decomp_loss = torch.abs(F.cosine_similarity(fft_state, pool_state, dim=1)).mean()
        entropy_penalty = -(fusion_weight * torch.log(fusion_weight.clamp_min(1e-8))).sum(dim=1).mean()
        self.decouple_aux_loss = (decomp_loss + self.freq_reg_weight * entropy_penalty).unsqueeze(0)
        return F.normalize(fused) if self.layer_norm else fused

    def _apply_fft_multiband_fusion(self, history_emb, history_embs):
        seq = torch.stack(history_embs, dim=1).float()  # [N, T, H]
        if seq.size(1) <= 1:
            self.decouple_aux_loss = torch.zeros(1, device=history_emb.device)
            return history_emb

        seq_fft = torch.fft.rfft(seq, dim=1, norm="ortho")
        freq_len = seq_fft.size(1)
        low_end = max(1, min(freq_len - 1, int(freq_len * self.freq_mid_ratio)))
        high_start = max(low_end + 1, min(freq_len, int(freq_len * self.freq_high_ratio)))

        low_fft = torch.zeros_like(seq_fft)
        mid_fft = torch.zeros_like(seq_fft)
        high_fft = torch.zeros_like(seq_fft)
        low_fft[:, :low_end, :] = seq_fft[:, :low_end, :]
        mid_fft[:, low_end:high_start, :] = seq_fft[:, low_end:high_start, :]
        high_fft[:, high_start:, :] = seq_fft[:, high_start:, :]

        low_band = torch.fft.irfft(low_fft, n=seq.size(1), dim=1, norm="ortho") * (1.0 + self.freq_beta_low ** 2)
        mid_band = torch.fft.irfft(mid_fft, n=seq.size(1), dim=1, norm="ortho") * (1.0 + self.freq_beta_mid ** 2)
        high_band = torch.fft.irfft(high_fft, n=seq.size(1), dim=1, norm="ortho") * (1.0 + self.freq_beta_high ** 2)

        band_weight = F.softmax(self.freq_band_gate(seq[:, -1, :]), dim=1)
        mixed = (
            band_weight[:, 0:1].unsqueeze(1) * low_band
            + band_weight[:, 1:2].unsqueeze(1) * mid_band
            + band_weight[:, 2:3].unsqueeze(1) * high_band
        )
        enhanced = self.freq_norm(self.freq_dropout(mixed) + seq)

        fft_state = enhanced[:, -1, :]
        pool_state = self._temporal_frequency_pool(enhanced)
        fusion_weight = F.softmax(self.freq_fusion_mlp(torch.cat([history_emb, fft_state, pool_state], dim=1)), dim=1)
        fused = (
            fusion_weight[:, 0:1] * history_emb
            + fusion_weight[:, 1:2] * fft_state
            + fusion_weight[:, 2:3] * pool_state
        )

        self.last_fast_slow_gate = fusion_weight.detach()
        # 记录平均 band 权重，便于判断模型是否真的在区分低/中/高频。
        self.last_freq_low_mask = band_weight.detach().mean(dim=0)
        self.last_long_short_cos = F.cosine_similarity(fft_state.detach(), pool_state.detach(), dim=1).mean()
        self._update_long_short_monitor(fft_state, pool_state)
        self.last_slow_emb = fft_state.detach()
        self.last_fast_emb = pool_state.detach()
        self.last_temporal_novelty = torch.zeros(history_emb.shape[0], 1, device=history_emb.device)
        decomp_loss = torch.abs(F.cosine_similarity(fft_state, pool_state, dim=1)).mean()
        band_entropy = -(band_weight * torch.log(band_weight.clamp_min(1e-8))).sum(dim=1).mean()
        fusion_entropy = -(fusion_weight * torch.log(fusion_weight.clamp_min(1e-8))).sum(dim=1).mean()
        self.decouple_aux_loss = (decomp_loss + self.freq_reg_weight * (band_entropy + fusion_entropy)).unsqueeze(0)
        return F.normalize(fused) if self.layer_norm else fused

    def _apply_frequency_local_fusion(self, history_emb, history_embs):
        """Frequency-domain local fast/slow decomposition.

        The original fast branch is a recent-window mean, which is only an
        operational definition of "fast". This branch decomposes local temporal
        entity states along the snapshot axis with rFFT:

        - low-frequency component: stable/slow local pattern.
        - high-frequency residual: abrupt/fast local change.

        mode=fixed: fixed low-pass mask by cutoff.
        mode=learned: learnable low-pass mask over Fourier bins.
        mode=hybrid: learned low-frequency component mixed with the existing
        query-aware local summary for extra stability.
        """
        if self.freq_decomp_mode == "enhance":
            return self._apply_fft_enhance_fusion(history_emb, history_embs)
        if self.freq_decomp_mode == "multiband":
            return self._apply_fft_multiband_fusion(history_emb, history_embs)
        if len(history_embs) < 2:
            self.decouple_aux_loss = torch.zeros(1, device=history_emb.device)
            self.last_fast_slow_gate = None
            self.last_long_short_cos = None
            self.last_freq_low_mask = None
            self.last_slow_emb = history_emb.detach()
            self.last_fast_emb = torch.zeros_like(history_emb)
            self.last_temporal_novelty = torch.zeros(history_emb.shape[0], 1, device=history_emb.device)
            return history_emb

        seq = torch.stack(history_embs, dim=0)  # [T, N, H]
        seq_freq = torch.fft.rfft(seq.float(), dim=0)  # [F, N, H], complex
        freq_bins = seq_freq.shape[0]
        low_mask = self._get_frequency_low_mask(freq_bins, seq.device)  # [F]
        low_freq = seq_freq * low_mask.view(-1, 1, 1)
        low_seq = torch.fft.irfft(low_freq, n=seq.shape[0], dim=0)

        slow_emb = low_seq[-1]
        if self.freq_decomp_mode == "hybrid":
            slow_emb = 0.5 * slow_emb + 0.5 * history_emb
        fast_delta = seq[-1] - slow_emb

        self.last_freq_low_mask = low_mask.detach()
        self.last_long_short_cos = F.cosine_similarity(slow_emb.detach(), fast_delta.detach(), dim=1).mean()
        self._update_long_short_monitor(slow_emb, fast_delta)
        self.last_slow_emb = slow_emb.detach()
        self.last_fast_emb = fast_delta.detach()
        latest_delta = seq[-1] - seq[-2]
        novelty = torch.norm(latest_delta, p=2, dim=1, keepdim=True)
        novelty_scale = novelty.mean().clamp_min(1e-6)
        self.last_temporal_novelty = (1.0 - torch.exp(-novelty / novelty_scale)).detach()

        gate_input = torch.cat([slow_emb, fast_delta], dim=1)
        gate = torch.sigmoid(self.fast_slow_gate(gate_input) / self.gate_temp)
        fused = slow_emb + gate * fast_delta
        self.last_fast_slow_gate = gate.detach()

        # 频域分解的可解释性约束：低频与高频残差不要塌缩成同一表示；
        # 可学习 mask 还额外鼓励随频率单调下降，避免把“低频/高频”学歪。
        decomp_loss = torch.abs(F.cosine_similarity(slow_emb, fast_delta, dim=1)).mean()
        sparse_loss = (gate * (1.0 - gate)).mean()
        mid_penalty = torch.clamp(0.2 - torch.abs(gate - 0.5), min=0.0).mean()
        freq_reg = torch.zeros(1, device=history_emb.device).squeeze()
        if self.freq_decomp_mode in ("learned", "hybrid") and low_mask.numel() > 1:
            monotonic_penalty = torch.relu(low_mask[1:] - low_mask[:-1]).mean()
            binary_penalty = (low_mask * (1.0 - low_mask)).mean()
            freq_reg = monotonic_penalty + 0.1 * binary_penalty
        self.decouple_aux_loss = (
            decomp_loss
            + self.gate_sparse_weight * sparse_loss
            + self.gate_mid_weight * mid_penalty
            + self.freq_reg_weight * freq_reg
        ).unsqueeze(0)
        return F.normalize(fused) if self.layer_norm else fused

    def _build_local_window_policy_descriptors(self, snap_scores, history_embs):
        device = history_embs[-1].device
        seq_len = len(history_embs)
        score_vals = []
        for score in snap_scores:
            if torch.is_tensor(score):
                score_vals.append(score.detach().float().reshape(1).mean())
            else:
                score_vals.append(torch.tensor(float(score), device=device))
        score_vals = torch.stack(score_vals, dim=0)
        score_vals = (score_vals - score_vals.mean()) / score_vals.std(unbiased=False).clamp_min(1e-6)
        if self.local_window_descriptor_mode == "time-only":
            score_vals = torch.zeros_like(score_vals)

        lag_vals = torch.arange(seq_len - 1, -1, -1, device=device, dtype=torch.float32)
        if seq_len > 1:
            lag_vals = lag_vals / float(seq_len - 1)

        latest_state = history_embs[-1].detach()
        anchor_vals = []
        delta_vals = []
        for idx, state in enumerate(history_embs):
            state_det = state.detach()
            anchor_vals.append(F.cosine_similarity(state_det, latest_state, dim=1).mean())
            if idx == 0:
                delta_vals.append(torch.zeros((), device=device))
            else:
                delta_vals.append((state_det - history_embs[idx - 1].detach()).norm(p=2, dim=1).mean())
        anchor_vals = torch.stack(anchor_vals, dim=0)
        delta_vals = torch.stack(delta_vals, dim=0)
        anchor_vals = (anchor_vals - anchor_vals.mean()) / anchor_vals.std(unbiased=False).clamp_min(1e-6)
        delta_vals = (delta_vals - delta_vals.mean()) / delta_vals.std(unbiased=False).clamp_min(1e-6)
        return torch.stack([score_vals, lag_vals, delta_vals, anchor_vals], dim=1)

    def _resolve_local_window_query_context_mode(self, role):
        mode = self.local_window_query_context_mode
        if role == "recent" and self.local_window_recent_query_context_mode != "shared":
            mode = self.local_window_recent_query_context_mode
        if role == "medium" and self.local_window_medium_query_context_mode != "shared":
            mode = self.local_window_medium_query_context_mode
        return mode

    def _reduce_query_alignment(self, sim_mat, mode):
        if mode == "mean":
            return sim_mat.mean(dim=1)
        if mode == "max":
            return sim_mat.max(dim=1).values
        if mode == "top2mean":
            topk = min(2, int(sim_mat.shape[1]))
            return sim_mat.topk(k=topk, dim=1).values.mean(dim=1)
        if mode == "top3mean":
            topk = min(3, int(sim_mat.shape[1]))
            return sim_mat.topk(k=topk, dim=1).values.mean(dim=1)
        raise ValueError("Unknown local_window_query_context_mode: {}".format(mode))

    def _build_local_window_query_features(self, descriptors, history_embs, role="shared"):
        if descriptors.numel() == 0:
            return descriptors.new_zeros((0, 2))
        if self.local_window_descriptor_mode == "time-only":
            return descriptors.new_zeros((descriptors.shape[0], 2))
        query_bank = self.current_query_rel_bank
        if query_bank is None or query_bank.numel() == 0:
            return descriptors.new_zeros((descriptors.shape[0], 2))
        if self.local_window_descriptor_mode in ("q-shuf", "r-shuf") and query_bank.shape[0] > 1:
            perm = torch.randperm(query_bank.shape[0], device=query_bank.device)
            query_bank = query_bank[perm]

        query_bank = F.normalize(query_bank.detach(), dim=1)
        state_means = []
        for state in history_embs:
            state_mean = F.normalize(state.detach().mean(dim=0), dim=0)
            state_means.append(state_mean)
        state_means = torch.stack(state_means, dim=0)
        sim_mat = torch.matmul(state_means, query_bank.t())
        align_vals = self._reduce_query_alignment(sim_mat, self._resolve_local_window_query_context_mode(role))
        align_vals = (align_vals - align_vals.mean()) / align_vals.std(unbiased=False).clamp_min(1e-6)
        trigger_align = align_vals * (1.0 - descriptors[:, 1])
        return torch.stack([align_vals, trigger_align], dim=1)

    def _descriptor_query_mask(self, query_mask):
        if self.local_window_descriptor_mode != "q-shuf":
            return query_mask
        active = torch.nonzero(torch.abs(query_mask).sum(dim=1) > 0, as_tuple=False).view(-1)
        if active.numel() <= 1:
            return query_mask
        shuffled = query_mask.clone()
        perm = active[torch.randperm(active.numel(), device=active.device)]
        shuffled[active] = query_mask[perm]
        return shuffled

    def _compose_local_history_from_state(self, state):
        recent_ctx = state.last_recent_ctx
        medium_ctx = state.last_medium_ctx
        recent_anchor = state.last_recent_anchor
        medium_anchor = state.last_medium_anchor
        if recent_ctx is None or medium_ctx is None:
            return None

        if self.local_history_mode == "recent-only":
            state.last_window_gate = None
            return recent_ctx, recent_anchor
        if self.local_history_mode == "medium-only":
            state.last_window_gate = None
            return medium_ctx, medium_anchor
        if self.local_history_mode == "validity-gate":
            sim = F.cosine_similarity(recent_ctx, medium_ctx, dim=1).unsqueeze(1)
            gate_logits = self.local_validity_scale * sim
            if self.use_relation_validity_gate and self.current_relation_validity_bias is not None:
                gate_logits = gate_logits + self.relation_validity_weight * self.current_relation_validity_bias.to(gate_logits.device)
            gate = torch.sigmoid(gate_logits)
        elif self.local_history_mode == "medium-anchor":
            gate_logits = self.local_window_gate(torch.cat([recent_ctx, medium_ctx], dim=1))
            if self.use_relation_validity_gate and self.current_relation_validity_bias is not None:
                gate_logits = gate_logits + self.relation_validity_weight * self.current_relation_validity_bias.to(gate_logits.device)
            gate = self.local_recent_residual_scale * torch.sigmoid(gate_logits)
            state.last_window_gate = gate
            return medium_ctx + gate * (recent_ctx - medium_ctx), medium_anchor
        else:
            if self.local_window_fusion_mode == "mean":
                gate = torch.full_like(recent_ctx, 0.5)
            else:
                gate_logits = self.local_window_gate(torch.cat([recent_ctx, medium_ctx], dim=1))
                if self.use_relation_validity_gate and self.current_relation_validity_bias is not None:
                    gate_logits = gate_logits + self.relation_validity_weight * self.current_relation_validity_bias.to(gate_logits.device)
                gate = torch.sigmoid(gate_logits)
        state.last_window_gate = gate
        return gate * recent_ctx + (1.0 - gate) * medium_ctx, 0.5 * (recent_anchor + medium_anchor)

    def _build_temporal_diff_history_summary(self, att_embs, snap_scores, history_embs):
        """Build local history from adjacent snapshot differences.

        This deterministic path removes RL/top-k window selection. It first
        obtains a slow historical state from all available snapshots, then
        computes adjacent state differences and temporally aggregates them into
        a delta context. The resulting delta is injected into the slow state and
        reused by downstream decoder/prior code through the same history summary
        interface.
        """
        state = LocalHistoryState()
        diff_span = min(6, len(history_embs))
        att_embs = att_embs[-diff_span:]
        snap_scores = snap_scores[-diff_span:]
        history_embs = history_embs[-diff_span:]
        slow_ctx = _sparse_snapshot_aggregate(att_embs, snap_scores, self._local_history_config(), state)
        slow_anchor = history_embs[-1]

        if len(history_embs) < 2:
            state.last_recent_ctx = slow_ctx
            state.last_medium_ctx = slow_ctx
            state.last_recent_anchor = slow_anchor
            state.last_medium_anchor = slow_anchor
            state.last_window_gate = torch.zeros_like(slow_ctx)
            self.local_history_state = state
            self.last_recent_ctx = state.last_recent_ctx
            self.last_medium_ctx = state.last_medium_ctx
            self.last_recent_anchor = state.last_recent_anchor
            self.last_medium_anchor = state.last_medium_anchor
            self.last_snapshot_gate = state.last_snapshot_gate
            self.snapshot_gate_reg = state.snapshot_gate_reg
            return slow_ctx, slow_anchor

        seq = torch.stack(history_embs, dim=0)
        diffs = seq[1:] - seq[:-1]
        diff_len = int(diffs.shape[0])
        if diff_len <= 0:
            return slow_ctx, slow_anchor

        lags = torch.arange(diff_len - 1, -1, -1, device=diffs.device, dtype=diffs.dtype)
        if diff_len > 1:
            lags = lags / float(diff_len - 1)
        lag_feat = lags.view(diff_len, 1, 1).expand(-1, self.num_ents, 1)

        slow_stack = slow_ctx.unsqueeze(0).expand(diff_len, -1, -1)
        score_input = torch.cat([diffs, slow_stack, lag_feat], dim=2)
        diff_logits = self.temporal_diff_score(score_input).squeeze(-1)
        diff_weights = F.softmax(diff_logits, dim=0)
        delta_ctx = torch.sum(diff_weights.unsqueeze(-1) * diffs, dim=0)
        delta_ctx = self.temporal_diff_norm(delta_ctx) if self.layer_norm else delta_ctx

        gate = torch.sigmoid(self.temporal_diff_gate(torch.cat([slow_ctx, delta_ctx], dim=1)) / self.gate_temp)
        att_ent = slow_ctx + gate * delta_ctx

        state.last_recent_ctx = delta_ctx
        state.last_medium_ctx = slow_ctx
        state.last_recent_anchor = history_embs[-1]
        state.last_medium_anchor = history_embs[0]
        state.last_window_gate = gate
        self.local_history_state = state
        self.last_recent_ctx = state.last_recent_ctx
        self.last_medium_ctx = state.last_medium_ctx
        self.last_recent_anchor = state.last_recent_anchor
        self.last_medium_anchor = state.last_medium_anchor
        self.last_snapshot_gate = state.last_snapshot_gate
        self.snapshot_gate_reg = state.snapshot_gate_reg
        self.last_fast_slow_gate = gate.detach()
        self.last_fast_emb = delta_ctx.detach()
        self.last_slow_emb = slow_ctx.detach()
        self.last_long_short_cos = F.cosine_similarity(slow_ctx.detach(), delta_ctx.detach(), dim=1).mean()
        self._update_long_short_monitor(slow_ctx, delta_ctx)
        return att_ent, slow_anchor

    def _refine_recent_context_per_query(self, att_embs, state):
        if self.local_query_recent_mode == "none":
            return None
        if state.last_recent_ctx is None or state.last_medium_ctx is None:
            return None
        if self.current_query_entity_ids is None or self.current_query_emb is None:
            return None
        recent_k = min(self.local_recent_window, len(att_embs))
        if recent_k <= 0:
            return None

        recent_stack = torch.cat(att_embs[-recent_k:], dim=0)
        query_ids = self.current_query_entity_ids.long().to(recent_stack.device)
        query_ids = query_ids.clamp_min(0).clamp_max(self.num_ents - 1)
        query_emb = self.current_query_emb.to(recent_stack.device)
        if query_ids.numel() == 0 or query_emb.numel() == 0:
            return None

        query_states = recent_stack[:, query_ids, :].permute(1, 0, 2)
        compat = F.cosine_similarity(
            F.normalize(query_states, dim=2),
            F.normalize(query_emb.unsqueeze(1), dim=2),
            dim=2,
            eps=1e-8,
        )
        if self.local_query_recent_mode == "softmax":
            weights = F.softmax(compat / self.local_query_recent_temp, dim=1)
        elif self.local_query_recent_mode == "top1":
            top_idx = compat.max(dim=1).indices
            weights = torch.zeros_like(compat)
            weights.scatter_(1, top_idx.unsqueeze(1), 1.0)
        elif self.local_query_recent_mode == "top2":
            topk = min(2, int(compat.shape[1]))
            top_vals, top_idx = compat.topk(k=topk, dim=1)
            top_weights = F.softmax(top_vals / self.local_query_recent_temp, dim=1)
            weights = torch.zeros_like(compat)
            weights.scatter_(1, top_idx, top_weights)
        else:
            raise ValueError("Unknown local_query_recent_mode: {}".format(self.local_query_recent_mode))

        selected_recent = torch.sum(weights.unsqueeze(-1) * query_states, dim=1)
        updated_recent = state.last_recent_ctx.clone()
        updated_recent[query_ids] = selected_recent
        state.last_recent_ctx = updated_recent
        state.last_query_recent_weights = weights.detach()
        return self._compose_local_history_from_state(state)

    def _sample_window_subset(self, logits, k, temperature):
        if logits.numel() == 0 or k <= 0:
            empty = torch.zeros(0, dtype=torch.long, device=logits.device)
            zero = logits.new_zeros(())
            return empty, zero, zero
        k = min(int(k), int(logits.numel()))
        if (not self.training) or self.local_window_policy_weight <= 0:
            idx = torch.topk(logits, k=k).indices
            return idx, logits.new_zeros(()), logits.new_zeros(())

        available = torch.ones(logits.shape[0], dtype=torch.bool, device=logits.device)
        selected = []
        logprob = logits.new_zeros(())
        entropy = logits.new_zeros(())
        scaled_logits = logits / max(1e-4, float(temperature))
        for _ in range(k):
            masked_logits = scaled_logits.masked_fill(~available, float("-inf"))
            dist = torch.distributions.Categorical(logits=masked_logits)
            action = dist.sample()
            selected.append(action)
            logprob = logprob + dist.log_prob(action)
            entropy = entropy + dist.entropy()
            available[action] = False
        return torch.stack(selected, dim=0), logprob, entropy / float(k)

    def _select_window_subset(self, logits, k, temperature):
        if logits.numel() == 0 or k <= 0:
            empty = torch.zeros(0, dtype=torch.long, device=logits.device)
            zero = logits.new_zeros(())
            return empty, zero, zero

        mode = self.local_window_policy_mode
        if mode in ("semantic-rl", "semantic-rl-query", "semantic-rl-single", "semantic-rl-query-single"):
            return self._sample_window_subset(logits, k, temperature)

        k = min(int(k), int(logits.numel()))
        if mode in ("heuristic-topk", "semantic-topk", "semantic-topk-query",
                    "heuristic-topk-single", "semantic-topk-single", "semantic-topk-query-single"):
            idx = torch.topk(logits, k=k).indices
            zero = logits.new_zeros(())
            return idx, zero, zero
        if mode in ("random", "random-single"):
            idx = torch.randperm(int(logits.numel()), device=logits.device)[:k]
            zero = logits.new_zeros(())
            return idx, zero, zero
        raise ValueError("Unknown local_window_policy_mode: {}".format(mode))

    def _semantic_window_reorder(self, att_embs, snap_scores, history_embs):
        seq_len = len(history_embs)
        if seq_len <= 1:
            return att_embs, snap_scores, history_embs
        recent_k = min(self.local_recent_window, seq_len)
        candidate_span = seq_len if self.local_window_candidate_span <= 0 else min(self.local_window_candidate_span, seq_len)
        if candidate_span <= 1:
            return att_embs, snap_scores, history_embs
        candidate_start = seq_len - candidate_span
        remaining_after_recent = max(0, candidate_span - recent_k)
        medium_k = min(self.local_medium_window, remaining_after_recent)
        if recent_k <= 0 or medium_k <= 0:
            return att_embs, snap_scores, history_embs

        descriptors_full = self._build_local_window_policy_descriptors(snap_scores, history_embs)
        descriptors = descriptors_full[candidate_start:]
        recent_query_features = self._build_local_window_query_features(
            descriptors_full,
            history_embs,
            role="recent",
        )[candidate_start:]
        medium_query_features = self._build_local_window_query_features(
            descriptors_full,
            history_embs,
            role="medium",
        )[candidate_start:]
        if self.local_window_policy_mode in (
            "semantic-rl-single", "semantic-rl-query-single",
            "heuristic-topk-single", "semantic-topk-single",
            "semantic-topk-query-single", "random-single"
        ):
            total_k = min(candidate_span, recent_k + medium_k)
            if total_k <= 0:
                return att_embs, snap_scores, history_embs
            single_heuristic = (
                1.00 * descriptors[:, 0]
                - 0.25 * descriptors[:, 1]
                + 0.50 * descriptors[:, 2]
                + 0.50 * descriptors[:, 3]
            )
            single_logits = single_heuristic + self.local_window_recent_policy(descriptors).squeeze(-1)
            if self.local_window_policy_mode in ("semantic-rl-query-single", "semantic-topk-query-single"):
                single_logits = single_logits + self.local_window_recent_query(recent_query_features).squeeze(-1)
            selector_logits = single_heuristic if self.local_window_policy_mode == "heuristic-topk-single" else single_logits
            picked_idx, picked_logprob, picked_entropy = self._select_window_subset(
                selector_logits,
                total_k,
                self.local_window_policy_temp,
            )
            ordered_idx = picked_idx.sort().values + candidate_start
            ordered_att_embs = [att_embs[int(idx)] for idx in ordered_idx.tolist()]
            ordered_scores = [snap_scores[int(idx)] for idx in ordered_idx.tolist()]
            ordered_history = [history_embs[int(idx)] for idx in ordered_idx.tolist()]
            if (not self.training) and self._gate_monitor is None:
                self.last_local_window_policy_bonus = None
                self.last_local_window_policy_logprob = None
                self.last_local_window_policy_entropy = None
                self.last_local_window_policy_info = None
                return ordered_att_embs, ordered_scores, ordered_history

            lag_vals = descriptors[:, 1].detach()
            score_vals = descriptors[:, 0].detach()
            zero_gap = descriptors.new_zeros(())
            self.last_local_window_policy_bonus = None
            self.last_local_window_policy_logprob = picked_logprob
            self.last_local_window_policy_entropy = picked_entropy
            self.last_local_window_policy_info = {
                "recent_idx": (picked_idx.sort().values + candidate_start).detach(),
                "medium_idx": torch.zeros(0, dtype=torch.long, device=descriptors.device),
                "recent_lags": lag_vals[picked_idx].detach(),
                "medium_lags": torch.zeros(0, device=descriptors.device),
                "recent_scores": score_vals[picked_idx].detach(),
                "medium_scores": torch.zeros(0, device=descriptors.device),
                "candidate_span": int(candidate_span),
                "discarded_count": int(candidate_span - total_k),
                "role_gap": zero_gap.detach(),
                "lag_gap": zero_gap.detach(),
            }
            self._update_local_window_policy_monitor(self.last_local_window_policy_info)
            return ordered_att_embs, ordered_scores, ordered_history
        heuristic_recent = (
            1.25 * descriptors[:, 0]
            - 1.00 * descriptors[:, 1]
            + 0.75 * descriptors[:, 2]
            + 0.25 * descriptors[:, 3]
        )
        heuristic_medium = (
            0.75 * descriptors[:, 0]
            + 1.00 * descriptors[:, 1]
            - 0.75 * descriptors[:, 2]
            + 0.75 * descriptors[:, 3]
        )
        recent_logits = heuristic_recent + self.local_window_recent_policy(descriptors).squeeze(-1)
        if self.local_window_policy_mode in ("semantic-rl-query", "semantic-topk-query"):
            recent_logits = recent_logits + self.local_window_recent_query(recent_query_features).squeeze(-1)
        recent_selector_logits = heuristic_recent if self.local_window_policy_mode == "heuristic-topk" else recent_logits
        recent_idx, recent_logprob, recent_entropy = self._select_window_subset(
            recent_selector_logits,
            recent_k,
            self.local_window_policy_temp,
        )
        recent_mask = torch.zeros(candidate_span, dtype=torch.bool, device=descriptors.device)
        recent_mask[recent_idx] = True
        remaining_idx = torch.nonzero(~recent_mask, as_tuple=False).view(-1)
        medium_logits_full = heuristic_medium + self.local_window_medium_policy(descriptors).squeeze(-1)
        if self.local_window_policy_mode in ("semantic-rl-query", "semantic-topk-query"):
            medium_logits_full = medium_logits_full + self.local_window_medium_query(medium_query_features).squeeze(-1)
        medium_selector_full = heuristic_medium if self.local_window_policy_mode == "heuristic-topk" else medium_logits_full
        medium_logits = medium_selector_full[remaining_idx]
        medium_idx_local, medium_logprob, medium_entropy = self._select_window_subset(
            medium_logits,
            medium_k,
            self.local_window_policy_temp,
        )
        medium_idx = remaining_idx[medium_idx_local]

        ordered_idx = torch.cat([medium_idx.sort().values, recent_idx.sort().values], dim=0) + candidate_start
        ordered_att_embs = [att_embs[int(idx)] for idx in ordered_idx.tolist()]
        ordered_scores = [snap_scores[int(idx)] for idx in ordered_idx.tolist()]
        ordered_history = [history_embs[int(idx)] for idx in ordered_idx.tolist()]
        if (not self.training) and self._gate_monitor is None:
            self.last_local_window_policy_bonus = None
            self.last_local_window_policy_logprob = None
            self.last_local_window_policy_entropy = None
            self.last_local_window_policy_info = None
            return ordered_att_embs, ordered_scores, ordered_history

        lag_vals = descriptors[:, 1].detach()
        score_vals = descriptors[:, 0].detach()
        recent_desc_mean = descriptors[recent_idx].mean(dim=0).detach()
        medium_desc_mean = descriptors[medium_idx].mean(dim=0).detach()
        desc_gap = torch.norm(recent_desc_mean - medium_desc_mean, p=2)
        lag_gap = lag_vals[medium_idx].mean() - lag_vals[recent_idx].mean()
        self.last_local_window_policy_bonus = (
            self.local_window_role_diversity_weight * desc_gap
            + self.local_window_lag_reward_weight * lag_gap
        ).detach()
        self.last_local_window_policy_logprob = recent_logprob + medium_logprob
        self.last_local_window_policy_entropy = recent_entropy + medium_entropy
        self.last_local_window_policy_info = {
            "recent_idx": (recent_idx.sort().values + candidate_start).detach(),
            "medium_idx": (medium_idx.sort().values + candidate_start).detach(),
            "recent_lags": lag_vals[recent_idx].detach(),
            "medium_lags": lag_vals[medium_idx].detach(),
            "recent_scores": score_vals[recent_idx].detach(),
            "medium_scores": score_vals[medium_idx].detach(),
            "candidate_span": int(candidate_span),
            "discarded_count": int(candidate_span - recent_k - medium_k),
            "role_gap": desc_gap.detach(),
            "lag_gap": lag_gap.detach(),
        }
        self._update_local_window_policy_monitor(self.last_local_window_policy_info)
        return ordered_att_embs, ordered_scores, ordered_history

    def _local_window_policy_loss(self, reward):
        if (
            self.local_window_policy_mode not in ("semantic-rl", "semantic-rl-query", "semantic-rl-single", "semantic-rl-query-single")
            or self.local_window_policy_weight <= 0
            or self.last_local_window_policy_logprob is None
        ):
            return reward.new_zeros(())
        if self.last_local_window_policy_bonus is not None:
            reward = reward + self.last_local_window_policy_bonus.to(reward.device)
        baseline = self.local_window_policy_baseline.to(reward.device)
        running_var = self.local_window_policy_var.to(reward.device)
        advantage = reward.detach() - baseline.detach()
        entropy = self.last_local_window_policy_entropy
        if entropy is None:
            entropy = reward.new_zeros(())
        with torch.no_grad():
            delta = reward.detach() - baseline.detach()
            baseline.mul_(0.9).add_(0.1 * reward.detach())
            running_var.mul_(0.9).add_(0.1 * delta.pow(2))
        if self.local_window_adv_mode == "ema-zscore":
            advantage = advantage / running_var.sqrt().clamp_min(1e-4)
        return -(self.last_local_window_policy_logprob * advantage) - self.local_window_entropy_weight * entropy

    def _local_window_policy_reward(self, entity_nll, margin_logits, triples):
        base_reward = -entity_nll.detach()
        if margin_logits is None or self.local_window_reward_mode == "nll":
            return self.local_window_nll_reward_weight * base_reward

        true_idx = triples[:, 2]
        pos_scores = margin_logits.gather(1, true_idx.unsqueeze(1)).squeeze(1)
        masked_logits = margin_logits.clone()
        masked_logits.scatter_(1, true_idx.unsqueeze(1), float("-inf"))
        hardest_neg = masked_logits.max(dim=1).values
        margin_reward = (pos_scores - hardest_neg).mean().detach()

        if self.local_window_reward_mode == "margin":
            return self.local_window_margin_reward_weight * margin_reward
        if self.local_window_reward_mode == "hybrid":
            return (
                self.local_window_margin_reward_weight * margin_reward
                + self.local_window_nll_reward_weight * base_reward
            )
        raise ValueError("Unknown local_window_reward_mode: {}".format(self.local_window_reward_mode))

    def _build_local_history_summary(self, att_embs, snap_scores, history_embs):
        self.last_local_window_policy_logprob = None
        self.last_local_window_policy_entropy = None
        self.last_local_window_policy_info = None
        self.last_local_window_policy_bonus = None
        if self.local_history_mode == "temporal-diff":
            return self._build_temporal_diff_history_summary(att_embs, snap_scores, history_embs)
        if (
            self.local_window_policy_mode in ("semantic-rl", "semantic-rl-query",
                                              "semantic-rl-single", "semantic-rl-query-single",
                                              "heuristic-topk", "heuristic-topk-single",
                                              "random", "random-single",
                                              "semantic-topk", "semantic-topk-query",
                                              "semantic-topk-single", "semantic-topk-query-single")
            and self.local_history_mode in ("base", "dual-window", "validity-gate", "medium-anchor", "recent-only", "medium-only")
        ):
            att_embs, snap_scores, history_embs = self._semantic_window_reorder(
                att_embs,
                snap_scores,
                history_embs,
            )
        att_ent, slow_anchor, state = build_local_history_summary(
            att_embs,
            snap_scores,
            history_embs,
            self._local_history_config(),
            self.local_window_gate,
            relation_validity_bias=self.current_relation_validity_bias,
        )
        refined = self._refine_recent_context_per_query(att_embs, state)
        if refined is not None:
            att_ent, slow_anchor = refined
        self.local_history_state = state
        self.last_recent_ctx = state.last_recent_ctx
        self.last_medium_ctx = state.last_medium_ctx
        self.last_recent_anchor = state.last_recent_anchor
        self.last_medium_anchor = state.last_medium_anchor
        self.last_snapshot_gate = state.last_snapshot_gate
        self.snapshot_gate_reg = state.snapshot_gate_reg
        return att_ent, slow_anchor

    def _compute_rel_hyper_context(self, entity_emb, sub_graph):
        device = entity_emb.device
        rel_type = sub_graph.edata['type'].to(device)
        src, dst = sub_graph.edges(order='eid')
        src = src.to(device)
        dst = dst.to(device)
        rel_state = torch.zeros(self.num_rels * 2, self.h_dim, device=entity_emb.device)
        rel_count = torch.zeros(self.num_rels * 2, 1, device=entity_emb.device)
        edge_feat = 0.5 * (entity_emb[src] + entity_emb[dst])
        rel_state.index_add_(0, rel_type, edge_feat)
        rel_count.index_add_(0, rel_type, torch.ones(rel_type.shape[0], 1, device=entity_emb.device))
        rel_state = rel_state / rel_count.clamp_min(1.0)
        rel_state = self.rel_hyper_proj(rel_state)
        logits = torch.mm(entity_emb, rel_state.transpose(1, 0)) / self.rel_hyper_temp
        att = F.softmax(logits, dim=1)
        rel_ctx = torch.mm(att, rel_state)
        return F.normalize(rel_ctx) if self.layer_norm else rel_ctx

    def forward(self,sub_graph,T_idx, query_mask, g_list, static_graph, use_cuda):

        self.decouple_aux_loss = torch.zeros(1, device=self.dynamic_emb.device if self.dynamic_emb.is_cuda else None)
        self.inject_gate_reg = torch.zeros(1, device=self.dynamic_emb.device if self.dynamic_emb.is_cuda else None)
        self.snapshot_gate_reg = torch.zeros(1, device=self.dynamic_emb.device if self.dynamic_emb.is_cuda else None)
        self.last_slow_emb = None
        self.last_fast_emb = None
        self.last_temporal_novelty = None
        self.last_recent_anchor = None
        self.last_medium_anchor = None
        self.last_local_window_policy_logprob = None
        self.last_local_window_policy_entropy = None
        self.last_local_window_policy_info = None
        if self.use_static:
            static_graph = static_graph.to(self.gpu)
            static_graph.ndata['h'] = torch.cat((self.dynamic_emb, self.words_emb), dim=0)  # 演化得到的表示，和wordemb满足静态图约束
            self.statci_rgcn_layer(static_graph, [])
            static_emb = static_graph.ndata.pop('h')[:self.num_ents, :]
            static_emb = F.normalize(static_emb) if self.layer_norm else static_emb
            self.h = static_emb
        else:
            self.h = F.normalize(self.dynamic_emb) if self.layer_norm else self.dynamic_emb[:, :]
            static_emb = None

        #-----------------全局历史建模-------------------------------------
        self.his_ent, subg_index = self._apply_global_history_mode(self.h, sub_graph, g_list, use_cuda)
        self.his_ent = self._apply_rhs_screen(self.his_ent, query_mask)
        his_r_emb = F.normalize(self.emb_rel)
        his_att = F.softmax(self.w5(query_mask+ self.his_ent),dim=1)
        his_emb = his_att*self.his_ent
        his_emb = F.normalize(his_emb)

        history_embs = []
        att_embs = []
        snap_scores = []
        his_temp_embs =[]
        his_rel_embs =[]
        group_consensus_embs = []
        group_deviation_embs = []
        descriptor_query_mask = self._descriptor_query_mask(query_mask)
        query_mask_flag = (torch.abs(descriptor_query_mask).sum(dim=1) > 0)
        if self.pre_type=="all":
            for i, g in enumerate(g_list):
                g = g.to(self.gpu)
                t2 = len(g_list)-i+1
                if self.local_time_emb:
                    h_t = torch.cos(self.weight_t2 * t2 + self.bias_t2).repeat(self.num_ents,1)
                    self.h = self.w4(torch.concat([self.h, h_t], dim=1))
                temp_e = self.h[g.r_to_e]
                x_input = torch.zeros(self.num_rels * 2, self.h_dim).float().cuda() if use_cuda else torch.zeros(self.num_rels * 2, self.h_dim).float()
                for span, r_idx in zip(g.r_len, g.uniq_r):
                    x = temp_e[span[0]:span[1],:]
                    x_mean = torch.mean(x, dim=0, keepdim=True)
                    x_input[r_idx] = x_mean
                x_input = self.emb_rel + x_input
                current_h = self.rgcn.forward(g, self.h, [self.emb_rel, self.emb_rel])
                current_h = F.normalize(current_h) if self.layer_norm else current_h
                if self.hhg_mode not in ("gcm-bg", "gcm-bg-devgate", "gcm-bg-delta",
                                         "gcm-devgate", "gcm-devdelta", "gcm-devmix"):
                    current_h = self._apply_local_hhg(current_h, g)
                # current_h1 = F.sigmoid(self.w6(current_h))   # 让相应的维度大小早）0~1之间，通过mask矩阵获取query time 出现的实体，其他实体设置为0
                att_e = F.softmax(self.w2(query_mask+current_h),dim=1)
                
                if i == 0:
                    self.h_0 = self.entity_cell(current_h, self.h)    # 第1层输入
                    self.h_0 = F.normalize(self.h_0) if self.layer_norm else self.h_0
                    # self.hr = self.relation_cell(x_input, self.emb_rel)    # 第1层输入
                    # self.hr = F.normalize(self.hr) if self.layer_norm else self.hr
                else:
                    self.h_0 = self.entity_cell(current_h, self.h_0)  # 第2层输出==下一时刻第一层输入
                    self.h_0 = F.normalize(self.h_0) if self.layer_norm else self.h_0
                    # self.hr = self.relation_cell(x_input, self.hr)  # 第2层输出==下一时刻第一层输入
                    # self.hr = F.normalize(self.hr) if self.layer_norm else self.hr
                if self.relation_state_mode == "time-gate":
                    time_weight = F.sigmoid(torch.mm(x_input, self.time_gate_weight) + self.time_gate_bias)
                    self.hr = time_weight * x_input + (1-time_weight) * self.emb_rel
                elif self.relation_state_mode == "context-only":
                    self.hr = x_input
                elif self.relation_state_mode == "base-only":
                    # Avoid assigning the relation embedding Parameter itself to
                    # self.hr; later normalization replaces self.hr with a Tensor.
                    self.hr = self.emb_rel + 0.0
                elif self.relation_state_mode == "gru":
                    if i == 0:
                        self.hr = self.relation_cell(x_input, self.emb_rel)
                    else:
                        self.hr = self.relation_cell(x_input, self.hr)
                else:
                    raise ValueError("Unknown relation_state_mode: {}".format(self.relation_state_mode))
                self.hr = F.normalize(self.hr) if self.layer_norm else self.hr
                history_embs.append(self.h_0)
                his_rel_embs.append(self.hr)
                his_temp_embs.append(self.h_0)
                if self.hhg_mode in ("gcm-bg", "gcm-bg-devgate", "gcm-bg-delta"):
                    group_consensus, group_deviation = self._compute_group_consensus_deviation(self.h_0, g)
                    group_consensus_embs.append(group_consensus)
                    group_deviation_embs.append(group_deviation)
                self.h = self.h_0
                att_emb = att_e*self.h_0 
                att_embs.append(att_emb.unsqueeze(0))
                if torch.any(query_mask_flag):
                    score = F.cosine_similarity(self.h_0[query_mask_flag], descriptor_query_mask[query_mask_flag], dim=1).mean()
                else:
                    score = torch.mean(att_emb)
                snap_scores.append(score)
            att_embs, snap_scores, history_embs = self._select_snapshot_subset(att_embs, snap_scores, history_embs)
            att_ent, slow_anchor = self._build_local_history_summary(att_embs, snap_scores, history_embs)
            att_ent, slow_anchor = self._apply_group_consensus_memory(
                att_ent,
                slow_anchor,
                self.local_history_state,
                group_consensus_embs,
                group_deviation_embs,
            )
            att_ent = F.normalize(att_ent)
            if self.gate_placement == "inject":
                slow_base = slow_anchor
                gate_input = torch.cat([slow_base, att_ent], dim=1)
                inject_gate = torch.sigmoid(self.inject_struct_gate(gate_input) / self.gate_temp)
                history_emb = inject_gate * att_ent + (1.0 - inject_gate) * slow_base
                self.last_fast_slow_gate = inject_gate.detach()
                inject_sparse = (inject_gate * (1.0 - inject_gate)).mean()
                inject_mid = torch.clamp(0.2 - torch.abs(inject_gate - 0.5), min=0.0).mean()
                self.inject_gate_reg = (self.gate_sparse_weight * inject_sparse + self.gate_mid_weight * inject_mid).unsqueeze(0)
            else:
                history_emb = att_ent + slow_anchor
            history_emb = F.normalize(history_emb) if self.layer_norm else history_emb
            history_emb = self._apply_fast_slow_fusion(history_emb, history_embs)
            if self.use_sparse_snapshot_gate and self.snapshot_sparse_weight > 0:
                self.decouple_aux_loss = self.decouple_aux_loss + self.snapshot_sparse_weight * self.snapshot_gate_reg
            if self.use_rel_hyper:
                rel_hyper_ctx = self._compute_rel_hyper_context(history_emb, sub_graph)
                rel_gate = torch.sigmoid(self.rel_hyper_gate(torch.cat([history_emb, rel_hyper_ctx], dim=1)))
                history_emb = rel_gate * rel_hyper_ctx + (1.0 - rel_gate) * history_emb
                history_emb = F.normalize(history_emb) if self.layer_norm else history_emb
        else:
            self.hr = None
            history_emb = None

        self._cache_relation_dynamics(his_rel_embs)
        return history_emb, static_emb, self.hr, his_emb, his_r_emb,his_temp_embs,his_rel_embs


    def predict(self,que_pair, sub_graph,T_id, test_graph, num_rels, static_graph, test_triplets, use_cuda):
        with torch.no_grad():
            all_triples = test_triplets
            
            #-----------------查询数据处理-------------------------------------
            uniq_e = que_pair[0]
            r_len = que_pair[1]
            r_idx = que_pair[2]
            temp_r = self.emb_rel[r_idx]
            e_input = torch.zeros(self.num_ents, self.h_dim).float().cuda() if use_cuda else torch.zeros(self.num_ents, self.h_dim).float()
            for span, e_idx in zip(r_len, uniq_e):
                x = temp_r[span[0]:span[1],:]
                x_mean = torch.mean(x, dim=0, keepdim=True)
                e_input[e_idx] = x_mean

            query_mask = torch.zeros((self.num_ents,self.h_dim)).to(self.gpu) if use_cuda else torch.zeros(1)
            e1_emb = self._current_query_entity_emb(T_id)[uniq_e]
            rel_emb = e_input[uniq_e] #实体所连的所有关系池化
            self._set_query_relation_context(rel_emb)
            query_emb = self._build_query_embedding(e1_emb, rel_emb)
            self._set_query_instance_context(uniq_e, query_emb)
            self._set_query_relation_validity_bias(all_triples[:, 1])
            query_mask[uniq_e] = query_emb

            embedding, _, r_emb, his_emb, his_r_emb,_,_ = self.forward(sub_graph,T_id, query_mask,test_graph, static_graph, use_cuda)
            if self.last_fast_slow_gate is not None:
                self._update_gate_monitor(self.last_fast_slow_gate, all_triples[:, 0], all_triples[:, 1])

            if self.pre_type == "all":
                source_embedding, source_his_emb, source_pre_weight = self._apply_source_fusion(embedding, his_emb)
                scores_ob,_= self.decoder_ob.forward(
                    source_embedding, r_emb, all_triples, source_his_emb, source_pre_weight, self.pre_type,
                    decoder_head_mode=self.decoder_head_mode,
                    decoder_bank_mode=self.decoder_bank_mode,
                    decoder_residual_scale=self.decoder_residual_scale,
                    rel_gate_layer=self.decoder_rel_gate,
                    pair_gate_layer=self.decoder_pair_gate,
                )
                score_seq = self._score_with_history_prior(scores_ob, all_triples, test_graph)
                score_en =score_seq
            scores_en = torch.log(score_en)
            return all_triples, scores_en


    def get_loss(self,que_pair, sub_graph,T_idx, glist, triples, static_graph, use_cuda):
        """
        :param glist:
        :param triplets:
        :param static_graph: 
        :param use_cuda:
        :return:
        """
        loss_ent = torch.zeros(1).cuda().to(self.gpu) if use_cuda else torch.zeros(1)
        loss_cl = torch.zeros(1).cuda().to(self.gpu) if use_cuda else torch.zeros(1)
        loss_rel = torch.zeros(1).cuda().to(self.gpu) if use_cuda else torch.zeros(1)
        loss_static = torch.zeros(1).cuda().to(self.gpu) if use_cuda else torch.zeros(1)
        
        all_triples = triples
        margin_logits = None

        ### --------------查询数据处理-----------------------
        uniq_e = que_pair[0]
        r_len = que_pair[1]
        r_idx = que_pair[2]
        temp_r = self.emb_rel[r_idx]
        e_input = torch.zeros(self.num_ents, self.h_dim).float().cuda() if use_cuda else torch.zeros(self.num_ents, self.h_dim).float()
        for span, e_idx in zip(r_len, uniq_e):
            x = temp_r[span[0]:span[1],:]
            x_mean = torch.mean(x, dim=0, keepdim=True)
            e_input[e_idx] = x_mean

        query_mask = torch.zeros((self.num_ents,self.h_dim)).to(self.gpu) if use_cuda else torch.zeros(1)
        qe_emb = self._current_query_entity_emb(T_idx)
        e1_emb = qe_emb[uniq_e]

        rel_emb = e_input[uniq_e] 
        self._set_query_relation_context(rel_emb)
        query_emb = self._build_query_embedding(e1_emb, rel_emb)
        self._set_query_instance_context(uniq_e, query_emb)
        self._set_query_relation_validity_bias(all_triples[:, 1])
        query_mask[uniq_e] = query_emb

        embedding, static_emb, r_emb, his_emb, his_r_emb, his_temp_embs, his_rel_embs = self.forward(sub_graph, T_idx, query_mask, glist, static_graph, use_cuda)
        if self.last_fast_slow_gate is not None:
            self._update_gate_monitor(self.last_fast_slow_gate, all_triples[:, 0], all_triples[:, 1])



        if self.pre_type == "all":
            source_embedding, source_his_emb, source_pre_weight = self._apply_source_fusion(embedding, his_emb)
            scores_ob, _= self.decoder_ob.forward(
                source_embedding, r_emb, all_triples, source_his_emb, source_pre_weight, self.pre_type,
                decoder_head_mode=self.decoder_head_mode,
                decoder_bank_mode=self.decoder_bank_mode,
                decoder_residual_scale=self.decoder_residual_scale,
                rel_gate_layer=self.decoder_rel_gate,
                pair_gate_layer=self.decoder_pair_gate,
            )
            score_seq = self._score_with_history_prior(scores_ob, all_triples, glist)
            score_en = score_seq
            margin_logits = self._margin_logits_with_prior(scores_ob, all_triples, glist)

        scores_en = torch.log(score_en)
        entity_nll = F.nll_loss(scores_en, triples[:, 2])
        loss_ent += entity_nll
        if self.local_window_policy_mode in ("semantic-rl", "semantic-rl-query") and self.local_window_policy_weight > 0:
            reward = self._local_window_policy_reward(entity_nll, margin_logits, triples)
            loss_ent += self.local_window_policy_weight * self._local_window_policy_loss(reward)
        if self.rl_policy_mode == "snapshot-topk" and self.rl_policy_weight > 0:
            loss_ent += self.rl_policy_weight * self._rl_snapshot_policy_loss(margin_logits, triples)
        if self.rl_policy_mode == "neg-bandit" and self.rl_policy_weight > 0:
            selected_margin, policy_loss = self._rl_negative_bandit_loss(margin_logits, triples, glist, source_embedding, r_emb)
            loss_ent += self.hard_neg_weight * selected_margin + self.rl_policy_weight * policy_loss
        if self.pre_type == "all" and self.hard_neg_loss_mode != "none" and self.hard_neg_weight > 0:
            loss_ent += self.hard_neg_weight * self._hard_negative_margin_loss(margin_logits, triples, glist)

        if self.relation_prediction:
            score_rel = self.rdecoder.forward(embedding,r_emb, all_triples, mode="train").view(-1, 2 * self.num_rels)
            loss_rel += self.loss_r(score_rel, all_triples[:, 1])
        
        if self.use_cl and self.pre_type=="all":
            if self.cl_mode == "contrastive":
                for id, evolve_emb in enumerate(his_temp_embs):
                    query = torch.concat([self.his_ent[all_triples[:, 0]],his_r_emb[all_triples[:, 1]]],dim=1)
                    query2 = torch.concat([evolve_emb[all_triples[:, 0]], his_rel_embs[id][all_triples[:, 1]]],dim=1)
                    x1 = self.w_cl(query)
                    x2 = self.w_cl(query2)
                    loss_cl += self.get_loss_conv(x1, x2)
            elif self.cl_mode == "dslen":
                if (
                    self.local_history_mode == "dual-window"
                    and self.last_recent_ctx is not None
                    and self.last_medium_ctx is not None
                ):
                    focus_ids = torch.unique(all_triples[:, 0])
                    z_recent = self.ds_cl_proj(self.last_recent_ctx[focus_ids])
                    z_medium = self.ds_cl_proj(self.last_medium_ctx[focus_ids])
                    loss_cl += self.get_loss_conv(z_recent, z_medium)
            elif self.cl_mode == "temporal-consistency":
                focus_ids = torch.unique(all_triples[:, 0])
                if len(his_temp_embs) >= 2 and focus_ids.numel() > 1:
                    max_pairs = min(self.cl_temporal_span, len(his_temp_embs) - 1)
                    pair_loss = 0.0
                    pair_count = 0
                    for offset in range(1, max_pairs + 1):
                        z_now = self.ds_cl_proj(his_temp_embs[-offset][focus_ids])
                        z_prev = self.ds_cl_proj(his_temp_embs[-offset - 1][focus_ids])
                        pair_loss = pair_loss + self.get_loss_conv(z_now, z_prev)
                        pair_count += 1
                    if pair_count > 0:
                        loss_cl += pair_loss / float(pair_count)
        if (
            self.pre_type == "all"
            and self.use_fast_slow_disent
            and (
                self.dual_rate_sep_weight > 0
                or self.dual_rate_novelty_weight > 0
                or self.dual_rate_compact_weight > 0
            )
            and self.last_slow_emb is not None
            and self.last_fast_emb is not None
        ):
            focus_ids = torch.unique(all_triples[:, 0])
            slow_focus = self.last_slow_emb[focus_ids]
            fast_focus = self.last_fast_emb[focus_ids]
            if self.dual_rate_sep_weight > 0:
                sep_loss = torch.abs(F.cosine_similarity(slow_focus, fast_focus, dim=1)).mean()
                loss_cl += self.dual_rate_sep_weight * sep_loss
            if self.last_fast_slow_gate is not None and self.last_temporal_novelty is not None:
                gate_focus = self.last_fast_slow_gate[focus_ids].mean(dim=1, keepdim=True)
                novelty_focus = self.last_temporal_novelty[focus_ids]
                if self.dual_rate_novelty_weight > 0:
                    novelty_loss = F.mse_loss(gate_focus, novelty_focus)
                    loss_cl += self.dual_rate_novelty_weight * novelty_loss
                if self.dual_rate_compact_weight > 0:
                    inject_energy = (self.last_fast_slow_gate[focus_ids] * fast_focus).norm(p=2, dim=1, keepdim=True)
                    compact_loss = ((1.0 - novelty_focus) * inject_energy).mean()
                    loss_cl += self.dual_rate_compact_weight * compact_loss
        if self.use_fast_slow_disent and self.disent_weight > 0:
            loss_cl += self.disent_weight * self.decouple_aux_loss

        if (
            self.local_history_mode == "dual-window"
            and self.last_recent_ctx is not None
            and self.last_medium_ctx is not None
            and self.last_recent_anchor is not None
            and self.last_medium_anchor is not None
            and (
                self.local_spec_diff_weight > 0
                or self.local_spec_margin_weight > 0
            )
        ):
            focus_ids = torch.unique(all_triples[:, 0])
            recent_focus = self.last_recent_ctx[focus_ids]
            medium_focus = self.last_medium_ctx[focus_ids]
            recent_anchor = self.last_recent_anchor[focus_ids]
            medium_anchor = self.last_medium_anchor[focus_ids]
            if self.local_spec_diff_weight > 0:
                spec_diff = torch.square(
                    F.cosine_similarity(recent_focus, medium_focus, dim=1)
                ).mean()
                loss_cl += self.local_spec_diff_weight * spec_diff
            if self.local_spec_margin_weight > 0:
                recent_pos = F.cosine_similarity(recent_focus, recent_anchor, dim=1)
                recent_cross = F.cosine_similarity(recent_focus, medium_anchor, dim=1)
                medium_pos = F.cosine_similarity(medium_focus, medium_anchor, dim=1)
                medium_cross = F.cosine_similarity(medium_focus, recent_anchor, dim=1)
                spec_margin = (
                    F.relu(self.local_spec_margin - recent_pos + recent_cross).mean()
                    + F.relu(self.local_spec_margin - medium_pos + medium_cross).mean()
                )
                loss_cl += self.local_spec_margin_weight * spec_margin

        if (
            self.local_history_mode == "dual-window"
            and self.dual_scale_div_weight > 0
            and self.last_recent_ctx is not None
            and self.last_medium_ctx is not None
        ):
            focus_ids = torch.unique(all_triples[:, 0])
            recent_focus = self.last_recent_ctx[focus_ids]
            medium_focus = self.last_medium_ctx[focus_ids]
            dual_div = torch.abs(F.cosine_similarity(recent_focus, medium_focus, dim=1)).mean()
            loss_cl += self.dual_scale_div_weight * dual_div

        if (
            self.pre_type == "all"
            and (
                self.relation_dyn_align_weight > 0
                or self.relation_dyn_smooth_weight > 0
                or self.relation_dyn_sep_weight > 0
            )
            and self.last_relation_current is not None
        ):
            rel_ids = torch.unique(all_triples[:, 1])
            current_rel = self.last_relation_current[rel_ids]
            base_rel = self.emb_rel[rel_ids]
            rel_residual = current_rel - base_rel
            if self.relation_dyn_sep_weight > 0:
                rel_sep_loss = torch.abs(F.cosine_similarity(base_rel, rel_residual, dim=1)).mean()
                loss_cl += self.relation_dyn_sep_weight * rel_sep_loss
            if self.last_relation_change is not None:
                rel_change = self.last_relation_change[rel_ids]
                rel_scale = torch.sigmoid(rel_residual.norm(p=2, dim=1, keepdim=True))
                if self.relation_dyn_align_weight > 0:
                    rel_align_loss = F.mse_loss(rel_scale, rel_change)
                    loss_cl += self.relation_dyn_align_weight * rel_align_loss
                if self.relation_dyn_smooth_weight > 0 and self.last_relation_prev is not None:
                    rel_step = (current_rel - self.last_relation_prev[rel_ids]).norm(p=2, dim=1, keepdim=True)
                    rel_smooth_loss = ((1.0 - rel_change) * rel_step).mean()
                    loss_cl += self.relation_dyn_smooth_weight * rel_smooth_loss

        return loss_ent, loss_rel, loss_static, loss_cl

    def all_GCN(self,ent_emb, sub_graph, use_cuda):
        sub_graph = sub_graph.to(self.gpu)
        sub_graph.ndata['h'] = ent_emb 
        his_emb = self.his_rgcn_layer.forward(sub_graph, ent_emb, [self.emb_rel, self.emb_rel])
        subg_index = torch.masked_select(
                torch.arange(0, sub_graph.number_of_nodes(), dtype=torch.long).cuda(),
                (sub_graph.in_degrees(range(sub_graph.number_of_nodes())) > 0))
        return F.normalize(his_emb),subg_index
    
    def get_loss_conv(self, ent1_emb, ent2_emb):

        loss_fn = nn.CrossEntropyLoss().to(self.gpu)
        z1 = self.projection_model(ent1_emb)
        z2 = self.projection_model(ent2_emb)
        pred1 = torch.mm(z1, z2.T)
        pred2 = torch.mm(z2, z1.T)
        pred3 = torch.mm(z1, z1.T)
        pred4 = torch.mm(z2, z2.T)
        labels = torch.arange(pred1.shape[0]).to(self.gpu)
        # train_cl_loss =(loss_fn(pred1 / self.temp, labels) + loss_fn(pred2 / self.temp, labels)) / 2
        train_cl_loss =(loss_fn(pred1 / self.temp, labels) + loss_fn(pred2 / self.temp, labels)+loss_fn(pred3 / self.temp, labels) + loss_fn(pred4 / self.temp, labels)) / 4
        return train_cl_loss
