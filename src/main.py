import csv
from datetime import datetime
import argparse
import itertools
import json
import os
import sys
import time
import pickle
import dgl
import numpy as np
import torch
from tqdm import tqdm
import random
sys.path.append(".")
from rgcn import utils
from rgcn.utils import build_sub_graph, build_graph
from src.rrgcn import RecurrentRGCN
import torch.nn.modules.rnn
from collections import defaultdict
from rgcn.knowledge_graph import _read_triplets_as_list
import time
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

def append_eval_jsonl(path, row):
    if not path:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")

def to_float(x):
    if torch.is_tensor(x):
        if x.numel() == 1:
            return float(x.item())
        return float(x.detach().mean().item())
    return float(x)


def clone_state_dict_to_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def avg_state_dicts(state_dict_list):
    if not state_dict_list:
        raise ValueError("state_dict_list must not be empty")
    ref = state_dict_list[0]
    out = {}
    for k, v in ref.items():
        if torch.is_floating_point(v):
            acc = v.clone()
            for i in range(1, len(state_dict_list)):
                acc += state_dict_list[i][k]
            out[k] = acc / float(len(state_dict_list))
        else:
            out[k] = v
    return out


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def update_dict(subg_arr, s_to_sro, sr_to_sro,sro_to_fre, num_rels):
    # 根据输入的每一个时间的图来更新查询查询
    inverse_subg = subg_arr[:, [2, 1, 0]]
    inverse_subg[:, 1] = inverse_subg[:, 1] + num_rels
    subg_triples = np.concatenate([subg_arr, inverse_subg])
    for j, (src, rel, dst) in enumerate(subg_triples):
        s_to_sro[src].add((src, rel, dst))
        sr_to_sro[(src, rel)].add(dst)
        
def e2r(triplets, num_rels):
    # 统计同一个查询实体连接不同的关系
    src, rel, dst = triplets.transpose()
    # get all relations
    # uniq_e = np.concatenate((src, dst))
    uniq_e = np.unique(src)
    # generate r2e
    e_to_r = defaultdict(set)
    for j, (src, rel, dst) in enumerate(triplets):
        e_to_r[src].add(rel)
        # e_to_r[dst].add(rel+num_rels)
    r_len = []
    r_idx = []
    idx = 0
    for e in uniq_e:
        r_len.append((idx,idx+len(e_to_r[e])))
        r_idx.extend(list(e_to_r[e]))
        idx += len(e_to_r[e])
    uniq_e = torch.from_numpy(np.array(uniq_e)).long().cuda()
    r_len = torch.from_numpy(np.array(r_len)).long().cuda()
    r_idx = torch.from_numpy(np.array(r_idx)).long().cuda()
    return [uniq_e, r_len, r_idx]

def get_sample_from_history_graph3(subg_arr, sr_to_sro, triples,num_nodes, num_rels, use_cuda, gpu, need_inv=True):
    # q_to_sro = defaultdict(list)
    q_to_sro = set()
    inverse_triples = triples[:, [2, 1, 0]]
    inverse_triples[:, 1] = inverse_triples[:, 1] + num_rels
    all_triples = np.concatenate([triples, inverse_triples])
    # ent_set = set(all_triples[:, 0])
    src_set = set(triples[:, 0])
    # inverse query is (o, r_inv, ?), so its source set must be original tails.
    dst_set = set(triples[:, 2]) if need_inv else set()

    # ----------------二阶邻居采样-----------------------
    # er_list = list(set([(tri[0],tri[1]) for tri in all_triples]))
    er_list = list(set([(tri[0],tri[1]) for tri in triples]))
    er_list_inv = list(set([(tri[0],tri[1]) for tri in inverse_triples])) if need_inv else []
    # ent_list = list(ent_set)
    # rel_list = list(set(all_triples[:, 1]))

    inverse_subg = subg_arr[:, [2, 1, 0]]
    inverse_subg[:, 1] = inverse_subg[:, 1] + num_rels
    subg_triples = np.concatenate([subg_arr, inverse_subg])
    df = pd.DataFrame(np.array(subg_triples), columns=['src', 'rel', 'dst'])
    #整合重复三元组并统计三元组的频率，将三元组的频率作为第四列数据
    subg_df = df.groupby(df.columns.tolist()).size().reset_index().rename(columns={0:'freq'}) 
    keys = list(sr_to_sro.keys())
    values = list(sr_to_sro.values())
    df_dic =  pd.DataFrame({'sr': keys, 'dst': values}) #将查询字段转化为pandas

    dst_df = df_dic.query('sr in @er_list')  #获取查询实体和关系的pandas
    dst_get = dst_df['dst'].values    #获取目标尾实体
    two_ent = set().union(*dst_get)   #将头实体与尾实体进行整合
    all_ent = list(src_set|two_ent)   
    result = subg_df.query('src in @all_ent')

    if need_inv:
        dst_df_inv = df_dic.query('sr in @er_list_inv')  #获取查询实体和关系的pandas
        dst_get_inv = dst_df_inv['dst'].values    #获取目标尾实体
        two_ent_inv = set().union(*dst_get_inv)   #将头实体与尾实体进行整合
        all_ent_inv = list(dst_set|two_ent_inv)  
        result_inv = subg_df.query('src in @all_ent_inv')
    #----------------二阶邻居采样-----------------------
    # result = subg_df.query('src in @src_set')
    q_tri = result.to_numpy()
    q_tri_inv = result_inv.to_numpy() if need_inv else None

    his_sub = build_graph(num_nodes, num_rels, q_tri, use_cuda, gpu) 
    his_sub_inv = build_graph(num_nodes, num_rels, q_tri_inv, use_cuda, gpu) if need_inv else None
    return  his_sub,his_sub_inv



def test(model, history_list, test_list, num_rels, num_nodes, use_cuda, all_ans_list, all_ans_r_list, model_name, static_graph, mode, eval_epoch=None):
    """
    :param model: model used to test
    :param history_list:    all input history snap shot list, not include output label train list or valid list
    :param test_list:   test triple snap shot list
    :param num_rels:    number of relations
    :param num_nodes:   number of nodes
    :param use_cuda:
    :param all_ans_list:     dict used to calculate filter mrr (key and value are all int variable not tensor)
    :param all_ans_r_list:     dict used to calculate filter mrr (key and value are all int variable not tensor)
    :param model_name:
    :param static_graph
    :param mode
    :return mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r
    """
    ranks_raw, ranks_filter, mrr_raw_list, mrr_filter_list = [], [], [], []
    ranks_raw_r, ranks_filter_r, mrr_raw_list_r, mrr_filter_list_r = [], [], [], []
    ranks_raw_inv, ranks_filter_inv, mrr_raw_list_inv, mrr_filter_list_inv = [], [], [], []
    ranks_raw_r_inv, ranks_filter_r_inv, mrr_raw_list_r_inv, mrr_filter_list_r_inv = [], [], [], []
    ranks_raw1, ranks_filter1 = [],[]

    idx = 0
    loaded_epoch = None
    if mode == "test":
        # test mode: load parameter form file
        print("------------store_path----------------",model_name)
        if use_cuda:
            checkpoint = torch.load(model_name, map_location=torch.device(args.gpu))
        else:
            checkpoint = torch.load(model_name, map_location=torch.device('cpu'))
        print("Load Model name: {}. Using best epoch : {}".format(model_name, checkpoint['epoch']))  # use best stat checkpoint
        loaded_epoch = checkpoint['epoch']
        print("\n"+"-"*10+"start testing"+"-"*10+"\n")
        if args.load_strict:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            incompatible = model.load_state_dict(checkpoint['state_dict'], strict=False)
            print("Non-strict load. missing_keys={}, unexpected_keys={}".format(
                len(incompatible.missing_keys), len(incompatible.unexpected_keys)
            ))

    model.eval()
    if (not args.fast_infer) and hasattr(model, "reset_gate_monitor"):
        model.reset_gate_monitor()
    # do not have inverse relation in test input
    input_list = [snap for snap in history_list[-args.test_history_len:]]

    his_list = history_list[:]
    subg_arr = np.concatenate(his_list)
    sr_to_sro = np.load('./data/{}/his_dict/train_s_r.npy'.format(args.dataset), allow_pickle=True).item()

    graph_cache = None
    if args.fast_infer and (not args.multi_step):
        graph_cache = [
            build_sub_graph(num_nodes, num_rels, g, use_cuda, args.gpu)
            for g in (history_list + test_list)
        ]

    for time_idx, test_snap in enumerate(tqdm(test_list)):
        if graph_cache is not None:
            start = len(history_list) - args.test_history_len + time_idx
            end = len(history_list) + time_idx
            history_glist = graph_cache[start:end]
        else:
            history_glist = [build_sub_graph(num_nodes, num_rels, g, use_cuda, args.gpu) for g in input_list]
        que_pair =  e2r(test_snap, num_rels)
        if not args.skip_inv_eval:
            inverse_triples =test_snap[:, [2, 1, 0]]
            inverse_triples[:, 1] = inverse_triples[:, 1] + num_rels
            que_pair_inv =  e2r(inverse_triples, num_rels)

        sub_snap,sub_snap_inv = get_sample_from_history_graph3(
            subg_arr, sr_to_sro, test_snap, num_nodes, num_rels, use_cuda, args.gpu,
            need_inv=(not args.skip_inv_eval)
        )

        test_triples_input = torch.LongTensor(test_snap).cuda() if use_cuda else torch.LongTensor(test_snap)
        if not args.skip_inv_eval:
            test_triples_input_inv = torch.LongTensor(inverse_triples).cuda() if use_cuda else torch.LongTensor(inverse_triples)
        absolute_time_idx = len(history_list) + time_idx
        test_triples, final_score = model.predict(que_pair, sub_snap, absolute_time_idx, history_glist, num_rels, static_graph, test_triples_input, use_cuda)
        if not args.skip_inv_eval:
            inv_test_triples, inv_final_score = model.predict(que_pair_inv, sub_snap_inv, absolute_time_idx, history_glist, num_rels, static_graph, test_triples_input_inv, use_cuda)

        mrr_filter_snap, mrr_snap, rank_raw, rank_filter = utils.get_total_rank(test_triples, final_score, all_ans_list[time_idx], eval_bz=1000, rel_predict=0)
        if not args.skip_inv_eval:
            mrr_filter_snap_inv, mrr_snap_inv, rank_raw_inv, rank_filter_inv = utils.get_total_rank(inv_test_triples, inv_final_score, all_ans_list[time_idx], eval_bz=1000, rel_predict=0)
            # used to global statistic
        ranks_raw.append(rank_raw)
        ranks_filter.append(rank_filter)
        if not args.skip_inv_eval:
            ranks_raw_inv.append(rank_raw_inv)
            ranks_filter_inv.append(rank_filter_inv)
            # used to show slide results
        if args.multi_step:
            if not args.relation_evaluation:    
                predicted_snap = utils.construct_snap(test_triples, num_nodes, num_rels, final_score, args.topk)
            # else:
            #     predicted_snap = utils.construct_snap_r(test_triples, num_nodes, num_rels, final_r_score, args.topk)
            if len(predicted_snap):
                input_list.pop(0)
                input_list.append(predicted_snap)
        else:
            input_list.pop(0)
            input_list.append(test_snap)
            # subg_arr = np.concatenate([subg_arr,test_snap])
            # print(np.shape(subg_arr))
        idx += 1

    mrr_raw,hit_raw = utils.stat_ranks(ranks_raw, "raw")
    mrr_filter,hit_filter = utils.stat_ranks(ranks_filter, "filter")
    if args.skip_inv_eval:
        print("(raw_inv) skipped by --skip-inv-eval")
        print("(filter_inv) skipped by --skip-inv-eval")
        mrr_raw_inv, hit_raw_inv = mrr_raw, hit_raw
        mrr_filter_inv, hit_filter_inv = mrr_filter, hit_filter
        all_mrr_raw = mrr_raw
        all_mrr_filter = mrr_filter
        all_hit_raw = list(hit_raw)
        all_hit_filter = list(hit_filter)
    else:
        mrr_raw_inv,hit_raw_inv = utils.stat_ranks(ranks_raw_inv, "raw_inv")
        mrr_filter_inv,hit_filter_inv = utils.stat_ranks(ranks_filter_inv, "filter_inv")
        all_mrr_raw = (mrr_raw+mrr_raw_inv)/2
        all_mrr_filter = (mrr_filter+mrr_filter_inv)/2
        all_hit_raw, all_hit_filter,all_hit_raw_r, all_hit_filter_r = [],[],[],[]
        for hit_id in range(len(hit_raw)):
            all_hit_raw.append((hit_raw[hit_id]+hit_raw_inv[hit_id])/2)
            all_hit_filter.append((hit_filter[hit_id]+hit_filter_inv[hit_id])/2)
    print("(all_raw) MRR, Hits@ (1,3,5):{:.6f}, {:.6f}, {:.6f}, {:.6f}".format( all_mrr_raw.item(), all_hit_raw[0],all_hit_raw[1],all_hit_raw[2]))
    print("(all_filter) MRR, Hits@ (1,3,5):{:.6f}, {:.6f}, {:.6f}, {:.6f}".format( all_mrr_filter.item(), all_hit_filter[0],all_hit_filter[1],all_hit_filter[2]))

    gate_stats = {}
    if (not args.fast_infer) and hasattr(model, "get_gate_monitor"):
        gate_stats = model.get_gate_monitor(args.eval_rel_topk)
    if gate_stats:
        print("gate_monitor:", json.dumps(gate_stats, ensure_ascii=True))

    epoch_tag = eval_epoch
    if epoch_tag is None and loaded_epoch is not None:
        epoch_tag = loaded_epoch
    eval_row = {
        "datetime": datetime.now().isoformat(),
        "dataset": args.dataset,
        "mode": mode,
        "epoch": str(epoch_tag),
        "variant": args.variant,
        "seed": args.seed,
        "model_name": model_name,
        "skip_inv_eval": bool(args.skip_inv_eval),
        "use_fast_slow_disent": bool(args.use_fast_slow_disent),
        "dual_rate_mode": args.dual_rate_mode,
        "source_mode": args.source_mode,
        "pre_weight": float(args.pre_weight),
        "decoder_head_mode": args.decoder_head_mode,
        "decoder_bank_mode": args.decoder_bank_mode,
        "decoder_residual_scale": float(args.decoder_residual_scale),
        "global_mode": args.global_mode,
        "global_decay_alpha": float(args.global_decay_alpha),
        "global_mix_weight": float(args.global_mix_weight),
        "global_residual_weight": float(args.global_residual_weight),
        "freq_decomp_mode": args.freq_decomp_mode,
        "freq_cutoff": int(args.freq_cutoff),
        "freq_mask_temp": float(args.freq_mask_temp),
        "freq_reg_weight": float(args.freq_reg_weight),
        "freq_init_scale": float(args.freq_init_scale),
        "freq_dropout": float(args.freq_dropout),
        "freq_mid_ratio": float(args.freq_mid_ratio),
        "freq_high_ratio": float(args.freq_high_ratio),
        "fast_branch_mode": args.fast_branch_mode,
        "fast_ema_alpha": float(args.fast_ema_alpha),
        "fast_residual_scale": float(args.fast_residual_scale),
        "hhg_mode": args.hhg_mode,
        "hhg_weight": float(args.hhg_weight),
        "hhg_scale_mode": args.hhg_scale_mode,
        "rhs_mode": args.rhs_mode,
        "history_mask_alpha": float(args.history_mask_alpha),
        "history_mask_mode": args.history_mask_mode,
        "history_mask_decay": float(args.history_mask_decay),
        "history_mask_apply": args.history_mask_apply,
        "history_alpha_mode": args.history_alpha_mode,
        "history_dynamic_window": int(args.history_dynamic_window),
        "history_dynamic_trend_weight": float(args.history_dynamic_trend_weight),
        "history_rel_validity_scale": float(args.history_rel_validity_scale),
        "history_prior_power": float(args.history_prior_power),
        "history_logit_bias_cap": float(args.history_logit_bias_cap),
        "history_prior_topk": int(args.history_prior_topk),
        "history_surge_recent_only": bool(args.history_surge_recent_only),
        "local_history_mode": args.local_history_mode,
        "local_recent_window": int(args.local_recent_window),
        "local_medium_window": int(args.local_medium_window),
        "local_window_fusion_mode": args.local_window_fusion_mode,
        "local_validity_scale": float(args.local_validity_scale),
        "local_recent_residual_scale": float(args.local_recent_residual_scale),
        "dual_scale_div_weight": float(args.dual_scale_div_weight),
        "local_spec_diff_weight": float(args.local_spec_diff_weight),
        "local_spec_margin_weight": float(args.local_spec_margin_weight),
        "local_spec_margin": float(args.local_spec_margin),
        "use_relation_validity_gate": bool(args.use_relation_validity_gate),
        "relation_validity_weight": float(args.relation_validity_weight),
        "query_time_emb": bool(args.query_time_emb),
        "query_time_mode": args.query_time_mode,
        "query_interact_mode": args.query_interact_mode,
        "local_time_emb": bool(args.local_time_emb),
        "relation_state_mode": args.relation_state_mode,
        "add_static_graph": bool(args.add_static_graph),
        "train_history_len": int(args.train_history_len),
        "fast_window": int(args.fast_window),
        "use_rel_hyper": bool(args.use_rel_hyper),
        "dual_rate_sep_weight": float(args.dual_rate_sep_weight),
        "dual_rate_novelty_weight": float(args.dual_rate_novelty_weight),
        "dual_rate_compact_weight": float(args.dual_rate_compact_weight),
        "relation_dyn_align_weight": float(args.relation_dyn_align_weight),
        "relation_dyn_smooth_weight": float(args.relation_dyn_smooth_weight),
        "relation_dyn_sep_weight": float(args.relation_dyn_sep_weight),
        "use_rel_conditioned_gate": bool(args.use_rel_conditioned_gate),
        "rel_gate_weight": float(args.rel_gate_weight),
        "gate_placement": args.gate_placement,
        "gate_temp": float(args.gate_temp),
        "gate_sparse_weight": float(args.gate_sparse_weight),
        "gate_mid_weight": float(args.gate_mid_weight),
        "use_sparse_snapshot_gate": bool(args.use_sparse_snapshot_gate),
        "snapshot_gate_mode": args.snapshot_gate_mode,
        "snapshot_gate_temp": float(args.snapshot_gate_temp),
        "snapshot_topk": int(args.snapshot_topk),
        "snapshot_sparse_weight": float(args.snapshot_sparse_weight),
        "use_cl": bool(args.use_cl),
        "cl_mode": args.cl_mode,
        "cl_temporal_span": int(args.cl_temporal_span),
        "hard_neg_loss_mode": args.hard_neg_loss_mode,
        "hard_neg_weight": float(args.hard_neg_weight),
        "hard_neg_margin": float(args.hard_neg_margin),
        "hard_neg_k": int(args.hard_neg_k),
        "rl_policy_mode": args.rl_policy_mode,
        "rl_policy_weight": float(args.rl_policy_weight),
        "rl_policy_temp": float(args.rl_policy_temp),
        "local_window_policy_mode": args.local_window_policy_mode,
        "local_window_descriptor_mode": args.local_window_descriptor_mode,
        "local_window_policy_weight": float(args.local_window_policy_weight),
        "local_window_policy_temp": float(args.local_window_policy_temp),
        "local_window_candidate_span": int(args.local_window_candidate_span),
        "local_window_adv_mode": args.local_window_adv_mode,
        "local_window_query_context_mode": args.local_window_query_context_mode,
        "local_window_recent_query_context_mode": args.local_window_recent_query_context_mode,
        "local_window_medium_query_context_mode": args.local_window_medium_query_context_mode,
        "local_query_recent_mode": args.local_query_recent_mode,
        "local_query_recent_temp": float(args.local_query_recent_temp),
        "local_window_role_diversity_weight": float(args.local_window_role_diversity_weight),
        "local_window_lag_reward_weight": float(args.local_window_lag_reward_weight),
        "local_window_entropy_weight": float(args.local_window_entropy_weight),
        "local_window_reward_mode": args.local_window_reward_mode,
        "local_window_margin_reward_weight": float(args.local_window_margin_reward_weight),
        "local_window_nll_reward_weight": float(args.local_window_nll_reward_weight),
        "rl_snapshot_k": int(args.rl_snapshot_k),
        "rl_snapshot_margin_weight": float(args.rl_snapshot_margin_weight),
        "rl_snapshot_sparse_weight": float(args.rl_snapshot_sparse_weight),
        "filter_mrr": to_float(mrr_filter),
        "filter_h1": to_float(hit_filter[0]),
        "filter_h3": to_float(hit_filter[1]),
        "filter_h10": to_float(hit_filter[2]),
        "all_filter_mrr": to_float(all_mrr_filter),
        "all_filter_h1": to_float(all_hit_filter[0]),
        "all_filter_h3": to_float(all_hit_filter[1]),
        "all_filter_h10": to_float(all_hit_filter[2]),
        "raw_mrr": to_float(mrr_raw),
        "all_raw_mrr": to_float(all_mrr_raw),
    }
    if gate_stats:
        eval_row.update(gate_stats)
    append_eval_jsonl(args.eval_jsonl, eval_row)
    
    # 文件转储
    if mode == "test": # test模式写入，train模式忽略
        filename = './result/'+ args.dataset + ".csv"
        if os.path.isfile(filename) == False:# 如果文件不存在，则创建
            with open (filename,'w', newline='') as f:
                # 写入列名
                fieldnames=['encoder','opn','pre_type','use_static','use_cl','gpu','datetime','pre_weight',
                            'train_len','test_len','temperature','lr','n_hidden',
                            'filter_MRR','filter_H@1','filter_H@3','filter_H@10',
                            'filter_inv_MRR','filter_inv_H@1','filter_inv_H@3','filter_inv_H@10',
                            'all_MRR','all_H@1','all_H@3','all_H@10',
                            'filter_all_MRR','filter_all_H@1','filter_all_H@3','filter_all_H@10']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
        # 写入数据
        with open (filename,'a', newline='') as f:
            writer = csv.writer(f)
            row={'encoder':args.encoder,'opn':args.opn,'pre_type':args.pre_type,'use_static':args.add_static_graph,'use_cl':args.use_cl,'gpu':args.gpu,'datetime':datetime.now(),'pre_weight':args.pre_weight,
                'train_len':args.train_history_len,'test_len':args.test_history_len,'temperature':args.temperature,'lr':args.lr,'n_hidden':args.n_hidden,
                'filter_MRR':float(mrr_filter),'filter_H@1':hit_filter[0],'filter_H@3':hit_filter[1],'filter_H@10':hit_filter[2],
                'filter_inv_MRR':float(mrr_filter_inv),'filter_inv_H@1':hit_filter_inv[0],'filter_inv_H@3':hit_filter_inv[1],'filter_inv_H@10':hit_filter_inv[2],
                'all_MRR':all_mrr_raw.item(),'all_H@1':all_hit_raw[0],'all_H@3':all_hit_raw[1],'all_H@10':all_hit_raw[2],
                'filter_all_MRR':all_mrr_filter.item(),'filter_all_H@1':all_hit_filter[0],'filter_all_H@3':all_hit_filter[1],'filter_all_H@10':all_hit_filter[2]}
            writer.writerow(row.values())
            
    return mrr_raw, mrr_filter, all_mrr_raw, all_mrr_filter
    

def run_experiment(args, n_hidden=None, n_layers=None, dropout=None, n_bases=None):
    # load configuration for grid search the best configuration
    if n_hidden:
        args.n_hidden = n_hidden
    if n_layers:
        args.n_layers = n_layers
    if dropout:
        args.dropout = dropout
    if n_bases:
        args.n_bases = n_bases

    # load graph data
    print("loading graph data")
    data = utils.load_data(args.dataset)
    train_list = utils.split_by_time(data.train)
    valid_list = utils.split_by_time(data.valid)
    test_list = utils.split_by_time(data.test)

    num_nodes = data.num_nodes
    num_rels = data.num_rels

    all_ans_list_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, False)
    all_ans_list_r_test = utils.load_all_answers_for_time_filter(data.test, num_rels, num_nodes, True)
    all_ans_list_valid = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, False)
    all_ans_list_r_valid = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, True)
    model_name = "{}-{}-len{}-gpu{}-lr{}-{}-{}-{}-{}-{}-{}-{}"\
        .format(args.dataset, args.variant, args.train_history_len, args.gpu, args.lr, args.temperature, args.pre_weight, args.use_cl, args.pre_type, args.n_hidden, args.encoder, str(time.time()))
    model_state_file = './models/' + model_name+ ".pt"
    if args.model_file:
        model_state_file = args.model_file
    save_epoch_set = set()
    if args.save_epoch_list:
        save_epoch_set = set(int(x.strip()) for x in args.save_epoch_list.split(",") if x.strip())
    print("Sanity Check: stat name : {}".format(model_state_file))
    print("Sanity Check: Is cuda available ? {}".format(torch.cuda.is_available()))

    use_cuda = args.gpu >= 0 and torch.cuda.is_available()

    if args.add_static_graph:
        static_triples = np.array(_read_triplets_as_list("./data/" + args.dataset + "/e-w-graph.txt", {}, {}, load_time=False))
        num_static_rels = len(np.unique(static_triples[:, 1]))
        num_words = len(np.unique(static_triples[:, 2]))
        static_triples[:, 2] = static_triples[:, 2] + num_nodes 
        static_node_id = torch.from_numpy(np.arange(num_words + data.num_nodes)).view(-1, 1).long().cuda(args.gpu) \
            if use_cuda else torch.from_numpy(np.arange(num_words + data.num_nodes)).view(-1, 1).long()
    else:
        num_static_rels, num_words, static_triples, static_graph = 0, 0, [], None


    # create stat
    model = RecurrentRGCN(args.decoder,
                          args.encoder,
                        num_nodes,
                        num_rels,
                        num_static_rels,
                        num_words,
                        args.n_hidden,
                        args.opn,
                        sequence_len=args.train_history_len,
                        num_bases=args.n_bases,
                        num_basis=args.n_basis,
                        num_hidden_layers=args.n_layers,
                        dropout=args.dropout,
                        self_loop=args.self_loop,
                        skip_connect=args.skip_connect,
                        layer_norm=args.layer_norm,
                        input_dropout=args.input_dropout,
                        hidden_dropout=args.hidden_dropout,
                        feat_dropout=args.feat_dropout,
                        aggregation=args.aggregation,
                        weight=args.weight,
                        pre_weight = args.pre_weight,
                        discount=args.discount,
                        angle=args.angle,
                        use_static=args.add_static_graph,
                        pre_type = args.pre_type,
                          use_cl = args.use_cl,
                          cl_mode=args.cl_mode,
                          cl_temporal_span=args.cl_temporal_span,
                          temperature = args.temperature,
                          entity_prediction=args.entity_prediction,
                          relation_prediction=args.relation_prediction,
                          use_cuda=use_cuda,
                          gpu = args.gpu,
                          analysis=args.run_analysis,
                          variant=args.variant,
                          use_fast_slow_disent=args.use_fast_slow_disent,
                          fast_window=args.fast_window,
                          disent_weight=args.disent_weight,
                          use_rel_hyper=args.use_rel_hyper,
                          rel_hyper_temp=args.rel_hyper_temp,
                          gate_placement=args.gate_placement,
                          gate_temp=args.gate_temp,
                          gate_sparse_weight=args.gate_sparse_weight,
                          gate_mid_weight=args.gate_mid_weight,
                          use_sparse_snapshot_gate=args.use_sparse_snapshot_gate,
                          snapshot_gate_mode=args.snapshot_gate_mode,
                          snapshot_gate_temp=args.snapshot_gate_temp,
                          snapshot_topk=args.snapshot_topk,
                          snapshot_sparse_weight=args.snapshot_sparse_weight,
                          dual_rate_mode=args.dual_rate_mode,
                          source_mode=args.source_mode,
                          decoder_head_mode=args.decoder_head_mode,
                          decoder_bank_mode=args.decoder_bank_mode,
                          decoder_residual_scale=args.decoder_residual_scale,
                          global_mode=args.global_mode,
                          global_decay_alpha=args.global_decay_alpha,
                          global_mix_weight=args.global_mix_weight,
                          global_residual_weight=args.global_residual_weight,
                          freq_decomp_mode=args.freq_decomp_mode,
                          freq_cutoff=args.freq_cutoff,
                          freq_mask_temp=args.freq_mask_temp,
                          freq_reg_weight=args.freq_reg_weight,
                          freq_init_scale=args.freq_init_scale,
                          freq_dropout=args.freq_dropout,
                          freq_mid_ratio=args.freq_mid_ratio,
                          freq_high_ratio=args.freq_high_ratio,
                          fast_branch_mode=args.fast_branch_mode,
                          fast_ema_alpha=args.fast_ema_alpha,
                          fast_residual_scale=args.fast_residual_scale,
                          hhg_mode=args.hhg_mode,
                          hhg_weight=args.hhg_weight,
                          hhg_scale_mode=args.hhg_scale_mode,
                          rhs_mode=args.rhs_mode,
                          history_mask_alpha=args.history_mask_alpha,
                          history_mask_mode=args.history_mask_mode,
                          history_mask_decay=args.history_mask_decay,
                          history_mask_apply=args.history_mask_apply,
                          history_alpha_mode=args.history_alpha_mode,
                          history_dynamic_window=args.history_dynamic_window,
                          history_dynamic_trend_weight=args.history_dynamic_trend_weight,
                          history_rel_validity_scale=args.history_rel_validity_scale,
                          history_prior_power=args.history_prior_power,
                          history_logit_bias_cap=args.history_logit_bias_cap,
                          history_prior_topk=args.history_prior_topk,
                          history_surge_recent_only=args.history_surge_recent_only,
                          local_history_mode=args.local_history_mode,
                          local_recent_window=args.local_recent_window,
                          local_medium_window=args.local_medium_window,
                          local_window_fusion_mode=args.local_window_fusion_mode,
                          local_validity_scale=args.local_validity_scale,
                          local_recent_residual_scale=args.local_recent_residual_scale,
                          dual_scale_div_weight=args.dual_scale_div_weight,
                          local_spec_diff_weight=args.local_spec_diff_weight,
                          local_spec_margin_weight=args.local_spec_margin_weight,
                          local_spec_margin=args.local_spec_margin,
                          use_relation_validity_gate=args.use_relation_validity_gate,
                          relation_validity_weight=args.relation_validity_weight,
                          query_time_emb=args.query_time_emb,
                          query_time_mode=args.query_time_mode,
                          query_interact_mode=args.query_interact_mode,
                          local_time_emb=args.local_time_emb,
                          relation_state_mode=args.relation_state_mode,
                          total_time_steps=len(train_list) + len(valid_list) + len(test_list),
                          dual_rate_sep_weight=args.dual_rate_sep_weight,
                          dual_rate_novelty_weight=args.dual_rate_novelty_weight,
                          dual_rate_compact_weight=args.dual_rate_compact_weight,
                          relation_dyn_align_weight=args.relation_dyn_align_weight,
                          relation_dyn_smooth_weight=args.relation_dyn_smooth_weight,
                          relation_dyn_sep_weight=args.relation_dyn_sep_weight,
                          use_rel_conditioned_gate=args.use_rel_conditioned_gate,
                          rel_gate_weight=args.rel_gate_weight,
                          hard_neg_loss_mode=args.hard_neg_loss_mode,
                          hard_neg_weight=args.hard_neg_weight,
                          hard_neg_margin=args.hard_neg_margin,
                          hard_neg_k=args.hard_neg_k,
                          rl_policy_mode=args.rl_policy_mode,
                          rl_policy_weight=args.rl_policy_weight,
                          rl_policy_temp=args.rl_policy_temp,
                          local_window_policy_mode=args.local_window_policy_mode,
                          local_window_descriptor_mode=args.local_window_descriptor_mode,
                          local_window_policy_weight=args.local_window_policy_weight,
                          local_window_policy_temp=args.local_window_policy_temp,
                          local_window_candidate_span=args.local_window_candidate_span,
                          local_window_adv_mode=args.local_window_adv_mode,
                          local_window_query_context_mode=args.local_window_query_context_mode,
                          local_window_recent_query_context_mode=args.local_window_recent_query_context_mode,
                          local_window_medium_query_context_mode=args.local_window_medium_query_context_mode,
                          local_query_recent_mode=args.local_query_recent_mode,
                          local_query_recent_temp=args.local_query_recent_temp,
                          local_window_role_diversity_weight=args.local_window_role_diversity_weight,
                          local_window_lag_reward_weight=args.local_window_lag_reward_weight,
                          local_window_entropy_weight=args.local_window_entropy_weight,
                          local_window_reward_mode=args.local_window_reward_mode,
                          local_window_margin_reward_weight=args.local_window_margin_reward_weight,
                          local_window_nll_reward_weight=args.local_window_nll_reward_weight,
                          rl_snapshot_k=args.rl_snapshot_k,
                          rl_snapshot_margin_weight=args.rl_snapshot_margin_weight,
                          rl_snapshot_sparse_weight=args.rl_snapshot_sparse_weight)

    if use_cuda:
        torch.cuda.set_device(args.gpu)
        model.cuda()

    if args.add_static_graph:
        static_graph = build_sub_graph(len(static_node_id), num_static_rels, static_triples, use_cuda, args.gpu)

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    if args.test and os.path.exists(model_state_file):
        mrr_raw, mrr_filter, all_mrr_raw, all_mrr_filter = test(model,
                                train_list+valid_list, 
                                test_list, 
                                num_rels, 
                                num_nodes, 
                                use_cuda, 
                                all_ans_list_test, 
                                all_ans_list_r_test, 
                                model_state_file, 
                                static_graph, 
                                "test",
                                eval_epoch=-1)
    elif args.test and not os.path.exists(model_state_file):
        print("--------------{} not exist, Change mode to train and generate stat for testing----------------\n".format(model_state_file))
    else:
        print("----------------------------------------start training----------------------------------------\n")
        best_mrr = 0.0
        his_best = 0
        top_ckpts = []
        for epoch in range(args.n_epochs):
            model.train()
            losses = []
            losses_e = []
            losses_r = []
            losses_static = []

            idx = [_ for _ in range(len(train_list))]

            for train_sample_num in tqdm(idx):
                if train_sample_num == 0: continue
                output = train_list[train_sample_num:train_sample_num+1]
                if train_sample_num - args.train_history_len<0:
                    input_list = train_list[0: train_sample_num]
                else:
                    input_list = train_list[train_sample_num - args.train_history_len:
                                        train_sample_num]

                subgraph_arr = np.load('./data/{}/his_graph_for/train_s_r_{}.npy'.format(args.dataset, train_sample_num))
                subg_snap = build_graph(num_nodes, num_rels, subgraph_arr, use_cuda, args.gpu)   #取出采样子图

                inverse_triples = output[0][:, [2, 1, 0]]
                inverse_triples[:, 1] = inverse_triples[:, 1] + num_rels
                que_pair =  e2r(output[0], num_rels)
                que_pair_inv =  e2r(inverse_triples, num_rels)
                # generate history graph
                history_glist = [build_sub_graph(num_nodes, num_rels, snap, use_cuda, args.gpu) for snap in input_list]
                triples = torch.from_numpy(output[0]).long().cuda()
                inverse_triples = torch.from_numpy(inverse_triples).long().cuda() 
                loss_e_fwd, loss_r_fwd, loss_static_fwd, loss_cl_fwd = model.get_loss(
                    que_pair, subg_snap, train_sample_num, history_glist, triples, static_graph, use_cuda
                )
                forward_loss = loss_e_fwd + loss_static_fwd + loss_cl_fwd
                if args.inv_loss_weight != 0:
                    inv_graph_dir = args.his_graph_inv_dir or './data/{}/his_graph_inv'.format(args.dataset)
                    subgraph_arr_inv = np.load('{}/train_o_r_{}.npy'.format(inv_graph_dir.rstrip('/'), train_sample_num))
                    subg_snap_inv = build_graph(num_nodes, num_rels, subgraph_arr_inv, use_cuda, args.gpu)
                    loss_e_inv, loss_r_inv, loss_static_inv, loss_cl_inv = model.get_loss(
                        que_pair_inv, subg_snap_inv, train_sample_num, history_glist, inverse_triples, static_graph, use_cuda
                    )
                    inverse_loss = loss_e_inv + loss_static_inv + loss_cl_inv
                else:
                    loss_e_inv = loss_r_inv = loss_static_inv = loss_cl_inv = forward_loss.new_tensor(0.0)
                    inverse_loss = forward_loss.new_tensor(0.0)
                loss = forward_loss + args.inv_loss_weight * inverse_loss

                losses.append(loss.item())
                losses_e.append((loss_e_fwd + args.inv_loss_weight * loss_e_inv).item())
                losses_r.append((loss_r_fwd + args.inv_loss_weight * loss_r_inv).item())
                losses_static.append((loss_static_fwd + args.inv_loss_weight * loss_static_inv).item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)  # clip gradients
                optimizer.step()
                optimizer.zero_grad()
                # break
            print("Epoch {:04d} | Ave Loss: {:.4f} | entity-relation-static:{:.4f}-{:.4f}-{:.4f} Best MRR {:.4f} | Model {} "
                  .format(epoch, np.mean(losses), np.mean(losses_e), np.mean(losses_r), np.mean(losses_static), best_mrr, model_name))

            # validation
            if epoch and epoch % args.evaluate_every == 0:
                mrr_raw, mrr_filter, all_mrr_raw, all_mrr_filter = test(model, 
                                    train_list, 
                                    valid_list, 
                                    num_rels, 
                                    num_nodes, 
                                    use_cuda, 
                                    all_ans_list_valid, 
                                    all_ans_list_r_valid, 
                                    model_state_file, 
                                    static_graph, 
                                    mode="train",
                                    eval_epoch=epoch)
                if epoch in save_epoch_set:
                    epoch_ckpt = model_state_file.replace(".pt", ".epoch{}.pt".format(epoch))
                    torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, epoch_ckpt)
                    print("Saved epoch checkpoint:", epoch_ckpt)
                if args.opt_target == "filter":
                    monitor_mrr = float(mrr_filter)
                else:
                    monitor_mrr = float(all_mrr_filter)

                if args.swa_topk > 1 and epoch >= args.swa_start_epoch:
                    should_keep = (len(top_ckpts) < args.swa_topk) or (monitor_mrr > top_ckpts[-1][0])
                    if should_keep:
                        top_ckpts.append((monitor_mrr, epoch, clone_state_dict_to_cpu(model)))
                        top_ckpts.sort(key=lambda x: x[0], reverse=True)
                        if len(top_ckpts) > args.swa_topk:
                            top_ckpts = top_ckpts[:args.swa_topk]
                
                if not args.relation_evaluation:  # entity prediction evalution
                    if monitor_mrr < best_mrr:
                        his_best += 1
                        if epoch >= args.n_epochs:
                            break
                        if his_best >= args.early_stop_patience:
                            break
                    else:
                        his_best=0
                        best_mrr = monitor_mrr
                        torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, model_state_file)
            torch.cuda.empty_cache()

        if args.swa_topk > 1 and len(top_ckpts) >= 2:
            used = min(args.swa_topk, len(top_ckpts))
            avg_state = avg_state_dicts([x[2] for x in top_ckpts[:used]])
            model.load_state_dict(avg_state, strict=True)
            if use_cuda:
                model.cuda(args.gpu)
            torch.save({'state_dict': model.state_dict(), 'epoch': "swa_top{}".format(used)}, model_state_file)
            print("Apply SWA from top checkpoints: {}".format([(round(x[0], 6), x[1]) for x in top_ckpts[:used]]))

        mrr_raw, mrr_filter, all_mrr_raw, all_mrr_filter = test(model, 
                            train_list+valid_list,
                            test_list, 
                            num_rels, 
                            num_nodes, 
                            use_cuda, 
                            all_ans_list_test, 
                            all_ans_list_r_test, 
                            model_state_file, 
                            static_graph, 
                            mode="test",
                            eval_epoch=-1)
    return mrr_raw, mrr_filter, all_mrr_raw, all_mrr_filter


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DyHist')

    parser.add_argument("--gpu", type=int, default=0,
                        help="gpu")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="batch-size")
    parser.add_argument("-d", "--dataset", type=str, default="GDELT",
                        help="dataset to use")
    parser.add_argument("--test", action='store_true', default=False,
                        help="load stat from dir and directly test")
    parser.add_argument("--skip-inv-eval", action='store_true', default=False,
                        help="skip inverse-direction prediction during test; use only when reporting object-side filter metrics")
    parser.add_argument("--fast-infer", action='store_true', default=False,
                        help="disable diagnostic monitors and cache fixed history graphs for inference-time benchmarking")
    parser.add_argument("--model-file", type=str, default="",
                        help="checkpoint path used in test mode or to override save path")
    parser.add_argument("--load-strict", action='store_true', default=False,
                        help="strictly enforce checkpoint key matching when loading model")
    parser.add_argument("--run-analysis", action='store_true', default=False,
                        help="print log info")
    parser.add_argument("--run-statistic", action='store_true', default=False,
                        help="statistic the result")
    parser.add_argument("--multi-step", action='store_true', default=False,
                        help="do multi-steps inference without ground truth")
    parser.add_argument("--topk", type=int, default=10,
                        help="choose top k entities as results when do multi-steps without ground truth")
    parser.add_argument("--add-static-graph",  action='store_true', default=False,
                        help="use the info of static graph")
    parser.add_argument("--no-static-graph", dest="add_static_graph", action="store_false",
                        help="disable the entity-word static graph even if a base config enables it")
    parser.add_argument("--add-rel-word", action='store_true', default=False,
                        help="use words in relaitons")
    parser.add_argument("--relation-evaluation", action='store_true', default=False,
                        help="save model accordding to the relation evalution")
    parser.add_argument("--pre-type",  type=str, default="short",
                        help=["long","short", "all"])
    parser.add_argument("--use-cl",  action='store_true', default=False,
                        help="use the info of  contrastive learning")
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="the temperature of cl")
    parser.add_argument("--variant", type=str, default="base",
                        help="experiment variant name")
    parser.add_argument("--opt-target", type=str, default="all_filter", choices=["filter", "all_filter"],
                        help="metric used for early stopping and model selection")
    parser.add_argument("--inv-loss-weight", type=float, default=1.0,
                        help="weight of inverse-direction training loss")
    parser.add_argument("--his-graph-inv-dir", type=str, default="",
                        help="optional directory for inverse historical graphs; defaults to data/<dataset>/his_graph_inv")
    parser.add_argument("--use-fast-slow-disent", action='store_true', default=False,
                        help="enable fast-slow temporal disentangling")
    parser.add_argument("--fast-window", type=int, default=2,
                        help="number of recent snapshots used as fast branch")
    parser.add_argument("--fast-branch-mode", type=str, default="mean",
                        choices=["mean", "short-long-delta", "window-delta", "window-delta-scaled",
                                 "window-delta-innovation", "window-delta-tanh", "window-delta-norm",
                                 "window-delta-shortmix", "window-delta-latestmix",
                                 "latest-long-delta", "ema-delta", "diff-mean", "learned-lpf-delta",
                                 "hybrid-short-long", "hybrid-latest-long", "hybrid-ema", "hybrid-learned-lpf"],
                        help="definition of the local fast branch: short-long delta or recent-medium window-delta variants")
    parser.add_argument("--fast-ema-alpha", type=float, default=0.7,
                        help="EMA decay for fast-branch-mode=ema-delta; smaller values emphasize newer snapshots")
    parser.add_argument("--fast-residual-scale", type=float, default=0.25,
                        help="scale of high-pass residual added to recent mean for hybrid fast branch modes")
    parser.add_argument("--hhg-mode", type=str, default="none",
                        choices=["none", "local-hyper", "local-hyper-res",
                                 "gcm-bg", "gcm-bg-devgate", "gcm-bg-delta",
                                 "gcm-devgate", "gcm-devdelta", "gcm-devmix"],
                        help="local hybrid hypergraph-graph branch: relation hyperedge aggregation over each local snapshot")
    parser.add_argument("--hhg-weight", type=float, default=0.25,
                        help="residual coefficient for hhg-mode=local-hyper-res")
    parser.add_argument("--hhg-scale-mode", type=str, default="fixed",
                        choices=["fixed", "relation"],
                        help="whether relation hyperedge states use fixed strength or relation-conditioned learned scaling")
    parser.add_argument("--rhs-mode", type=str, default="none",
                        choices=["none", "gate", "residual-gate"],
                        help="query-relevant global history screening")
    parser.add_argument("--history-mask-alpha", type=float, default=0.0,
                        help="CHM-style non-leaking history mask score interpolation weight")
    parser.add_argument("--history-mask-mode", type=str, default="binary",
                        choices=["binary", "count", "log-count", "decay-log-count", "dynamic-frequency", "dynamic-frequency-rel", "dynamic-mix-rel", "temporal-validity-rel", "temporal-validity-mix"],
                        help="history prior construction: occurrence, count, time-decayed count, or dynamic recent-vs-long frequency")
    parser.add_argument("--history-mask-decay", type=float, default=0.25,
                        help="lag decay coefficient for --history-mask-mode decay-log-count")
    parser.add_argument("--history-mask-apply", type=str, default="prob",
                        choices=["prob", "logit", "logit-conf"],
                        help="apply history prior after softmax, before softmax as logit bias, or as uncertainty-gated logit bias")
    parser.add_argument("--history-alpha-mode", type=str, default="fixed",
                        choices=["fixed", "relation"],
                        help="use fixed history prior strength or relation-conditioned learned strength")
    parser.add_argument("--history-dynamic-window", type=int, default=3,
                        help="recent window length for --history-mask-mode dynamic-frequency")
    parser.add_argument("--history-dynamic-trend-weight", type=float, default=0.5,
                        help="weight of recent-vs-long frequency trend bonus for dynamic-frequency prior")
    parser.add_argument("--history-rel-validity-scale", type=float, default=0.5,
                        help="relation-specific temporal validity scale for temporal-validity prior modes")
    parser.add_argument("--history-prior-power", type=float, default=1.0,
                        help="power calibration for history prior distribution; <1 smooths, >1 sharpens")
    parser.add_argument("--history-logit-bias-cap", type=float, default=0.0,
                        help="optional upper cap for logit-level history bias; 0 disables capping")
    parser.add_argument("--history-prior-topk", type=int, default=0,
                        help="keep only top-k history prior candidates per query; 0 disables restriction")
    parser.add_argument("--history-surge-recent-only", action="store_true",
                        help="restrict dynamic surge bonus to candidates that appear in the recent window")
    parser.add_argument("--cl-mode", type=str, default="contrastive",
                        choices=["contrastive", "dslen", "temporal-consistency"],
                        help="contrastive objective: standard, dual-scale branch, or adjacent-snapshot temporal consistency")
    parser.add_argument("--cl-temporal-span", type=int, default=2,
                        help="number of adjacent local snapshot pairs used by cl-mode=temporal-consistency")
    parser.add_argument("--hard-neg-loss-mode", type=str, default="none",
                        choices=["none", "top", "history", "mixed"],
                        help="auxiliary hard-negative margin loss: use top-score negatives, history-supported negatives, or both")
    parser.add_argument("--hard-neg-weight", type=float, default=0.0,
                        help="weight of the auxiliary hard-negative margin loss")
    parser.add_argument("--hard-neg-margin", type=float, default=0.2,
                        help="required score gap between the true target and hard negatives")
    parser.add_argument("--hard-neg-k", type=int, default=8,
                        help="number of hard negatives sampled per query for margin loss")
    parser.add_argument("--rl-policy-mode", type=str, default="none",
                        choices=["none", "neg-bandit", "snapshot-topk"],
                        help="optional RL policy over hard-negative source selection")
    parser.add_argument("--rl-policy-weight", type=float, default=0.0,
                        help="policy-gradient loss weight for the RL policy")
    parser.add_argument("--rl-policy-temp", type=float, default=1.0,
                        help="sampling temperature for the RL policy")
    parser.add_argument("--local-window-policy-mode", type=str, default="none",
                        choices=["none",
                                 "semantic-rl", "semantic-rl-query",
                                 "semantic-rl-single", "semantic-rl-query-single",
                                 "heuristic-topk", "heuristic-topk-single",
                                 "random", "random-single",
                                 "semantic-topk", "semantic-topk-query",
                                 "semantic-topk-single", "semantic-topk-query-single"],
                        help="semantic routing policy for assigning local snapshots into medium/background and recent/trigger windows")
    parser.add_argument("--local-window-descriptor-mode", type=str, default="full",
                        choices=["full", "time-only", "q-shuf", "r-shuf"],
                        help="perturb query-aware descriptor inputs for local-window policy analysis")
    parser.add_argument("--local-window-policy-weight", type=float, default=0.0,
                        help="policy-gradient loss weight for semantic local-window routing")
    parser.add_argument("--local-window-policy-temp", type=float, default=1.0,
                        help="sampling temperature for semantic local-window routing")
    parser.add_argument("--local-window-candidate-span", type=int, default=0,
                        help="number of latest local snapshots exposed to semantic routing; 0 means use the full available history")
    parser.add_argument("--local-window-adv-mode", type=str, default="ema",
                        choices=["ema", "ema-zscore"],
                        help="advantage estimation for semantic local-window routing: EMA baseline only, or EMA plus running-variance normalization")
    parser.add_argument("--local-window-query-context-mode", type=str, default="mean",
                        choices=["mean", "max", "top2mean", "top3mean"],
                        help="how query-aware local-window routing summarizes the current query set: batch mean, top-1 proxy, or top-k averaged query alignment")
    parser.add_argument("--local-window-recent-query-context-mode", type=str, default="shared",
                        choices=["shared", "mean", "max", "top2mean", "top3mean"],
                        help="optional recent-window override for query-aware routing; shared means reuse --local-window-query-context-mode")
    parser.add_argument("--local-window-medium-query-context-mode", type=str, default="shared",
                        choices=["shared", "mean", "max", "top2mean", "top3mean"],
                        help="optional medium-window override for query-aware routing; shared means reuse --local-window-query-context-mode")
    parser.add_argument("--local-query-recent-mode", type=str, default="none",
                        choices=["none", "softmax", "top1", "top2"],
                        help="use per-query trigger aggregation inside the recent window while keeping the medium window batch-level")
    parser.add_argument("--local-query-recent-temp", type=float, default=1.0,
                        help="temperature for per-query trigger aggregation inside the recent window")
    parser.add_argument("--local-window-role-diversity-weight", type=float, default=0.0,
                        help="reward bonus weight encouraging the two semantic windows to capture different descriptor profiles")
    parser.add_argument("--local-window-lag-reward-weight", type=float, default=0.0,
                        help="reward bonus weight encouraging the support/background window to stay older than the trigger window")
    parser.add_argument("--local-window-entropy-weight", type=float, default=0.01,
                        help="entropy bonus weight for semantic local-window routing")
    parser.add_argument("--local-window-reward-mode", type=str, default="nll",
                        choices=["nll", "margin", "hybrid"],
                        help="reward used by semantic local-window routing: negative NLL, ranking margin, or their hybrid")
    parser.add_argument("--local-window-margin-reward-weight", type=float, default=1.0,
                        help="weight of the ranking-margin term in semantic local-window routing reward")
    parser.add_argument("--local-window-nll-reward-weight", type=float, default=1.0,
                        help="weight of the negative-NLL term in semantic local-window routing reward")
    parser.add_argument("--rl-snapshot-k", type=int, default=3,
                        help="number of local history snapshots selected by RL snapshot-topk policy")
    parser.add_argument("--rl-snapshot-margin-weight", type=float, default=1.0,
                        help="weight of the positive-vs-hardest-negative gap term in the RL snapshot reward")
    parser.add_argument("--rl-snapshot-sparse-weight", type=float, default=0.0,
                        help="sparsity penalty weight in the RL snapshot reward")
    parser.add_argument("--local-history-mode", type=str, default="base",
                        choices=["base", "dual-window", "validity-gate", "medium-anchor", "transition-gate", "temporal-diff", "recent-only", "medium-only"],
                        help="how to construct the final local-history summary from multiple snapshots")
    parser.add_argument("--local-recent-window", type=int, default=3,
                        help="recent window size for local-history-mode=dual-window")
    parser.add_argument("--local-medium-window", type=int, default=4,
                        help="medium window size for local-history-mode=dual-window")
    parser.add_argument("--local-window-fusion-mode", type=str, default="gate",
                        choices=["gate", "mean"],
                        help="how to fuse recent and medium windows after intra-window aggregation")
    parser.add_argument("--local-validity-scale", type=float, default=4.0,
                        help="logit scale for local-history-mode=validity-gate")
    parser.add_argument("--local-recent-residual-scale", type=float, default=0.5,
                        help="maximum residual contribution of recent context for local-history-mode=medium-anchor")
    parser.add_argument("--dual-scale-div-weight", type=float, default=0.0,
                        help="lightweight diversity loss between recent and medium local-history branches")
    parser.add_argument("--local-spec-diff-weight", type=float, default=0.0,
                        help="penalize excessive cosine overlap between recent and medium local-history branches")
    parser.add_argument("--local-spec-margin-weight", type=float, default=0.0,
                        help="margin-based specialization loss: each branch should be closer to its own temporal anchor than to the other window anchor")
    parser.add_argument("--local-spec-margin", type=float, default=0.1,
                        help="margin used by --local-spec-margin-weight")
    parser.add_argument("--use-relation-validity-gate", action="store_true",
                        help="bias recent/medium local fusion using relation temporal validity")
    parser.add_argument("--relation-validity-weight", type=float, default=0.0,
                        help="strength of relation temporal validity bias on local dual-window fusion")
    parser.add_argument("--no-query-time-emb", dest="query_time_emb", action="store_false",
                        help="disable current-lag query time embedding; by default train/test both use it")
    parser.set_defaults(query_time_emb=True)
    parser.add_argument("--query-time-mode", type=str, default="bias",
                        choices=["bias", "abs", "abs-norm"],
                        help="query time branch: learned bias only, absolute time index, or normalized absolute time index")
    parser.add_argument("--query-interact-mode", type=str, default="concat",
                        choices=["concat", "concat-prod", "concat-prod-diff", "film", "pair-gate", "film-prod"],
                        help="query construction from entity and relation: plain concat, multiplicative interaction, FiLM modulation, or gated fusion")
    parser.add_argument("--no-local-time-emb", dest="local_time_emb", action="store_false",
                        help="disable relative-time concatenation inside the local history branch")
    parser.set_defaults(local_time_emb=True)
    parser.add_argument("--relation-state-mode", type=str, default="time-gate",
                        choices=["time-gate", "context-only", "base-only", "gru"],
                        help="how to construct relation states after aggregating entities by relation")
    parser.add_argument("--disent-weight", type=float, default=0.0,
                        help="weight of fast-slow disentangling regularizer")
    parser.add_argument("--dual-rate-sep-weight", type=float, default=0.0,
                        help="explicit separation loss between slow background and fast residual")
    parser.add_argument("--dual-rate-novelty-weight", type=float, default=0.0,
                        help="align fast gate intensity with recent temporal novelty")
    parser.add_argument("--dual-rate-compact-weight", type=float, default=0.0,
                        help="penalize unnecessary fast injection on temporally stable entities")
    parser.add_argument("--relation-dyn-align-weight", type=float, default=0.0,
                        help="align relation dynamic residual magnitude with recent relation-state change intensity")
    parser.add_argument("--relation-dyn-smooth-weight", type=float, default=0.0,
                        help="penalize large relation-state jumps for temporally stable relations")
    parser.add_argument("--relation-dyn-sep-weight", type=float, default=0.0,
                        help="encourage relation dynamic residual to be non-redundant with the base relation embedding")
    parser.add_argument("--use-rel-conditioned-gate", action="store_true",
                        help="condition the fast/slow fusion gate on the current query relation summary")
    parser.add_argument("--rel-gate-weight", type=float, default=0.0,
                        help="strength of query-relation conditioning bias injected into the fast/slow gate logits")
    parser.add_argument("--dual-rate-mode", type=str, default="full",
                        choices=["full", "long-only", "short-only", "add", "disjoint"],
                        help="fast/slow redundancy ablation: full gate, long only, short only, no-fusion add, or disjoint long/short inputs")
    parser.add_argument("--source-mode", type=str, default="decoder-fixed",
                        choices=["decoder-fixed", "local-only", "global-only", "fixed", "source-gate", "global-delta",
                                 "global-residual", "global-residual-gate"],
                        help="global/local source fusion: original decoder fixed weight, local only, global only, fixed pre-fusion, learned source gate, or global plus local delta")
    parser.add_argument("--decoder-head-mode", type=str, default="fixed",
                        choices=["fixed", "rel-gate", "pair-gate", "residual-gate"],
                        help="decoder-side fusion mode for local and historical head embeddings")
    parser.add_argument("--decoder-bank-mode", type=str, default="local-only",
                        choices=["local-only", "fixed-mix", "residual-mix"],
                        help="decoder-side candidate bank built from local embeddings only or local-history mixtures")
    parser.add_argument("--decoder-residual-scale", type=float, default=0.25,
                        help="residual scale for decoder residual head fusion and residual candidate bank")
    parser.add_argument("--global-mode", type=str, default="none",
                        choices=["none", "time-decay", "time-decay-mix"],
                        help="lightweight global branch correction: original sampled global graph, decayed per-snapshot global, or decayed/global mix")
    parser.add_argument("--global-decay-alpha", type=float, default=0.3,
                        help="exponential time-decay strength for per-snapshot global history; larger means older snapshots contribute less")
    parser.add_argument("--global-mix-weight", type=float, default=1.0,
                        help="weight of time-decayed global summary when global-mode=time-decay-mix")
    parser.add_argument("--global-residual-weight", type=float, default=0.15,
                        help="maximum/fixed residual coefficient for source-mode global-residual or global-residual-gate")
    parser.add_argument("--freq-decomp-mode", type=str, default="none",
                        choices=["none", "fixed", "learned", "hybrid", "enhance", "multiband"],
                        help="frequency-domain local dual-rate decomposition: fixed low-pass, learnable mask, or hybrid low-frequency/local summary")
    parser.add_argument("--freq-cutoff", type=int, default=1,
                        help="largest Fourier bin treated as low frequency for fixed mode and learned-mask initialization")
    parser.add_argument("--freq-mask-temp", type=float, default=1.0,
                        help="temperature for learnable Fourier low-frequency mask")
    parser.add_argument("--freq-reg-weight", type=float, default=0.0,
                        help="regularization weight for learnable Fourier mask monotonicity/binarity")
    parser.add_argument("--freq-init-scale", type=float, default=3.0,
                        help="initial sharpness of learnable Fourier low-frequency mask around freq-cutoff")
    parser.add_argument("--freq-dropout", type=float, default=0.1,
                        help="dropout used in FFT enhancement and temporal frequency pooling")
    parser.add_argument("--freq-mid-ratio", type=float, default=0.35,
                        help="low/mid boundary ratio for multiband FFT mode")
    parser.add_argument("--freq-high-ratio", type=float, default=0.75,
                        help="mid/high boundary ratio for multiband FFT mode")
    parser.add_argument("--use-rel-hyper", action='store_true', default=False,
                        help="enable lightweight relation-hyperedge aggregation")
    parser.add_argument("--rel-hyper-temp", type=float, default=1.0,
                        help="temperature of relation-hyperedge attention")
    parser.add_argument("--gate-placement", type=str, default="fusion", choices=["fusion", "delta", "inject"],
                        help="where gate is applied: fast-slow fusion, fast residual delta, or history-structure injection")
    parser.add_argument("--gate-temp", type=float, default=1.0,
                        help="temperature for fast-slow query-conditioned gate")
    parser.add_argument("--gate-sparse-weight", type=float, default=0.0,
                        help="weight of gate sparsity regularizer g*(1-g)")
    parser.add_argument("--gate-mid-weight", type=float, default=0.0,
                        help="weight of middle-band penalty for gate values around 0.5")
    parser.add_argument("--use-sparse-snapshot-gate", action='store_true', default=False,
                        help="enable sparse gate for cross-snapshot attention aggregation")
    parser.add_argument("--snapshot-gate-mode", type=str, default="soft", choices=["soft", "topk"],
                        help="sparse snapshot gate mode")
    parser.add_argument("--snapshot-gate-temp", type=float, default=1.0,
                        help="temperature of sparse snapshot gate")
    parser.add_argument("--snapshot-topk", type=int, default=3,
                        help="top-k snapshots kept when snapshot-gate-mode=topk")
    parser.add_argument("--snapshot-sparse-weight", type=float, default=0.0,
                        help="regularization weight for snapshot gate sparsity")
    # configuration for encoder RGCN stat
    parser.add_argument("--weight", type=float, default=1,
                        help="weight of static constraint")
    parser.add_argument("--pre-weight", type=float, default=0.7,
                        help="weight of entity prediction task")
    parser.add_argument("--discount", type=float, default=1,
                        help="discount of weight of static constraint")
    parser.add_argument("--angle", type=int, default=10,
                        help="evolution speed")
    parser.add_argument("--encoder", type=str, default="uvrgcn", # {uvrgcn,kbat,compgcn}
                        help="method of encoder")
    parser.add_argument("--opn", type=str, default="sub",
                        help="opn of compgcn")
    parser.add_argument("--aggregation", type=str, default="none",
                        help="method of aggregation")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="dropout probability")
    parser.add_argument("--skip-connect", action='store_true', default=False,
                        help="whether to use skip connect in a RGCN Unit")
    parser.add_argument("--n-hidden", type=int, default=200,
                        help="number of hidden units")
    

    parser.add_argument("--n-bases", type=int, default=100,
                        help="number of weight blocks for each relation")
    parser.add_argument("--n-basis", type=int, default=100,
                        help="number of basis vector for compgcn")
    parser.add_argument("--n-layers", type=int, default=2,
                        help="number of propagation rounds")
    parser.add_argument("--self-loop", action='store_true', default=True,
                        help="perform layer normalization in every layer of gcn ")
    parser.add_argument("--layer-norm", action='store_true', default=False,
                        help="perform layer normalization in every layer of gcn ")
    parser.add_argument("--relation-prediction", action='store_true', default=False,
                        help="add relation prediction loss")
    parser.add_argument("--entity-prediction", action='store_true', default=True,
                        help="add entity prediction loss")
    parser.add_argument("--split_by_relation", action='store_true', default=False,
                        help="do relation prediction")

    # configuration for stat training
    parser.add_argument("--n-epochs", type=int, default=500,
                        help="number of minimum training epochs on each time step")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="learning rate")
    parser.add_argument("--grad-norm", type=float, default=1.0,
                        help="norm to clip gradient to")

    # configuration for evaluating
    parser.add_argument("--evaluate-every", type=int, default=1,
                        help="perform evaluation every n epochs")
    parser.add_argument("--early-stop-patience", type=int, default=5,
                        help="stop training after N non-improving validations")
    parser.add_argument("--swa-topk", type=int, default=1,
                        help="average top-k validation checkpoints before final test (1 to disable)")
    parser.add_argument("--swa-start-epoch", type=int, default=1,
                        help="start collecting SWA candidates from this epoch")
    parser.add_argument("--seed", type=int, default=3407,
                        help="global random seed")
    parser.add_argument("--save-epoch-list", type=str, default="",
                        help="comma-separated epochs to export checkpoints (e.g. 12,16,17,18)")
    parser.add_argument("--eval-jsonl", type=str, default="",
                        help="optional path to append eval metrics as JSONL")
    parser.add_argument("--eval-rel-topk", type=int, default=8,
                        help="top-k relation buckets to report in gate monitor")

    # configuration for decoder
    parser.add_argument("--decoder", type=str, default="convtranse",
                        help="method of decoder")
    parser.add_argument("--input-dropout", type=float, default=0.2,
                        help="input dropout for decoder ")
    parser.add_argument("--hidden-dropout", type=float, default=0.2,
                        help="hidden dropout for decoder")
    parser.add_argument("--feat-dropout", type=float, default=0.2,
                        help="feat dropout for decoder")

    # configuration for sequences stat
    parser.add_argument("--train-history-len", type=int, default=10,
                        help="history length")
    parser.add_argument("--test-history-len", type=int, default=20,
                        help="history length for test")
    parser.add_argument("--dilate-len", type=int, default=1,
                        help="dilate history graph")


    args = parser.parse_args()
    print(args)
    args.__dict__["test_history_len"] = args.__dict__["train_history_len"]
    set_all_seeds(args.seed)

    run_experiment(args)



