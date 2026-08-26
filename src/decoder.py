import random

from torch.nn import functional as F
import torch
from torch.nn.parameter import Parameter
import math
import os
path_dir = os.getcwd()

class ConvTransR(torch.nn.Module):
    def __init__(self, num_relations, embedding_dim, input_dropout=0, hidden_dropout=0, feature_map_dropout=0, channels=50, kernel_size=3, use_bias=True):
        super(ConvTransR, self).__init__()
        self.inp_drop = torch.nn.Dropout(input_dropout)
        self.hidden_drop = torch.nn.Dropout(hidden_dropout)
        self.feature_map_drop = torch.nn.Dropout(feature_map_dropout)
        self.loss = torch.nn.BCELoss()

        self.conv1 = torch.nn.Conv1d(2, channels, kernel_size, stride=1,
                               padding=int(math.floor(kernel_size / 2)))  # kernel size is odd, then padding = math.floor(kernel_size/2)
        self.bn0 = torch.nn.BatchNorm1d(2)
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.bn2 = torch.nn.BatchNorm1d(embedding_dim)
        self.register_parameter('b', Parameter(torch.zeros(num_relations*2)))
        self.fc = torch.nn.Linear(embedding_dim * channels, embedding_dim)
        self.bn3 = torch.nn.BatchNorm1d(embedding_dim)
        # self.bn4 = torch.nn.BatchNorm1d(Config.embedding_dim)
        self.bn_init = torch.nn.BatchNorm1d(embedding_dim)

    def forward(self, embedding, emb_rel, triplets, nodes_id=None, mode="train", negative_rate=0):

        # e1_embedded_all = F.tanh(embedding)
        e1_embedded_all = embedding
        batch_size = len(triplets)
        # if mode=="train":
        e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
        e2_embedded = e1_embedded_all[triplets[:, 2]].unsqueeze(1)
        # else:
        #     e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
        #     e2_embedded = e1_embedded_all[triplets[:, 2]].unsqueeze(1)
        stacked_inputs = torch.cat([e1_embedded, e2_embedded], 1)
        stacked_inputs = self.bn0(stacked_inputs)
        x = self.inp_drop(stacked_inputs)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        x = self.hidden_drop(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = torch.mm(x, emb_rel.transpose(1, 0))
        return x


class ConvTransE(torch.nn.Module):
    def __init__(self, num_entities, embedding_dim, input_dropout=0, hidden_dropout=0, feature_map_dropout=0, channels=50, kernel_size=3, use_bias=True):

        super(ConvTransE, self).__init__()
        # 初始化relation embeddings
        # self.emb_rel = torch.nn.Embedding(num_relations, embedding_dim, padding_idx=0)

        self.inp_drop = torch.nn.Dropout(input_dropout)
        self.hidden_drop = torch.nn.Dropout(hidden_dropout)
        self.feature_map_drop = torch.nn.Dropout(feature_map_dropout)
        self.loss = torch.nn.BCELoss()

        self.conv1 = torch.nn.Conv1d(2, channels, kernel_size, stride=1,
                               padding=int(math.floor(kernel_size / 2)))  # kernel size is odd, then padding = math.floor(kernel_size/2)
        self.bn0 = torch.nn.BatchNorm1d(2)
        self.bn1 = torch.nn.BatchNorm1d(channels)
        self.bn2 = torch.nn.BatchNorm1d(embedding_dim)
        self.register_parameter('b', Parameter(torch.zeros(num_entities)))
        self.fc = torch.nn.Linear(embedding_dim * channels, embedding_dim)
        self.bn3 = torch.nn.BatchNorm1d(embedding_dim)
        self.bn_init = torch.nn.BatchNorm1d(embedding_dim)

    def forward(
        self,
        embedding,
        emb_rel,
        triplets,
        his_emb,
        pre_weight,
        pre_type,
        partial_embeding=None,
        decoder_head_mode="fixed",
        decoder_bank_mode="local-only",
        decoder_residual_scale=0.25,
        rel_gate_layer=None,
        pair_gate_layer=None,
    ):
        # e1_embedded_all = embedding
        batch_size = len(triplets)
        if pre_type =="all":
            e1_embedded_all = F.tanh(embedding)
            embedded_his = F.tanh(his_emb)
            e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
            e1_his_embedded = embedded_his[triplets[:, 0]].unsqueeze(1)
        else:
            e1_embedded_all = F.tanh(embedding)
            embedded_his = F.tanh(his_emb)
            e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
            e1_his_embedded = embedded_his[triplets[:, 0]].unsqueeze(1)
        rel_embedded = emb_rel[triplets[:, 1]].unsqueeze(1)
        if decoder_head_mode == "fixed":
            e1_embed = pre_weight * e1_embedded + (1 - pre_weight) * e1_his_embedded
        elif decoder_head_mode == "rel-gate":
            if rel_gate_layer is None:
                raise ValueError("rel_gate_layer is required for decoder_head_mode=rel-gate")
            gate = torch.sigmoid(rel_gate_layer(rel_embedded.squeeze(1))).view(batch_size, 1, 1)
            e1_embed = gate * e1_embedded + (1.0 - gate) * e1_his_embedded
        elif decoder_head_mode == "pair-gate":
            if pair_gate_layer is None:
                raise ValueError("pair_gate_layer is required for decoder_head_mode=pair-gate")
            gate_inp = torch.cat(
                [e1_embedded.squeeze(1), e1_his_embedded.squeeze(1), rel_embedded.squeeze(1)], dim=1
            )
            gate = torch.sigmoid(pair_gate_layer(gate_inp)).view(batch_size, 1, 1)
            e1_embed = gate * e1_embedded + (1.0 - gate) * e1_his_embedded
        elif decoder_head_mode == "residual-gate":
            if pair_gate_layer is None:
                raise ValueError("pair_gate_layer is required for decoder_head_mode=residual-gate")
            gate_inp = torch.cat(
                [e1_embedded.squeeze(1), e1_his_embedded.squeeze(1), rel_embedded.squeeze(1)], dim=1
            )
            gate = torch.sigmoid(pair_gate_layer(gate_inp)).view(batch_size, 1, 1)
            e1_embed = e1_embedded + decoder_residual_scale * gate * (e1_his_embedded - e1_embedded)
        else:
            raise ValueError("Unknown decoder_head_mode: {}".format(decoder_head_mode))
        stacked_inputs = torch.cat([e1_embed, rel_embedded], 1)
        stacked_inputs = self.bn0(stacked_inputs)
        x = self.inp_drop(stacked_inputs)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        x = self.hidden_drop(x)
        if batch_size > 1:
            x = self.bn2(x)
        x = F.relu(x)
        cl_x = x
        if decoder_bank_mode == "local-only":
            candidate_bank = e1_embedded_all
        elif decoder_bank_mode == "fixed-mix":
            candidate_bank = pre_weight * e1_embedded_all + (1 - pre_weight) * embedded_his
        elif decoder_bank_mode == "residual-mix":
            candidate_bank = e1_embedded_all + decoder_residual_scale * (embedded_his - e1_embedded_all)
        else:
            raise ValueError("Unknown decoder_bank_mode: {}".format(decoder_bank_mode))
        if partial_embeding is None:
            x = torch.mm(x, candidate_bank.transpose(1, 0))
        else:
            x = torch.mm(x, partial_embeding.transpose(1, 0))
        return x, cl_x

    def forward_slow(self, embedding, emb_rel, triplets):

        e1_embedded_all = F.tanh(embedding)
        # e1_embedded_all = embedding
        batch_size = len(triplets)
        e1_embedded = e1_embedded_all[triplets[:, 0]].unsqueeze(1)
        # translate to sub space
        # e1_embedded = torch.matmul(e1_embedded, sub_trans)
        rel_embedded = emb_rel[triplets[:, 1]].unsqueeze(1)
        stacked_inputs = torch.cat([e1_embedded, rel_embedded], 1)
        stacked_inputs = self.bn0(stacked_inputs)
        x = self.inp_drop(stacked_inputs)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feature_map_drop(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        x = self.hidden_drop(x)
        if batch_size > 1:
            x = self.bn2(x)
        x = F.relu(x)
        e2_embedded = e1_embedded_all[triplets[:, 2]]
        score = torch.sum(torch.mul(x, e2_embedded), dim=1)
        pred = score
        return pred
