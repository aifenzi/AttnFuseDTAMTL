import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_max_pool as gmp
import math


# =============================================================================
# 辅助模块：位置编码 & 图自注意力
# =============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class GraphSelfAttentionLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

    def forward(self, x_padded, padding_mask):
        return self.transformer_encoder(src=x_padded, src_key_padding_mask=padding_mask)


class AttentionFusion(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, Q, K, V, K_padding_mask=None):
        Q = Q.unsqueeze(1)
        attn_output, _ = self.multihead_attn(query=Q, key=K, value=V, key_padding_mask=K_padding_mask)
        return self.layer_norm(attn_output.squeeze(1))


# =============================================================================
# 核心模块 1：双路蛋白质编码器
# =============================================================================
class UpgradedProteinEncoder(nn.Module):
    def __init__(self, Protein_Features, Embed_dim, Final_dim, num_heads, dropout=0.1):
        super().__init__()
        self.Protein_Embed = nn.Embedding(Protein_Features + 1, Embed_dim, padding_idx=0)
        self.positional_encoding = PositionalEncoding(Embed_dim, dropout)

        self.local_motif_conv = nn.Conv1d(
            in_channels=Embed_dim, out_channels=Embed_dim, kernel_size=3, padding=1, groups=Embed_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=Embed_dim, nhead=num_heads, dim_feedforward=Embed_dim * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

        self.output_layer = nn.Sequential(
            nn.LayerNorm(Embed_dim),
            nn.Linear(Embed_dim, Final_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )

    def forward(self, data):
        target = data.target
        padding_mask = (target == 0)

        Embed = self.Protein_Embed(target)
        Embed_pe = self.positional_encoding(Embed)

        global_features = self.transformer_encoder(src=Embed_pe, src_key_padding_mask=padding_mask)

        local_features = Embed.transpose(1, 2)
        local_features = self.local_motif_conv(local_features).transpose(1, 2)

        fused_seq_features = global_features + local_features

        mask_expanded = (~padding_mask).unsqueeze(-1).float()
        sum_embeddings = torch.sum(fused_seq_features * mask_expanded, dim=1)
        sum_mask = torch.sum(mask_expanded, dim=1).clamp(min=1e-9)
        mean_vector = sum_embeddings / sum_mask

        return self.output_layer(mean_vector)


# =============================================================================
# 核心模块 2：CSP跨阶段图神经网络编码器 (药物)
# =============================================================================
class CSPGraphBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        half_channels = out_channels // 2
        self.reduce_conv1 = nn.Linear(in_channels, half_channels)
        self.reduce_conv2 = nn.Linear(in_channels, half_channels)

        self.gcn1 = GCNConv(half_channels, half_channels)
        self.gcn2 = GCNConv(half_channels, half_channels)

        self.fuse = nn.Linear(half_channels * 2, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU()

    def forward(self, x, edge_index):
        x_route1 = self.act(self.reduce_conv1(x))
        x_route2 = self.act(self.reduce_conv2(x))
        x_route2 = self.act(self.gcn1(x_route2, edge_index))
        x_route2 = self.act(self.gcn2(x_route2, edge_index))

        x_fused = torch.cat([x_route1, x_route2], dim=-1)
        return self.act(self.bn(self.fuse(x_fused)))


class UpgradedDrugEncoder(nn.Module):
    def __init__(self, Drug_Features, dropout, Final_dim, num_heads):
        super().__init__()
        self.stem = nn.Linear(Drug_Features, 128)
        self.block1 = CSPGraphBlock(128, 256)
        self.block2 = CSPGraphBlock(256, 512)

        self.Attn_Map = nn.Linear(512, Final_dim)
        self.self_attn = GraphSelfAttentionLayer(Final_dim, num_heads, dropout)

        self.Drug_FCs = nn.Sequential(
            nn.Linear(512, 512), nn.SiLU(), nn.Dropout(dropout), nn.Linear(512, Final_dim)
        )

    def _to_padded_sequence(self, node_features, num_nodes, max_nodes):
        split_features = torch.split(node_features, num_nodes.tolist())
        padded_features = torch.zeros(len(num_nodes), max_nodes, node_features.size(-1), dtype=node_features.dtype,
                                      device=node_features.device)
        mask = torch.ones(len(num_nodes), max_nodes, dtype=torch.bool, device=node_features.device)
        for i, features in enumerate(split_features):
            L = features.size(0)
            padded_features[i, :L, :] = features
            mask[i, :L] = False
        return padded_features, mask

    def forward(self, data):
        x, edge_index, batch, num_nodes = data.x, data.edge_index, data.batch, data.c_size
        max_nodes = max(num_nodes)

        x = F.silu(self.stem(x))
        x = self.block1(x, edge_index)
        x = self.block2(x, edge_index)

        node_features_mapped = self.Attn_Map(x)
        node_features_padded_raw, K_padding_mask = self._to_padded_sequence(node_features_mapped, num_nodes, max_nodes)
        node_features_for_cross_attn = self.self_attn(node_features_padded_raw, K_padding_mask)

        x_drug_pooled = gmp(x, batch)
        drug_vector = self.Drug_FCs(x_drug_pooled)

        return drug_vector, node_features_for_cross_attn, K_padding_mask


# =============================================================================
# 差异化预测头 (Heads)
# =============================================================================
class DTA_Head(torch.nn.Module):
    def __init__(self, input_dim, n_output, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, n_output)
        )

    def forward(self, x): return self.net(x)


class DTI_Head(torch.nn.Module):
    def __init__(self, input_dim, n_output, dropout):
        super().__init__()
        self.gate = nn.Linear(input_dim, input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(128, n_output), nn.Sigmoid()
        )

    def forward(self, x):
        gated_x = x * torch.sigmoid(self.gate(x))
        return self.net(gated_x)


class Property_Head(torch.nn.Module):
    def __init__(self, drug_dim, n_output, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(drug_dim, 256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, n_output)
        )

    def forward(self, x): return self.net(x)


# =============================================================================
# =============================================================================
# 变体 6: AttnFuseDTAMTL (主模型：完整架构升级版)
# 包含：任务特定特征解耦路由 (Task-specific Decoupling) + 门控自适应融合 (Gated Fusion)
# =============================================================================
class AttnFuseDTAMTL(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):  # 确保 num_properties 对应你的数据集
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        # 1. 基础编码器
        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)

        # 2. 细粒度跨模态注意力融合
        self.attn_fusion = AttentionFusion(self.output_dim, self.num_attention_heads, self.dropout)

        # =====================================================================
        # 创新点 A: 特征解耦路由层 (解决多任务负迁移，隔离梯度)
        # =====================================================================
        self.dta_drug_proj = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.SiLU()
        )
        self.prop_drug_proj = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim),
            nn.SiLU()
        )

        # =====================================================================
        # 创新点 B: 门控自适应融合机制 (回应导师要求，替代传统的晚期融合)
        # =====================================================================
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.output_dim * 3, self.output_dim * 3),
            nn.Sigmoid()  # 产生 0-1 的融合权重
        )

        # 3. 预测头
        self.dta_head = DTA_Head(self.output_dim * 3, 1, self.dropout)
        self.dti_head = DTI_Head(self.output_dim, 1, self.dropout)
        self.prop_head = Property_Head(self.output_dim, num_properties, self.dropout)

        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, data):
        # 1. 独立特征提取
        drug_vector, node_features_padded, K_padding_mask = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        # 2. 跨模态交互提取局部特征
        fused_features = self.attn_fusion(
            Q=protein_vector, K=node_features_padded, V=node_features_padded, K_padding_mask=K_padding_mask
        )

        # 3. 任务特定特征路由 (Task-Specific Routing) - 斩断梯度冲突
        drug_for_dta = self.dta_drug_proj(drug_vector)
        drug_for_prop = self.prop_drug_proj(drug_vector)

        # 4. 门控自适应融合 (Gated Adaptive Fusion) - 创新融合策略
        raw_concat = torch.cat([fused_features, drug_for_dta, protein_vector], dim=1)
        # 模型自适应计算每个特征通道的重要性
        gate_weight = self.fusion_gate(raw_concat)
        # 真正的融合：按通道重要性进行加权
        gated_dta_input = raw_concat * gate_weight

        # 5. 各分支独立预测
        pred_dta = self.dta_head(gated_dta_input)
        pred_dti = self.dti_head(fused_features)
        pred_prop = self.prop_head(drug_for_prop)  # 理化性质只吃纯粹的药物特征

        return pred_dta, pred_dti, pred_prop

    def compute_mtl_loss(self, loss_dta, loss_dti, loss_prop):
        # 注意：如果你发现跑起来之后 DTA MSE 依然降不下去，
        # 直接把这里改成 return loss_dta + loss_dti + loss_prop 试试，排除不确定性权重的影响。
        precision1 = torch.exp(-self.log_vars[0])
        loss1 = precision1 * loss_dta + self.log_vars[0]

        precision2 = torch.exp(-self.log_vars[1])
        loss2 = precision2 * loss_dti + self.log_vars[1]

        precision3 = torch.exp(-self.log_vars[2])
        loss3 = precision3 * loss_prop + self.log_vars[2]

        return loss1 + loss2 + loss3


# =============================================================================
# 变体 1: ST_Base (单任务基线)
# =============================================================================
class ST_Base(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)

        self.dta_head = DTA_Head(self.output_dim * 2, 1, self.dropout)

    def forward(self, data):
        drug_vector, _, _ = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        concat_feat = torch.cat([drug_vector, protein_vector], dim=1)
        pred_dta = self.dta_head(concat_feat)

        return pred_dta, None, None

    def compute_mtl_loss(self, loss_dta, loss_dti=None, loss_prop=None):
        return loss_dta


# =============================================================================
# 变体 2: MTL_Coupled (耦合多任务)
# =============================================================================
class MTL_Coupled(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)
        self.attn_fusion = AttentionFusion(self.output_dim, self.num_attention_heads, self.dropout)

        shared_dim = self.output_dim * 3

        self.dta_head = DTA_Head(shared_dim, 1, self.dropout)
        self.dti_head = DTI_Head(shared_dim, 1, self.dropout)
        self.prop_head = Property_Head(shared_dim, num_properties, self.dropout)

    def forward(self, data):
        drug_vector, node_features_padded, K_padding_mask = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        fused_features = self.attn_fusion(
            Q=protein_vector, K=node_features_padded, V=node_features_padded, K_padding_mask=K_padding_mask
        )

        shared_feat = torch.cat([fused_features, drug_vector, protein_vector], dim=1)

        pred_dta = self.dta_head(shared_feat)
        pred_dti = self.dti_head(shared_feat)
        pred_prop = self.prop_head(shared_feat)
        return pred_dta, pred_dti, pred_prop

    def compute_mtl_loss(self, loss_dta, loss_dti, loss_prop):
        return loss_dta + loss_dti + loss_prop


# =============================================================================
# 变体 3: w/o DrugSelfAttn (无药物图自注意力)
# =============================================================================
class DrugEncoder_wo_SelfAttn(UpgradedDrugEncoder):
    def forward(self, data):
        x, edge_index, batch, num_nodes = data.x, data.edge_index, data.batch, data.c_size
        max_nodes = max(num_nodes)

        x = F.silu(self.stem(x))
        x = self.block1(x, edge_index)
        x = self.block2(x, edge_index)

        node_features_mapped = self.Attn_Map(x)
        node_features_padded_raw, K_padding_mask = self._to_padded_sequence(node_features_mapped, num_nodes, max_nodes)

        node_features_for_cross_attn = node_features_padded_raw

        x_drug_pooled = gmp(x, batch)
        drug_vector = self.Drug_FCs(x_drug_pooled)
        return drug_vector, node_features_for_cross_attn, K_padding_mask


class Model_wo_DrugSelfAttn(AttnFuseDTAMTL):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__(tokenizer, num_properties)
        self.drug_encoder = DrugEncoder_wo_SelfAttn(self.node_feature, self.encoder_dropout, self.output_dim,
                                                    self.num_attention_heads)


# =============================================================================
# 变体 4: w/o ProteinTrans (无蛋白质 Transformer)
# =============================================================================
class ProteinEncoder_wo_Trans(UpgradedProteinEncoder):
    def forward(self, data):
        target = data.target
        padding_mask = (target == 0)

        Embed = self.Protein_Embed(target)

        local_features = Embed.transpose(1, 2)
        local_features = self.local_motif_conv(local_features).transpose(1, 2)

        mask_expanded = (~padding_mask).unsqueeze(-1).float()
        sum_embeddings = torch.sum(local_features * mask_expanded, dim=1)
        sum_mask = torch.sum(mask_expanded, dim=1).clamp(min=1e-9)
        mean_vector = sum_embeddings / sum_mask

        return self.output_layer(mean_vector)


class Model_wo_ProteinTrans(AttnFuseDTAMTL):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__(tokenizer, num_properties)
        self.protein_encoder = ProteinEncoder_wo_Trans(self.protein_f, self.output_dim, self.output_dim,
                                                       self.num_attention_heads, self.encoder_dropout)


# =============================================================================
# 变体 5: w/o CrossAttn (无跨模态注意力)
# =============================================================================
class Model_wo_CrossAttn(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)

        self.dta_head = DTA_Head(self.output_dim * 2, 1, self.dropout)
        self.dti_head = DTI_Head(self.output_dim * 2, 1, self.dropout)
        self.prop_head = Property_Head(self.output_dim, num_properties, self.dropout)

        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, data):
        drug_vector, _, _ = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        concat_feat = torch.cat([drug_vector, protein_vector], dim=1)

        pred_dta = self.dta_head(concat_feat)
        pred_dti = self.dti_head(concat_feat)
        pred_prop = self.prop_head(drug_vector)

        return pred_dta, pred_dti, pred_prop

    def compute_mtl_loss(self, loss_dta, loss_dti, loss_prop):
        p1 = torch.exp(-self.log_vars[0])
        p2 = torch.exp(-self.log_vars[1])
        p3 = torch.exp(-self.log_vars[2])
        return (p1 * loss_dta + self.log_vars[0]) + (p2 * loss_dti + self.log_vars[1]) + (
                    p3 * loss_prop + self.log_vars[2])


# =============================================================================
# 新增基线 1: CM-MTL-DTI (2026 异步双向交互)
# =============================================================================
class CM_MTL_DTI_Baseline(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)

        self.cross_attn_d2p = nn.MultiheadAttention(embed_dim=self.output_dim, num_heads=self.num_attention_heads,
                                                    dropout=self.dropout, batch_first=True)
        self.cross_attn_p2d = nn.MultiheadAttention(embed_dim=self.output_dim, num_heads=self.num_attention_heads,
                                                    dropout=self.dropout, batch_first=True)
        self.layer_norm = nn.LayerNorm(self.output_dim)

        shared_dim = self.output_dim * 2
        self.dta_head = DTA_Head(shared_dim, 1, self.dropout)
        self.dti_head = DTI_Head(shared_dim, 1, self.dropout)
        self.prop_head = Property_Head(shared_dim, num_properties, self.dropout)
        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, data):
        drug_vector, node_features_padded, K_padding_mask = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        protein_seq = protein_vector.unsqueeze(1)

        d2p_out, _ = self.cross_attn_d2p(query=protein_seq, key=node_features_padded, value=node_features_padded,
                                         key_padding_mask=K_padding_mask)
        aligned_protein = self.layer_norm(d2p_out.squeeze(1) + protein_vector)

        p2d_out, _ = self.cross_attn_p2d(query=drug_vector.unsqueeze(1), key=protein_seq, value=protein_seq)
        aligned_drug = self.layer_norm(p2d_out.squeeze(1) + drug_vector)

        fused_features = torch.cat([aligned_drug, aligned_protein], dim=1)

        pred_dta = self.dta_head(fused_features)
        pred_dti = self.dti_head(fused_features)
        pred_prop = self.prop_head(fused_features)

        return pred_dta, pred_dti, pred_prop

    def compute_mtl_loss(self, loss_dta, loss_dti, loss_prop):
        p1 = torch.exp(-self.log_vars[0])
        p2 = torch.exp(-self.log_vars[1])
        p3 = torch.exp(-self.log_vars[2])
        return (p1 * loss_dta + self.log_vars[0]) + (p2 * loss_dti + self.log_vars[1]) + (
                    p3 * loss_prop + self.log_vars[2])


# =============================================================================
# =============================================================================
# 新增基线 2 (替换原KANPM): DecoderDTA (2026 主辅多任务架构与保真度解码)
# 核心思想：DTI和理化性质作为辅助任务从浅层特征分流，DTA主任务必须经过深层解码器约束。
# =============================================================================
class DecoderDTA_Baseline(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        # 基础特征编码
        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)

        # DecoderDTA 核心：引入保真度解码器 (Fidelity Decoder)
        # 用 Transformer Decoder 模拟解码重建过程对主任务特征的提纯
        decoder_layer = nn.TransformerDecoderLayer(d_model=self.output_dim * 2, nhead=8, batch_first=True,
                                                   dropout=self.dropout)
        self.fidelity_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)

        shared_dim = self.output_dim * 2

        # 主任务预测头
        self.dta_head = DTA_Head(shared_dim, 1, self.dropout)

        # 辅助任务预测头 (从浅层直接映射)
        self.dti_head = DTI_Head(shared_dim, 1, self.dropout)
        self.prop_head = Property_Head(shared_dim, num_properties, self.dropout)

        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, data):
        drug_vector, _, _ = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        # 浅层特征拼接
        concat_feat = torch.cat([drug_vector, protein_vector], dim=1)  # [B, 256]

        # 1. 辅助任务从浅层特征直接预测 (体现主次之分)
        pred_dti = self.dti_head(concat_feat)
        pred_prop = self.prop_head(concat_feat)

        # 2. 主任务通过 Fidelity Decoder 进行深层解码提纯
        tgt = concat_feat.unsqueeze(1)  # [B, 1, 256]
        memory = concat_feat.unsqueeze(1)  # 自解码模拟保真度
        decoded_feat = self.fidelity_decoder(tgt, memory).squeeze(1)

        pred_dta = self.dta_head(decoded_feat)

        return pred_dta, pred_dti, pred_prop

    def compute_mtl_loss(self, loss_dta, loss_dti, loss_prop):
        p1 = torch.exp(-self.log_vars[0])
        p2 = torch.exp(-self.log_vars[1])
        p3 = torch.exp(-self.log_vars[2])
        return (p1 * loss_dta + self.log_vars[0]) + (p2 * loss_dti + self.log_vars[1]) + (
                    p3 * loss_prop + self.log_vars[2])


# =============================================================================
# 新增基线 3: DTAP (2026 统一图 Transformer 多任务框架)
# 核心思想：将药物和靶点视作平等 token，输入到统一的 Transformer 中进行联合交互。
# =============================================================================
class DTAP_Baseline(torch.nn.Module):
    def __init__(self, tokenizer=None, num_properties=1):
        super().__init__()
        self.output_dim = 128
        self.encoder_dropout = 0.2
        self.dropout = 0.3
        self.protein_f = 25
        self.node_feature = 94
        self.num_attention_heads = 8

        self.drug_encoder = UpgradedDrugEncoder(self.node_feature, self.encoder_dropout, self.output_dim,
                                                self.num_attention_heads)
        self.protein_encoder = UpgradedProteinEncoder(self.protein_f, self.output_dim, self.output_dim,
                                                      self.num_attention_heads, self.encoder_dropout)

        # DTAP 核心：统一 Transformer (Unified Transformer)
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.output_dim, nhead=8, batch_first=True,
                                                   dropout=self.dropout)
        self.unified_transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)

        shared_dim = self.output_dim * 2
        self.dta_head = DTA_Head(shared_dim, 1, self.dropout)
        self.dti_head = DTI_Head(shared_dim, 1, self.dropout)
        self.prop_head = Property_Head(shared_dim, num_properties, self.dropout)

        self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, data):
        drug_vector, _, _ = self.drug_encoder(data)
        protein_vector = self.protein_encoder(data)

        # 将药物和靶点转化为序列 token: [B, 2, 128]
        d_token = drug_vector.unsqueeze(1)
        p_token = protein_vector.unsqueeze(1)
        unified_seq = torch.cat([d_token, p_token], dim=1)

        # 经过统一 Transformer 深度交互
        out_seq = self.unified_transformer(unified_seq)

        # 展平后联合预测
        fused_features = out_seq.view(out_seq.size(0), -1)  # [B, 256]

        pred_dta = self.dta_head(fused_features)
        pred_dti = self.dti_head(fused_features)
        pred_prop = self.prop_head(fused_features)

        return pred_dta, pred_dti, pred_prop

    def compute_mtl_loss(self, loss_dta, loss_dti, loss_prop):
        p1 = torch.exp(-self.log_vars[0])
        p2 = torch.exp(-self.log_vars[1])
        p3 = torch.exp(-self.log_vars[2])
        return (p1 * loss_dta + self.log_vars[0]) + (p2 * loss_dti + self.log_vars[1]) + (
                    p3 * loss_prop + self.log_vars[2])