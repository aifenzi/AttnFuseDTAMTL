# ===================================================================
# 新增模块：不确定性损失加权 (Uncertainty Loss)
# ===================================================================
import torch
import torch.nn as nn
import pickle
from tqdm import tqdm
import argparse
import numpy as np
import os
import sys

from utils import *
from model import AttnFuseDTAMTL
from torch_geometric.data import DataLoader as GeometricDataLoader
class UncertaintyLoss(nn.Module):
    """
    基于任务不确定性的多任务加权损失函数
    公式: L_total = sum_i [ (1 / (2 * sigma_i^2)) * L_i + (1 / 2) * log(sigma_i^2) ]
    其中: sigma_i^2 = exp(log_var_i)
    """

    def __init__(self):
        super(UncertaintyLoss, self).__init__()

    def forward(self, L_dta, L_dti, L_prop, log_var_dta, log_var_dti, log_var_prop):
        # L_dta/L_dti/L_prop 必须是单值的损失张量 (Tensor of size 1)

        # 1. DTA Loss (回归任务 - 采用高斯似然)
        # precision = 1 / sigma^2 = exp(-log_var)
        precision_dta = torch.exp(-log_var_dta)
        loss_dta = precision_dta * L_dta + log_var_dta

        # 2. DTI Loss (分类任务 - 视为近似高斯似然)
        precision_dti = torch.exp(-log_var_dti)
        loss_dti = precision_dti * L_dti + log_var_dti

        # 3. Property Loss (回归任务 - 采用高斯似然)
        precision_prop = torch.exp(-log_var_prop)
        loss_prop = precision_prop * L_prop + log_var_prop

        # 简化：忽略公式中 1/2 的常数系数，因为它不影响梯度比例
        total_loss = loss_dta + loss_dti + loss_prop

        return total_loss