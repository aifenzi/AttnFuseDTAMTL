import torch
import torch.nn as nn
import pickle
import os
import sys
from tqdm import tqdm
from utils import *
from torch_geometric.data import DataLoader as GeometricDataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             mean_absolute_error, mean_squared_error,
                             accuracy_score, f1_score)

# =========================================================================
# 🚨 确保这里导入了你所有的模型架构类
# =========================================================================
from model import DTAP_Baseline, DrugBAN_MTL, TransCPI_MTL


# from model import DeepDTA, AttentionDTA  # 确保你导入了单任务基线

def evaluate_model(weight_file, device):
    print("\n" + "=" * 60)
    print(f"🚀 正在自动评估: {weight_file}")

    # 1. 智能解析文件名 (例如: DrugBAN_MTL_model_davis_best.pth)
    name_lower = weight_file.lower()

    if 'davis' in name_lower:
        dataset_name = 'davis'
    elif 'kiba' in name_lower:
        dataset_name = 'kiba'
    elif 'bindingdb' in name_lower:
        dataset_name = 'BindingDB'
    else:
        print(f"⚠️ 无法从文件名识别数据集，跳过 {weight_file}")
        return

    # 2. 智能匹配架构图谱
    NUM_PROPERTIES = 1
    tokenizer_path = f'data/{dataset_name}_tokenizer.pkl'
    try:
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
    except:
        tokenizer = None

    # 根据文件名动态实例化模型
    if 'drugban' in name_lower:
        model = DrugBAN_MTL(tokenizer=tokenizer, num_properties=NUM_PROPERTIES)
    elif 'transcpi' in name_lower:
        model = TransCPI_MTL(tokenizer=tokenizer, num_properties=NUM_PROPERTIES)
    elif 'deepdta' in name_lower:
        model = DeepDTA(tokenizer=tokenizer)
    elif 'attentiondta' in name_lower:
        model = AttentionDTA(tokenizer=tokenizer)
    elif 'attnfusedtamtl' in name_lower:
        # 你的主模型历史遗留问题，映射回真实架构
        model = DTAP_Baseline(tokenizer=tokenizer, num_properties=NUM_PROPERTIES)
    else:
        print(f"⚠️ 无法识别模型架构，跳过 {weight_file}")
        return

    model = model.to(device)
    model_path = os.path.join('saved_models', weight_file)

    # 3. 尝试加载权重
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"❌ 权重加载崩溃，跳过 {weight_file}。报错详情: {e}")
        return

    model.eval()

    # 4. 准备数据
    try:
        test_data = TestbedDataset(root='data', dataset=f'{dataset_name}_test')
        test_loader = GeometricDataLoader(test_data, batch_size=128, shuffle=False)
    except Exception as e:
        print(f"❌ 找不到数据集 {dataset_name}_test，跳过。")
        return

    # 5. 开始推理
    all_true_dta, all_pred_dta = [], []
    all_true_dti, all_pred_dti = [], []
    all_true_prop, all_pred_prop = [], []
    is_multi_task = False

    with torch.no_grad():
        for data in test_loader:  # 去掉 tqdm 避免刷屏
            data = data.to(device)
            if hasattr(data, 'x') and data.x is not None:
                data.x = torch.nan_to_num(data.x, nan=0.0)

            outputs = model(data)

            if isinstance(outputs, tuple) and len(outputs) == 3:
                pred_dta, pred_dti, pred_prop = outputs
                is_multi_task = True
            elif isinstance(outputs, tuple) and len(outputs) == 1:
                pred_dta = outputs[0]
            else:
                pred_dta = outputs

            all_true_dta.append(data.y.view(-1, 1).cpu())
            all_pred_dta.append(torch.nan_to_num(pred_dta.cpu(), nan=0.0))

            if is_multi_task:
                all_true_dti.append(data.dti_label.view(-1, 1).cpu())
                all_pred_dti.append(torch.nan_to_num(pred_dti.cpu(), nan=0.0))

                current_batch_size = pred_prop.shape[0]
                true_prop_raw = data.prop_label.cpu().float()

                if true_prop_raw.dim() == 2 and true_prop_raw.shape[1] > 1:
                    true_prop = true_prop_raw[:, 1].view(-1, 1)
                elif true_prop_raw.dim() == 1 and true_prop_raw.shape[0] > current_batch_size:
                    true_prop = true_prop_raw[1::2].view(-1, 1)
                else:
                    true_prop = true_prop_raw.view(-1, 1)

                all_true_prop.append(true_prop)
                all_pred_prop.append(torch.nan_to_num(pred_prop.cpu(), nan=0.0))

    # 6. 打印指标
    G_dta = torch.cat(all_true_dta, 0).numpy().flatten()
    P_dta = torch.cat(all_pred_dta, 0).numpy().flatten()

    print(f"📌 [DTA]: MSE: {mean_squared_error(G_dta, P_dta):.4f} | CI: {get_cindex(G_dta, P_dta):.4f}")

    if is_multi_task:
        G_dti = torch.cat(all_true_dti, 0).numpy().flatten()
        P_dti_prob = torch.sigmoid(torch.cat(all_pred_dti, 0)).numpy().flatten()
        P_dti_binary = (P_dti_prob >= 0.5).astype(int)
        G_prop = torch.cat(all_true_prop, 0).numpy().flatten()
        P_prop = torch.cat(all_pred_prop, 0).numpy().flatten()

        if len(np.unique(G_dti)) > 1:
            print(
                f"📌 [DTI]: AUC: {roc_auc_score(G_dti, P_dti_prob):.4f} | AUPR: {average_precision_score(G_dti, P_dti_prob):.4f} | F1: {f1_score(G_dti, P_dti_binary, zero_division=0):.4f} | ACC: {accuracy_score(G_dti, P_dti_binary):.4f}")

        print(
            f"📌 [Prop]: MSE: {mean_squared_error(G_prop, P_prop):.4f} | MAE: {mean_absolute_error(G_prop, P_prop):.4f}")

    print("=" * 60)


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"开始批量评估，使用设备: {device}")

    # 获取 saved_models 下所有的 .pth 文件
    model_dir = 'saved_models'
    if not os.path.exists(model_dir):
        print(f"找不到 {model_dir} 文件夹，请检查路径。")
        sys.exit(1)

    weight_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]

    for weight_file in weight_files:
        evaluate_model(weight_file, device)