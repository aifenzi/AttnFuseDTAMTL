import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from utils import *  # 确保 utils.py 包含 TestbedDataset, get_cindex, get_rm2, logging 等函数
# 导入你的完整模型以及新加的 5 个变体
from model import AttnFuseDTAMTL
from model import ST_Base
from model import MTL_Coupled
from model import Model_wo_DrugSelfAttn
from model import Model_wo_ProteinTrans
from model import Model_wo_CrossAttn
#from model import AttnFuseDTAMTL, ST_Base, MTL_Coupled, Model_wo_DrugSelfAttn, Model_wo_ProteinTrans, Model_wo_CrossAttn
from model import CM_MTL_DTI_Baseline       # <--- 新增导入
from model import DecoderDTA_Baseline       # <--- 新增导入
from model import DTAP_Baseline
from tqdm import tqdm
import sys, os
import time
import pickle
import random
from torch_geometric.data import DataLoader

from sklearn.metrics import (roc_auc_score, average_precision_score,
                             mean_absolute_error, mean_squared_error,
                             accuracy_score, f1_score)

# 固定随机种子
seed = 4221
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

if torch.cuda.is_available():
    generator = torch.Generator('cuda').manual_seed(seed)
else:
    generator = torch.Generator().manual_seed(seed)


def train(model, device, train_loader, optimizer, loss_fns, epoch, FLAGS):
    model.train()

    dta_loss_fn = loss_fns['dta']
    dti_loss_fn = loss_fns['dti']
    prop_loss_fn = loss_fns['prop']

    with tqdm(train_loader, desc=f"Epoch {epoch + 1}") as t:
        for i, data in enumerate(t):
            data = data.to(device)
            optimizer.zero_grad()

            pred_dta, pred_dti, pred_prop = model(data)

            true_dta = data.y.view(-1, 1).float()
            loss_dta = dta_loss_fn(pred_dta.squeeze(), true_dta.squeeze())

            # 兼容处理单任务与多任务
            if pred_dti is not None and pred_prop is not None:
                current_batch_size = pred_prop.shape[0]
                true_dti = data.dti_label.view(-1, 1).float()

                true_prop_raw = data.prop_label.float()
                if true_prop_raw.dim() == 2 and true_prop_raw.shape[1] > 1:
                    true_prop = true_prop_raw[:, 1].view(-1, 1)
                elif true_prop_raw.dim() == 1 and true_prop_raw.shape[0] > current_batch_size:
                    true_prop = true_prop_raw[1::2].view(-1, 1)
                else:
                    true_prop = true_prop_raw.view(-1, 1)

                loss_dti = dti_loss_fn(pred_dti.squeeze(), true_dti.squeeze())
                loss_prop = prop_loss_fn(pred_prop.squeeze(), true_prop.squeeze())
                total_loss = model.compute_mtl_loss(loss_dta, loss_dti, loss_prop)
            else:
                loss_dti = torch.tensor(0.0)
                loss_prop = torch.tensor(0.0)
                total_loss = model.compute_mtl_loss(loss_dta)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_ci = get_cindex(pred_dta.cpu().detach().numpy().flatten(), true_dta.cpu().detach().numpy().flatten())

            # 兼容显示动态权重
            if hasattr(model, 'log_vars'):
                w_dta = torch.exp(-model.log_vars[0]).item()
                w_dti = torch.exp(-model.log_vars[1]).item()
                w_prop = torch.exp(-model.log_vars[2]).item()
                t.set_postfix(Loss=f"{total_loss.item():.3f}", DTA=f"{loss_dta.item():.3f}", wDTA=f"{w_dta:.3f}",
                              wDTI=f"{w_dti:.3f}", wProp=f"{w_prop:.3f}", CI=f"{train_ci:.3f}")
            else:
                w_dta, w_dti, w_prop = 1.0, 1.0, 1.0
                t.set_postfix(Loss=f"{total_loss.item():.3f}", DTA=f"{loss_dta.item():.3f}", CI=f"{train_ci:.3f}")

        msg = (f"Epoch {epoch + 1}, Total_Loss={total_loss.item():.4f}, "
               f"DTA={loss_dta.item():.4f}, DTI={loss_dti.item():.4f}, LogP={loss_prop.item():.4f} | "
               f"Dyn_Weights: [DTA: {w_dta:.3f}, DTI: {w_dti:.3f}, Prop: {w_prop:.3f}]")
        logging(msg, FLAGS)

    return model


def test(model, device, test_loader):
    print('Testing on {} samples...'.format(len(test_loader.dataset)))
    model.eval()
    all_true_dta, all_pred_dta = [], []
    all_true_dti, all_pred_dti = [], []
    all_true_prop, all_pred_prop = [], []

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            data = data.to(device)
            pred_dta, pred_dti, pred_prop = model(data)

            all_true_dta.append(data.y.view(-1, 1).cpu())
            all_pred_dta.append(pred_dta.cpu())

            if pred_dti is not None and pred_prop is not None:
                current_batch_size = pred_prop.shape[0]
                all_true_dti.append(data.dti_label.view(-1, 1).cpu())
                all_pred_dti.append(pred_dti.cpu())

                true_prop_raw = data.prop_label.cpu().float()
                if true_prop_raw.dim() == 2 and true_prop_raw.shape[1] > 1:
                    all_true_prop.append(true_prop_raw[:, 1].view(-1, 1))
                elif true_prop_raw.dim() == 1 and true_prop_raw.shape[0] > current_batch_size:
                    all_true_prop.append(true_prop_raw[1::2].view(-1, 1))
                else:
                    all_true_prop.append(true_prop_raw.view(-1, 1))
                all_pred_prop.append(pred_prop.cpu().view(-1, 1))

    G_dta = torch.cat(all_true_dta, 0).numpy().flatten()
    P_dta = torch.cat(all_pred_dta, 0).numpy().flatten()
    dta_metrics = {'mse': mean_squared_error(G_dta, P_dta), 'ci': get_cindex(G_dta, P_dta),
                   'rm2': get_rm2(G_dta, P_dta)}

    dti_metrics = {'auc': 0.0, 'aupr': 0.0, 'acc': 0.0, 'f1': 0.0}
    prop_metrics = {'LogP_rmse': 0.0, 'LogP_mae': 0.0}

    if len(all_pred_dti) > 0:
        G_dti = torch.cat(all_true_dti, 0).numpy().flatten()
        P_dti_prob = torch.cat(all_pred_dti, 0).numpy().flatten()
        P_dti_binary = (P_dti_prob >= 0.5).astype(int)
        if len(np.unique(G_dti)) > 1:
            dti_metrics['auc'] = roc_auc_score(G_dti, P_dti_prob)
            dti_metrics['aupr'] = average_precision_score(G_dti, P_dti_prob)
            dti_metrics['acc'] = accuracy_score(G_dti, P_dti_binary)
            dti_metrics['f1'] = f1_score(G_dti, P_dti_binary)

        G_prop = torch.cat(all_true_prop, 0).numpy().flatten()
        P_prop = torch.cat(all_pred_prop, 0).numpy().flatten()
        prop_metrics['LogP_rmse'] = np.sqrt(mean_squared_error(G_prop, P_prop))
        prop_metrics['LogP_mae'] = mean_absolute_error(G_prop, P_prop)

    results = {'dta_metrics': dta_metrics, 'dti_metrics': dti_metrics, 'prop_metrics': prop_metrics}
    return results, {'G_dta': G_dta, 'P_dta': P_dta}


def save_checkpoint(model, optimizer, epoch, best_mse, dataset, FLAGS):
    checkpoint_path = os.path.join(FLAGS.checkpoint_dir,
                                   f"checkpoint_{dataset}_epoch_{epoch}.pth")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_mse': best_mse,
    }, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(model, optimizer, checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint {checkpoint_path} not found")

    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_mse = checkpoint['best_mse']
    print(f"Loaded checkpoint from {checkpoint_path}, starting from epoch {start_epoch}")
    return model, optimizer, start_epoch, best_mse


def experiment(FLAGS, dataset, device):
    logging('Starting program', FLAGS)

    BATCH_SIZE = 32
    LR = 0.0002
    START_EPOCH = FLAGS.start_epoch
    END_EPOCH = FLAGS.end_epoch

    NUM_PROPERTIES = 1

    FLAGS.BATCH_SIZE = BATCH_SIZE

    os.makedirs(FLAGS.checkpoint_dir, exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('Affinities', exist_ok=True)

    with open(f'data/{dataset}_tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)

    train_data = TestbedDataset(root="data", dataset=f"{dataset}_train")
    test_data = TestbedDataset(root="data", dataset=f"{dataset}_test")

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    loss_fns = {
        'dta': nn.MSELoss(),
        'dti': nn.BCELoss(),
        'prop': nn.MSELoss()
    }

    # =========================================================================
    # 在这里切换你想跑的模型！
    # 取消注释你需要跑的模型，把其他的注释掉即可。
    # =========================================================================

    # 变体 1: 单任务基线
    #model = ST_Base(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # 变体 2: 核心靶子 (证明负迁移)
    #model = MTL_Coupled(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # 变体 3: 跑无药物自注意力
    #model = Model_wo_DrugSelfAttn(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # 变体 4: 跑无蛋白质 Transformer
    # model = Model_wo_ProteinTrans(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # 变体 5: 跑无跨模态注意力
    # model = Model_wo_CrossAttn(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)
    # ==================== 最新的 2026 年基线对比 ====================
    # ==================== 最新的 2026 年基线对比 ====================
    # 基线 1: CM-MTL-DTI (异步双向交互)
    # model = CM_MTL_DTI_Baseline(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # 基线 2: DecoderDTA (强烈推荐的主辅多任务架构，用来衬托你的平等多任务架构)
    #model = DecoderDTA_Baseline(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # 基线 3: DTAP (统一 Transformer 架构 model = DTAP_Baseline(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)
    # ==================================================================
    model = DTAP_Baseline(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)
    # 变体 6: 你的完整最终模型
    #model = AttnFuseDTAMTL(tokenizer=tokenizer, num_properties=NUM_PROPERTIES).to(device)

    # =========================================================================

    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_mse = float('inf')
    if FLAGS.checkpoint_path:
        model, optimizer, START_EPOCH, best_mse = load_checkpoint(
            model, optimizer, FLAGS.checkpoint_path
        )

    for epoch in range(START_EPOCH, END_EPOCH):
        model = train(model, device, train_loader, optimizer, loss_fns, epoch, FLAGS)

        if (epoch + 1) % 20 == 0:
            results, raw_predictions = test(model, device, test_loader)
            dta = results['dta_metrics']
            dti = results['dti_metrics']
            prop = results['prop_metrics']

            save_checkpoint(model, optimizer, epoch, best_mse, dataset, FLAGS)

            if dta['mse'] < best_mse:
                best_mse = dta['mse']
                best_model_path = f"saved_models/AttnFuseDTAMTL_model_{dataset}_best.pth"
                torch.save(model.state_dict(), best_model_path)
                print(f'Best model updated! MSE: {best_mse:.4f}')

            print("\n--- Test Results (Epoch {}) ---".format(epoch + 1))
            print(f"  Task 1: DTA | MSE: {dta['mse']:.4f}, CI: {dta['ci']:.4f}, RM2: {dta['rm2']:.4f}")

            print(
                f"  Task 2: DTI | AUC: {dti['auc']:.4f}, AUPR: {dti['aupr']:.4f}, ACC: {dti['acc']:.4f}, F1: {dti['f1']:.4f}")

            print(f"  Task 3: Prop| LogP_RMSE: {prop['LogP_rmse']:.4f}, LogP_MAE: {prop['LogP_mae']:.4f}")
            print("----------------------------------\n")

    results, raw_predictions = test(model, device, test_loader)
    np.savetxt(f"Affinities/predicted_{dataset}.txt", raw_predictions['P_dta'])
    logging('Program finished', FLAGS)


if __name__ == "__main__":
    datasets = ['davis', 'kiba', 'bindingdb']
    dataset_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    cuda_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    start_epoch = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    end_epoch = int(sys.argv[4]) if len(sys.argv) > 4 else 40
    checkpoint_path = sys.argv[5] if len(sys.argv) > 5 else ""

    dataset = datasets[dataset_idx]
    device = torch.device(f"cuda:{cuda_idx}" if torch.cuda.is_available() else "cpu")

    FLAGS = lambda: None
    FLAGS.log_dir = 'logs'
    FLAGS.checkpoint_dir = 'checkpoints'
    FLAGS.dataset_name = f'dataset_{dataset}'
    FLAGS.start_epoch = start_epoch
    FLAGS.end_epoch = end_epoch
    FLAGS.checkpoint_path = checkpoint_path

    experiment(FLAGS, dataset, device)