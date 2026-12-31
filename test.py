import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from model import AttnFuseDTAMTL
from utils import TestbedDataset, get_cindex, get_rm2


def find_case_insensitive(directory: Path, filename: str):
    if not directory.is_dir():
        return None
    target = filename.lower()
    for path in directory.iterdir():
        if path.is_file() and path.name.lower() == target:
            return path
    return None


def get_logp_labels(batch, batch_size, device):
    raw = batch.prop_label.to(device=device, dtype=torch.float32)
    if raw.numel() == batch_size * 2:
        return raw.reshape(batch_size, 2)[:, 1].reshape(-1)
    if raw.numel() == batch_size:
        return raw.reshape(-1)
    raise ValueError(
        f"Unexpected prop_label shape {tuple(raw.shape)} for batch size {batch_size}."
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_dta, p_dta = [], []
    y_dti, p_dti = [], []
    y_logp, p_logp = [], []

    for batch in tqdm(loader, desc='Testing'):
        batch = batch.to(device)
        pred_dta, pred_dti, pred_logp = model(batch)
        n = batch.y.reshape(-1).numel()

        y_dta.append(batch.y.reshape(-1).detach().cpu())
        p_dta.append(pred_dta.reshape(-1).detach().cpu())
        y_dti.append(batch.dti_label.reshape(-1).detach().cpu())
        # DTI_Head already applies Sigmoid; do NOT apply Sigmoid a second time.
        p_dti.append(pred_dti.reshape(-1).detach().cpu())
        y_logp.append(get_logp_labels(batch, n, device).detach().cpu())
        p_logp.append(pred_logp.reshape(-1).detach().cpu())

    y_dta = torch.cat(y_dta).numpy()
    p_dta = torch.cat(p_dta).numpy()
    y_dti = torch.cat(y_dti).numpy().astype(int)
    p_dti = torch.cat(p_dti).numpy()
    y_logp = torch.cat(y_logp).numpy()
    p_logp = torch.cat(p_logp).numpy()

    metrics = {
        'DTA_MSE': float(mean_squared_error(y_dta, p_dta)),
        'DTA_RMSE': float(np.sqrt(mean_squared_error(y_dta, p_dta))),
        'DTA_MAE': float(mean_absolute_error(y_dta, p_dta)),
        'DTA_CI': float(get_cindex(y_dta, p_dta)),
        'DTA_r_m2': float(get_rm2(y_dta, p_dta)),
        'LogP_RMSE': float(np.sqrt(mean_squared_error(y_logp, p_logp))),
        'LogP_MAE': float(mean_absolute_error(y_logp, p_logp)),
    }

    if len(np.unique(y_dti)) > 1:
        pred_binary = (p_dti >= 0.5).astype(int)
        metrics.update({
            'DTI_AUC': float(roc_auc_score(y_dti, p_dti)),
            'DTI_AUPR': float(average_precision_score(y_dti, p_dti)),
            'DTI_ACC': float(accuracy_score(y_dti, pred_binary)),
            'DTI_F1': float(f1_score(y_dti, pred_binary, zero_division=0)),
        })
    else:
        metrics.update({'DTI_AUC': None, 'DTI_AUPR': None, 'DTI_ACC': None, 'DTI_F1': None})

    predictions = {
        'true_dta': y_dta, 'pred_dta': p_dta,
        'true_dti': y_dti, 'pred_dti': p_dti,
        'true_logp': y_logp, 'pred_logp': p_logp,
    }
    return metrics, predictions


def main():
    parser = argparse.ArgumentParser(description='Evaluate AttnFuseDTAMTL.')
    parser.add_argument('--dataset', choices=['davis', 'kiba', 'bindingdb'], default='davis')
    parser.add_argument('--weights', required=True, help='Path to a trained AttnFuseDTAMTL state_dict/checkpoint.')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:0')
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    data_dir = project_root / 'data'
    if not data_dir.is_dir():
        data_dir = project_root / 'Data'
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    tokenizer = None
    tokenizer_path = find_case_insensitive(data_dir, f'{args.dataset}_tokenizer.pkl')
    if tokenizer_path is not None:
        with tokenizer_path.open('rb') as handle:
            tokenizer = pickle.load(handle)

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = project_root / weights_path
    if not weights_path.is_file():
        raise FileNotFoundError(f'Weights not found: {weights_path}')

    model = AttnFuseDTAMTL(tokenizer=tokenizer, num_properties=1).to(device)
    saved = torch.load(str(weights_path), map_location=device)
    if isinstance(saved, dict) and 'model_state_dict' in saved:
        saved = saved['model_state_dict']
    model.load_state_dict(saved, strict=True)

    test_dataset = TestbedDataset(root=str(project_root), dataset=f'{args.dataset}_test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f'Dataset: {args.dataset} | Test samples: {len(test_dataset)} | Device: {device}')
    metrics, predictions = evaluate(model, test_loader, device)
    print('\n========== Test results ==========')
    for key, value in metrics.items():
        print(f'{key}: {value}')

    output_dir = project_root / 'Affinities'
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{args.dataset}_{weights_path.stem}'
    np.savez(output_dir / f'{stem}_predictions.npz', **predictions)
    print(f"Predictions saved to: {output_dir / f'{stem}_predictions.npz'}")


if __name__ == '__main__':
    main()
