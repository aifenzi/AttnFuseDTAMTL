# -*- coding: utf-8 -*-
"""Train AttnFuseDTAMTL on Davis / KIBA / BindingDB.

Examples:
    python train.py --dataset davis --seed 4221
    python train.py --dataset kiba --seed 42
    python train.py --dataset bindingdb --seed 123

The script selects the checkpoint using validation DTA-MSE only. The test set is
used once, after training, for final evaluation.
"""

import argparse
import csv
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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


# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_case_insensitive(directory: Path, filename: str):
    """Find a file without relying on the capitalization of its name."""
    if not directory.exists():
        return None
    target = filename.lower()
    for path in directory.iterdir():
        if path.is_file() and path.name.lower() == target:
            return path
    return None


def locate_directories(project_root: Path):
    # The uploaded project currently uses Data/ and processed/ (capital D).
    # Also support the more conventional data/processed/ layout.
    data_dir = project_root / "data"
    if not data_dir.is_dir():
        data_dir = project_root / "Data"
    if not data_dir.is_dir():
        raise FileNotFoundError(
            "Cannot find the raw data directory. Expected 'data/' or 'Data/' "
            "containing the CSV files and tokenizer pickle files."
        )

    candidates = [
        project_root / "processed",
        project_root / "data" / "processed",
        project_root / "Data" / "processed",
    ]
    processed_dir = next((p for p in candidates if p.is_dir()), None)
    if processed_dir is None:
        raise FileNotFoundError(
            "Cannot find the processed directory. Expected 'processed/' or "
            "'data/processed/'. It should contain *_train.pt and *_test.pt."
        )
    dataset_root = processed_dir.parent
    return data_dir, processed_dir, dataset_root


def load_tokenizer(data_dir: Path, dataset: str):
    path = find_case_insensitive(data_dir, f"{dataset}_tokenizer.pkl")
    if path is None:
        raise FileNotFoundError(
            f"Cannot find {dataset}_tokenizer.pkl in {data_dir}."
        )
    with path.open("rb") as f:
        return pickle.load(f)


# -----------------------------
# Build a validation .pt file from the supplied validation CSV, if needed.
# This uses the same graph/sequence/property preprocessing functions as
# create_data.py and the same TestbedDataset implementation as the model.
# -----------------------------
def build_validation_dataset(
    dataset: str,
    csv_path: Path,
    dataset_root: Path,
    tokenizer,
):
    try:
        from create_data import (
            MAX_PROT_LEN,
            calculate_properties,
            seq_cat,
            smile_to_graph,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not import preprocessing functions from create_data.py. "
            "Please check that RDKit and NetworkX are installed."
        ) from exc

    df = pd.read_csv(csv_path)
    smiles_col = "compound_iso_smiles" if "compound_iso_smiles" in df.columns else "SMILES"
    protein_col = "target_sequence" if "target_sequence" in df.columns else "Target Sequence"
    affinity_col = "affinity" if "affinity" in df.columns else None

    required = [smiles_col, protein_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Validation CSV is missing required columns: {missing}")
    if affinity_col is None:
        raise ValueError(
            f"Validation CSV {csv_path.name} must contain an 'affinity' column."
        )

    threshold = 12.1 if dataset.lower() == "kiba" else 7.0
    drugs, proteins, affinities, dti_labels = [], [], [], []
    property_labels, drug_tokens, protein_tokens = [], [], []
    smile_graph = {}

    for _, row in df.iterrows():
        smile = row[smiles_col]
        protein = row[protein_col]
        affinity = pd.to_numeric(row[affinity_col], errors="coerce")
        if not isinstance(smile, str) or not isinstance(protein, str) or pd.isna(affinity):
            continue

        graph = smile_to_graph(smile)
        c_size, node_features, edge_index, edge_features = graph
        # TestbedDataset.process transposes edge_index, so skip invalid or
        # bond-free structures rather than creating malformed graph tensors.
        if c_size <= 0 or not node_features or not edge_index:
            continue

        protein_ids = seq_cat(protein)[:MAX_PROT_LEN]
        protein_ids += [0] * (MAX_PROT_LEN - len(protein_ids))

        drugs.append(smile)
        proteins.append(protein)
        affinities.append(float(affinity))
        dti_labels.append(1.0 if float(affinity) >= threshold else 0.0)
        property_labels.append(calculate_properties(smile))  # [TPSA, LogP]
        drug_tokens.append(tokenizer.parse(smile))
        protein_tokens.append(protein_ids)
        smile_graph[smile] = graph

    if not drugs:
        raise ValueError(f"No valid samples were found in {csv_path}.")

    print(
        f"Building validation data from {csv_path.name}: "
        f"{len(drugs)} valid samples."
    )
    # TestbedDataset stores the generated file under:
    # <dataset_root>/processed/<dataset>_val.pt
    val_dataset = TestbedDataset(
        root=str(dataset_root),
        dataset=f"{dataset}_val",
        xd=drugs,
        xdt=drug_tokens,
        xt=protein_tokens,
        y=affinities,
        dti=dti_labels,
        prop=property_labels,
        smile_graph=smile_graph,
    )
    return val_dataset


# -----------------------------
# Batch labels and losses
# -----------------------------
def get_logp_labels(batch, batch_size: int, device):
    """The stored property label is [TPSA, LogP]; the model predicts LogP."""
    raw = batch.prop_label.to(device=device, dtype=torch.float32)
    if raw.numel() == batch_size * 2:
        return raw.reshape(batch_size, 2)[:, 1].reshape(-1)
    if raw.numel() == batch_size:
        # Compatibility with processed files that store LogP only.
        return raw.reshape(-1)
    raise ValueError(
        "Unexpected prop_label shape. Expected two values [TPSA, LogP] "
        f"or one LogP value per sample; got shape {tuple(raw.shape)} "
        f"for batch size {batch_size}."
    )


def train_one_epoch(model, loader, optimizer, device, epoch, total_epochs):
    model.train()
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()
    total_loss_sum = 0.0
    dta_loss_sum = 0.0
    dti_loss_sum = 0.0
    logp_loss_sum = 0.0
    sample_count = 0

    progress = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)
    for batch in progress:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        pred_dta, pred_dti, pred_logp = model(batch)
        true_dta = batch.y.reshape(-1).float()
        true_dti = batch.dti_label.reshape(-1).float()
        true_logp = get_logp_labels(batch, true_dta.numel(), device)

        loss_dta = mse_loss(pred_dta.reshape(-1), true_dta)
        loss_dti = bce_loss(pred_dti.reshape(-1), true_dti)
        loss_logp = mse_loss(pred_logp.reshape(-1), true_logp)
        total_loss = model.compute_mtl_loss(loss_dta, loss_dti, loss_logp)

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite loss encountered at epoch {epoch}. "
                "Please inspect the input data and labels."
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        n = true_dta.numel()
        sample_count += n
        total_loss_sum += total_loss.item() * n
        dta_loss_sum += loss_dta.item() * n
        dti_loss_sum += loss_dti.item() * n
        logp_loss_sum += loss_logp.item() * n
        progress.set_postfix(
            total=f"{total_loss.item():.4f}",
            DTA=f"{loss_dta.item():.4f}",
            DTI=f"{loss_dti.item():.4f}",
            LogP=f"{loss_logp.item():.4f}",
        )

    denom = max(sample_count, 1)
    return {
        "total_loss": total_loss_sum / denom,
        "dta_loss": dta_loss_sum / denom,
        "dti_loss": dti_loss_sum / denom,
        "logp_loss": logp_loss_sum / denom,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    true_dta, pred_dta = [], []
    true_dti, pred_dti = [], []
    true_logp, pred_logp = [], []

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        batch = batch.to(device)
        out_dta, out_dti, out_logp = model(batch)
        batch_size = batch.y.reshape(-1).numel()

        true_dta.append(batch.y.reshape(-1).detach().cpu())
        pred_dta.append(out_dta.reshape(-1).detach().cpu())
        true_dti.append(batch.dti_label.reshape(-1).detach().cpu())
        pred_dti.append(out_dti.reshape(-1).detach().cpu())
        true_logp.append(get_logp_labels(batch, batch_size, device).detach().cpu())
        pred_logp.append(out_logp.reshape(-1).detach().cpu())

    y_dta = torch.cat(true_dta).numpy()
    p_dta = torch.cat(pred_dta).numpy()
    y_dti = torch.cat(true_dti).numpy().astype(int)
    p_dti = torch.cat(pred_dti).numpy()
    y_logp = torch.cat(true_logp).numpy()
    p_logp = torch.cat(pred_logp).numpy()

    metrics = {
        "dta_mse": float(mean_squared_error(y_dta, p_dta)),
        "dta_rmse": float(np.sqrt(mean_squared_error(y_dta, p_dta))),
        "dta_mae": float(mean_absolute_error(y_dta, p_dta)),
        "dti_auc": None,
        "dti_aupr": None,
        "dti_acc": None,
        "dti_f1": None,
        "logp_rmse": float(np.sqrt(mean_squared_error(y_logp, p_logp))),
        "logp_mae": float(mean_absolute_error(y_logp, p_logp)),
    }

    try:
        metrics["dta_ci"] = float(get_cindex(y_dta, p_dta))
    except Exception as exc:
        print(f"Warning: CI could not be calculated: {exc}")
        metrics["dta_ci"] = None
    try:
        metrics["dta_rm2"] = float(get_rm2(y_dta, p_dta))
    except Exception as exc:
        print(f"Warning: r_m^2 could not be calculated: {exc}")
        metrics["dta_rm2"] = None

    if len(np.unique(y_dti)) > 1:
        p_dti_binary = (p_dti >= 0.5).astype(int)
        metrics["dti_auc"] = float(roc_auc_score(y_dti, p_dti))
        metrics["dti_aupr"] = float(average_precision_score(y_dti, p_dti))
        metrics["dti_acc"] = float(accuracy_score(y_dti, p_dti_binary))
        metrics["dti_f1"] = float(f1_score(y_dti, p_dti_binary, zero_division=0))

    predictions = {
        "true_dta": y_dta,
        "pred_dta": p_dta,
        "true_dti": y_dti,
        "pred_dti": p_dti,
        "true_logp": y_logp,
        "pred_logp": p_logp,
    }
    return metrics, predictions


def write_epoch_log(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Train AttnFuseDTAMTL with validation-based checkpoint selection."
    )
    parser.add_argument("--dataset", choices=["davis", "kiba", "bindingdb"], default="davis")
    parser.add_argument("--seed", type=int, default=4221)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--val-ratio", type=float, default=0.1,
                        help="Fallback validation ratio when no *_val.csv/.pt exists.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    data_dir, processed_dir, dataset_root = locate_directories(project_root)
    dataset = args.dataset.lower()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Dataset: {dataset} | Device: {device} | Seed: {args.seed}")
    print(f"Raw data directory: {data_dir}")
    print(f"Processed data directory: {processed_dir}")

    tokenizer = load_tokenizer(data_dir, dataset)

    train_dataset = TestbedDataset(root=str(dataset_root), dataset=f"{dataset}_train")
    test_dataset = TestbedDataset(root=str(dataset_root), dataset=f"{dataset}_test")

    val_processed = processed_dir / f"{dataset}_val.pt"
    val_csv = find_case_insensitive(data_dir, f"{dataset}_val.csv")
    if val_processed.is_file():
        val_dataset = TestbedDataset(root=str(dataset_root), dataset=f"{dataset}_val")
        train_for_loader = train_dataset
        print("Using the existing preprocessed validation set.")
    elif val_csv is not None:
        val_dataset = build_validation_dataset(dataset, val_csv, dataset_root, tokenizer)
        train_for_loader = train_dataset
    else:
        # BindingDB in the uploaded archive has no separate validation CSV.
        # Hold out a reproducible fraction of the training partition; never
        # use the test set for checkpoint selection.
        if not 0.0 < args.val_ratio < 1.0:
            raise ValueError("--val-ratio must be between 0 and 1.")
        val_size = max(1, int(round(len(train_dataset) * args.val_ratio)))
        train_size = len(train_dataset) - val_size
        split_generator = torch.Generator().manual_seed(args.seed)
        train_for_loader, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size], generator=split_generator
        )
        print(
            f"No separate validation split found. Using a seeded "
            f"{len(train_for_loader)}/{len(val_dataset)} split of the training set."
        )

    if len(train_for_loader) == 0 or len(val_dataset) == 0 or len(test_dataset) == 0:
        raise ValueError("Train, validation, and test datasets must all be non-empty.")

    train_loader = DataLoader(
        train_for_loader, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = AttnFuseDTAMTL(tokenizer=tokenizer, num_properties=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    print(f"Model: AttnFuseDTAMTL | Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(
        f"Samples — train: {len(train_for_loader)}, "
        f"validation: {len(val_dataset)}, test: {len(test_dataset)}"
    )

    output_dir = project_root / "saved_models"
    checkpoint_dir = project_root / "checkpoints"
    log_dir = project_root / "logs"
    affinity_dir = project_root / "Affinities"
    for folder in (output_dir, checkpoint_dir, log_dir, affinity_dir):
        folder.mkdir(parents=True, exist_ok=True)

    run_tag = f"{dataset}_seed{args.seed}"
    best_model_path = output_dir / f"AttnFuseDTAMTL_{run_tag}_best.pth"
    best_checkpoint_path = checkpoint_dir / f"AttnFuseDTAMTL_{run_tag}_best_checkpoint.pth"
    epoch_log_path = log_dir / f"training_{run_tag}.csv"

    best_val_mse = float("inf")
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, epoch, args.epochs
        )
        val_metrics, _ = evaluate(model, val_loader, device)
        val_mse = val_metrics["dta_mse"]

        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            "val_dta_mse": val_metrics["dta_mse"],
            "val_dta_ci": val_metrics["dta_ci"],
            "val_dta_rm2": val_metrics["dta_rm2"],
        }
        write_epoch_log(epoch_log_path, row)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train loss: {train_metrics['total_loss']:.5f} | "
            f"Val DTA-MSE: {val_mse:.6f} | "
            f"Val CI: {val_metrics['dta_ci']} | "
            f"Val r_m^2: {val_metrics['dta_rm2']}"
        )

        # Correct protocol: select the checkpoint using validation MSE,
        # not test MSE. The test set is not evaluated inside this loop.
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            torch.save(
                {
                    "epoch": epoch,
                    "seed": args.seed,
                    "dataset": dataset,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_mse": best_val_mse,
                    "config": {
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "learning_rate": args.lr,
                    },
                },
                best_checkpoint_path,
            )
            print(f"Saved new best model at epoch {epoch}: {best_model_path}")

    if not best_model_path.is_file():
        raise RuntimeError("Training finished without saving a best model.")

    # Load the validation-selected checkpoint, then evaluate the test set once.
    best_state = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_state)
    test_metrics, test_predictions = evaluate(model, test_loader, device)

    print("\n========== Final test results (best validation checkpoint) ==========")
    print(f"Best epoch: {best_epoch} | Best validation MSE: {best_val_mse:.6f}")
    for key, value in test_metrics.items():
        print(f"{key}: {value}")
    print(f"Best model: {best_model_path}")

    np.savetxt(
        affinity_dir / f"predicted_{run_tag}.txt",
        test_predictions["pred_dta"],
        fmt="%.8f",
    )
    np.savetxt(
        affinity_dir / f"true_{run_tag}.txt",
        test_predictions["true_dta"],
        fmt="%.8f",
    )

    summary_path = log_dir / f"test_results_{run_tag}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(test_metrics.items())

    print(f"Test metrics saved to: {summary_path}")
    print("Training and final test evaluation completed.")


if __name__ == "__main__":
    main()
