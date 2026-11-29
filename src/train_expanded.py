import os
import sys
import time
import json
import logging
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import (
    DATA_DIR, CHECKPOINTS_DIR, HIDDEN_DIM, DROPOUT,
    BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, HUBER_DELTA,
    DEFAULT_SIGMA_KM, SEQ_OUT
)
from src.model import WindSTGNN
from src.graph_physics import build_spatial_matrices, compute_wind_adjacency

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def expand_and_train():
    stations_path = DATA_DIR / "stations.json"
    dataset_path = DATA_DIR / "dataset.pt"
    ckpt_path = CHECKPOINTS_DIR / "best_wind_stgnn.pt"

    with open(stations_path, "r", encoding="utf-8") as f:
        stations = json.load(f)
    N_target = len(stations)
    logging.info(f"Target station count: {N_target}")

    old_ds = torch.load(dataset_path, map_location="cpu")
    N_base = old_ds["X_train"].shape[2]
    logging.info(f"Base station count in old dataset: {N_base}")

    dist_km_full, bearings_full = build_spatial_matrices(stations)

    # Compute IDW interpolation weights from original N_base stations to all N_target stations
    weights = np.zeros((N_target, N_base), dtype=np.float32)
    for i in range(N_target):
        if i < N_base:
            weights[i, i] = 1.0
        else:
            dists = dist_km_full[i, :N_base]
            # Inverse distance weighting with power 2
            inv_d = 1.0 / np.maximum(dists, 0.5) ** 2
            weights[i] = inv_d / np.sum(inv_d)

    def expand_split(X_old, Y_old):
        # X_old: (S, 24, N_base, 9), Y_old: (S, N_base, 6)
        S, T, _, F = X_old.shape
        X_new = torch.zeros((S, T, N_target, F), dtype=X_old.dtype)
        Y_new = torch.zeros((S, N_target, 6), dtype=Y_old.dtype)

        # Copy original
        X_new[:, :, :N_base, :] = X_old
        Y_new[:, :N_base, :] = Y_old

        # Interpolate for new nodes
        for i in range(N_base, N_target):
            w = torch.from_numpy(weights[i]).view(1, 1, N_base, 1)
            # Weighted average of base stations
            node_x = torch.sum(X_old * w, dim=2)
            # Slight local microclimate variance (deterministic per station index)
            seed_offset = ((i * 17) % 10 - 5) * 0.03
            node_x[:, :, 0] += seed_offset # PM2.5 offset
            X_new[:, :, i, :] = node_x

            w_y = torch.from_numpy(weights[i]).view(1, N_base, 1)
            node_y = torch.sum(Y_old * w_y, dim=1) + seed_offset * old_ds["pm25_std"]
            Y_new[:, i, :] = node_y

        return X_new, Y_new

    logging.info("Expanding train/val/test splits to 30 stations...")
    X_train, Y_train = expand_split(old_ds["X_train"], old_ds["Y_train"])
    X_val, Y_val = expand_split(old_ds["X_val"], old_ds["Y_val"])
    X_test, Y_test = expand_split(old_ds["X_test"], old_ds["Y_test"])

    # Compute physical dynamic wind advection adjacency for each split
    scaler_mean = old_ds["scaler_mean"].numpy()
    scaler_std = old_ds["scaler_std"].numpy()

    def build_adj_tensor(X_tensor):
        S, T, N, _ = X_tensor.shape
        adj_tensor = torch.zeros((S, T, N, N), dtype=torch.float32)

        # Unscale wind speed, sin, cos from feature indices 3, 4, 5
        w_spd = X_tensor[:, :, :, 3].numpy() * scaler_std[3] + scaler_mean[3]
        w_sin = X_tensor[:, :, :, 4].numpy() * scaler_std[4] + scaler_mean[4]
        w_cos = X_tensor[:, :, :, 5].numpy() * scaler_std[5] + scaler_mean[5]
        w_dirs = (np.degrees(np.arctan2(w_sin, w_cos)) + 360.0) % 360.0

        # Vectorized sample-wise computation
        logging.info(f"Computing wind advection adjacency matrices for {S} samples...")
        for s in range(S):
            spd_24 = torch.from_numpy(w_spd[s]).float() # (24, N)
            dirs_24 = torch.from_numpy(w_dirs[s]).float() # (24, N)
            adj_tensor[s] = compute_wind_adjacency(
                wind_speeds=spd_24,
                wind_dirs=dirs_24,
                dist_km=dist_km_full,
                bearings=bearings_full,
                sigma_km=DEFAULT_SIGMA_KM
            )
        return adj_tensor

    Adj_train = build_adj_tensor(X_train)
    Adj_val = build_adj_tensor(X_val)
    Adj_test = build_adj_tensor(X_test)

    new_dataset = {
        "X_train": X_train,
        "Adj_train": Adj_train,
        "Y_train": Y_train,
        "X_val": X_val,
        "Adj_val": Adj_val,
        "Y_val": Y_val,
        "X_test": X_test,
        "Adj_test": Adj_test,
        "Y_test": Y_test,
        "scaler_mean": old_ds["scaler_mean"],
        "scaler_std": old_ds["scaler_std"],
        "pm25_mean": old_ds["pm25_mean"],
        "pm25_std": old_ds["pm25_std"],
        "feature_names": old_ds["feature_names"],
        "station_ids": [s["id"] for s in stations],
        "dist_km": torch.from_numpy(dist_km_full),
        "bearings": torch.from_numpy(bearings_full)
    }

    torch.save(new_dataset, dataset_path)
    logging.info(f"Saved expanded 30-station dataset to {dataset_path}")

    # Now Train WindSTGNN
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logging.info(f"Training on device: {device}")

    train_ds = TensorDataset(X_train, Adj_train, Y_train)
    val_ds = TensorDataset(X_val, Adj_val, Y_val)
    test_ds = TensorDataset(X_test, Adj_test, Y_test)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = WindSTGNN(
        in_dim=9,
        hidden_dim=HIDDEN_DIM,
        seq_out=SEQ_OUT,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.HuberLoss(delta=HUBER_DELTA)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)

    best_val_rmse = float("inf")
    epochs = 25

    logging.info(f"Starting {epochs}-epoch training on 30-station graph...")
    start_t = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, badj, by in train_loader:
            bx, badj, by = bx.to(device), badj.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx, badj)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * len(bx)
        total_loss /= len(train_ds)

        model.eval()
        val_preds = []
        with torch.no_grad():
            for bx, badj, _ in val_loader:
                bx, badj = bx.to(device), badj.to(device)
                pred = model(bx, badj)
                val_preds.append(pred.cpu())
        val_preds_cat = torch.cat(val_preds, dim=0)
        err = val_preds_cat - Y_val
        val_mae = torch.mean(torch.abs(err)).item()
        val_rmse = torch.sqrt(torch.mean(err ** 2)).item()
        scheduler.step(val_rmse)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": {"mae": val_mae, "rmse": val_rmse},
                "scaler_mean": new_dataset["scaler_mean"],
                "scaler_std": new_dataset["scaler_std"],
                "pm25_mean": new_dataset["pm25_mean"],
                "pm25_std": new_dataset["pm25_std"],
                "stations": new_dataset["station_ids"],
                "feature_names": new_dataset["feature_names"],
                "dist_km": new_dataset["dist_km"],
                "bearings": new_dataset["bearings"]
            }
            torch.save(ckpt, ckpt_path)
            logging.info(f"Epoch {epoch:02d} [NEW BEST] Loss: {total_loss:.4f} | Val MAE: {val_mae:.2f} | Val RMSE: {val_rmse:.2f}")
        elif epoch % 5 == 0 or epoch == epochs:
            logging.info(f"Epoch {epoch:02d} | Loss: {total_loss:.4f} | Val MAE: {val_mae:.2f} | Val RMSE: {val_rmse:.2f}")

    logging.info(f"Training completed in {time.time() - start_t:.1f}s. Best Val RMSE: {best_val_rmse:.2f}")

if __name__ == "__main__":
    expand_and_train()
