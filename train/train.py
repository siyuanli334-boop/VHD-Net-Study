
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import random
import secrets
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("vhdnet_train")


def load_config(path):
    spec = importlib.util.spec_from_file_location("train_config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def set_random_seed():
    seed = secrets.randbits(31)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def build_ordinal_targets(df, config):
    n = len(df)
    v_tot, c_tot = config.NUM_VALVES, config.NUM_CUTS
    y = np.full((n, v_tot, c_tot), np.nan, dtype=np.float32)
    mask = np.zeros((n, v_tot, c_tot), dtype=np.float32)
    grade = np.full((n, v_tot), np.nan, dtype=np.float32)

    for v, (vcol, fcol) in enumerate(zip(config.VALUE_COLUMNS, config.FLAG_COLUMNS)):
        g = df[vcol].astype(str).str.strip().str.lower().map(config.GRADE_MAP).to_numpy(dtype=np.float32)
        known = ~np.isnan(g)
        grade[known, v] = g[known]
        flag = pd.to_numeric(df[fcol], errors="coerce").fillna(0).to_numpy().astype(np.float32)

        c0 = np.where(known, (g >= 1).astype(np.float32), np.where(flag > 0, 1.0, np.nan))
        c1 = flag
        c2 = np.where(known, (g >= 3).astype(np.float32), np.where(flag > 0, np.nan, 0.0))
        for c, cut in enumerate([c0, c1, c2]):
            ok = ~np.isnan(cut)
            y[ok, v, c] = cut[ok]
            mask[ok, v, c] = 1.0

    y[mask == 0] = 0.0
    return y, mask, grade


def build_vhd_flag(df, config):
    out = np.zeros(len(df), dtype=np.int64)
    for fcol in config.FLAG_COLUMNS:
        f = pd.to_numeric(df[fcol], errors="coerce").fillna(0).to_numpy()
        out |= (f > 0).astype(np.int64)
    return out


class MaskedOrdinalBCE(nn.Module):

    def __init__(self, pos_weight=None):
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float(), persistent=False)
        else:
            self.pos_weight = None

    def forward(self, logits, targets, mask):
        logits, targets, mask = logits.float(), targets.float(), mask.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none",
                                                 pos_weight=self.pos_weight)
        return (bce * mask).sum() / mask.sum().clamp_min(1.0)


class EchoNextOrdinalDataset(Dataset):

    def __init__(self, data_dir, split, df, y, mask, grade, tab_mean, tab_std, config):
        self.config = config
        self.y = y.astype(np.float32)
        self.mask = mask.astype(np.float32)
        self.grade = grade.astype(np.float32)
        self.ecg_keys = df["ecg_key"].astype(str).to_numpy()
        self.patient_keys = df["patient_key"].astype(str).to_numpy()
        self._wf_path = data_dir / split / f"EchoNext_{split}_waveforms.npy"
        self._pm_path = data_dir / split / f"EchoNext_{split}_phase_masks.npy"
        if not self._pm_path.exists():
            raise FileNotFoundError(f"缺相位掩码缓存: {self._pm_path}")
        self.wf = None
        self.phase = None
        tab = np.load(data_dir / split / f"EchoNext_{split}_tabular_features.npy").astype(np.float32)[: len(df)]
        self.tab = (tab - tab_mean[None, :]) / (tab_std[None, :] + 1e-8)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["config"] = None
        state["wf"] = None
        state["phase"] = None
        return state

    def _ensure_memmaps(self):
        if self.wf is None:
            self.wf = np.load(self._wf_path, mmap_mode="r")
            self.phase = np.load(self._pm_path, mmap_mode="r")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        self._ensure_memmaps()
        x = np.asarray(self.wf[i], dtype=np.float32)[0].T
        x = torch.from_numpy(np.ascontiguousarray(x))
        tab = torch.from_numpy(self.tab[i])
        ph = torch.from_numpy(np.array(self.phase[i], dtype=np.float32))
        return x, tab, torch.from_numpy(self.y[i]), torch.from_numpy(self.mask[i]), ph


def load_splits(cfg, fold, max_samples=None):
    data_dir = cfg.FOLD_CACHE_DIR / f"fold{fold}"
    splits = [cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT]
    dfs, ys, masks, grades = {}, {}, {}, {}
    for s in splits:
        df = pd.read_csv(data_dir / s / f"EchoNext_metadata_{s}.csv", keep_default_na=False)
        if max_samples:
            df = df.iloc[: max_samples].reset_index(drop=True)
        y, m, g = build_ordinal_targets(df, cfg)
        dfs[s], ys[s], masks[s], grades[s] = df, y, m, g
    tab_tr = np.load(data_dir / cfg.TRAIN_SPLIT
                     / f"EchoNext_{cfg.TRAIN_SPLIT}_tabular_features.npy").astype(np.float32)
    tab_tr = tab_tr[: len(dfs[cfg.TRAIN_SPLIT])]
    tab_mean = tab_tr.mean(axis=0)
    tab_std = tab_tr.std(axis=0)

    datasets = {s: EchoNextOrdinalDataset(data_dir, s, dfs[s], ys[s], masks[s], grades[s],
                                          tab_mean, tab_std, cfg)
                for s in splits}
    return data_dir, dfs, ys, masks, grades, datasets


def masked_metrics(y, p, m):
    v_tot, c_tot = y.shape[1], y.shape[2]
    auroc = np.full((v_tot, c_tot), np.nan)
    auprc = np.full((v_tot, c_tot), np.nan)
    for v in range(v_tot):
        for c in range(c_tot):
            sel = m[:, v, c] > 0
            if sel.sum() == 0 or len(np.unique(y[sel, v, c])) < 2:
                continue
            auroc[v, c] = roc_auc_score(y[sel, v, c], p[sel, v, c])
            auprc[v, c] = average_precision_score(y[sel, v, c], p[sel, v, c])
    return auroc, auprc


def vhd_score(p, cut):
    q = np.clip(p[:, :, cut], 1e-7, 1 - 1e-7)
    return 1.0 - np.prod(1.0 - q, axis=1)


def search_operating_threshold(yy, pp, kind, cfg):
    """kind='se'：满足 Se>=SENS_TARGET 的最高阈值；'sp'：满足 Sp>=SPEC_TARGET 的最低阈值；
    都达不到则回退 F1-max。返回 (阈值, 是否达标)。"""
    grid = np.linspace(0.0, 1.0, cfg.THRESHOLD_GRID)
    target = cfg.SENS_TARGET if kind == "se" else cfg.SPEC_TARGET
    pos = yy > 0.5
    cand, best_t, best_f1 = [], 0.5, -1.0
    for t in grid:
        pred = pp >= t
        tp = float((pred & pos).sum())
        fp = float((pred & ~pos).sum())
        fn = float((~pred & pos).sum())
        tn = float((~pred & ~pos).sum())
        sens = tp / max(tp + fn, 1e-9)
        spec = tn / max(tn + fp, 1e-9)
        ppv = tp / max(tp + fp, 1e-9)
        f1 = 2.0 * ppv * sens / max(ppv + sens, 1e-9)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
        if (kind == "se" and sens >= target) or (kind == "sp" and spec >= target):
            cand.append(float(t))
    if not cand:
        return best_t, False
    return (max(cand) if kind == "se" else min(cand)), True


def point_metrics(pp, yy, t):
    pred = pp >= t
    pos = yy > 0.5
    tp = float((pred & pos).sum())
    fp = float((pred & ~pos).sum())
    fn = float((~pred & pos).sum())
    tn = float((~pred & ~pos).sum())
    sens = tp / max(tp + fn, 1e-9)
    spec = tn / max(tn + fp, 1e-9)
    ppv = tp / max(tp + fp, 1e-9)
    return {"sens": sens, "spec": spec, "ppv": ppv,
            "f1": 2.0 * ppv * sens / max(ppv + sens, 1e-9),
            "acc": (tp + tn) / max(len(yy), 1.0)}


def operating_points(val_p, val_y, val_m, test_p, test_y, test_m,
                     val_vhd_y, val_vhd_s, test_vhd_y, test_vhd_s, cfg):
    """阈值只在验证集上选，冻结后应用到测试集；逐瓣膜 + VHD，se80 / sp80 两个工作点。"""
    c = cfg.SELECT_CUT
    rows, per_valve = [], {k: [] for k in ("se", "sp")}
    for v, name in enumerate(cfg.SHORT_NAMES):
        ok_v = val_m[:, v, c] > 0.5
        ok_t = test_m[:, v, c] > 0.5
        yv, pv = val_y[ok_v, v, c], val_p[ok_v, v, c]
        yt, pt = test_y[ok_t, v, c], test_p[ok_t, v, c]
        for kind in ("se", "sp"):
            t, ok = search_operating_threshold(yv, pv, kind, cfg)
            m = point_metrics(pt, yt, t)
            per_valve[kind].append(m)
            rows.append({"target": name, "op": f"{kind}80", "threshold": t,
                         "achieved": ok, "n_test": len(yt), "n_pos_test": int((yt > 0.5).sum()),
                         **m})
    for kind in ("se", "sp"):
        macro = {k: float(np.mean([m[k] for m in per_valve[kind]]))
                 for k in ("sens", "spec", "ppv", "f1", "acc")}
        rows.append({"target": "MACRO(5 valves)", "op": f"{kind}80", "threshold": np.nan,
                     "achieved": all(r["achieved"] for r in rows
                                     if r["target"] != "VHD" and r["op"] == f"{kind}80"),
                     "n_test": np.nan, "n_pos_test": np.nan,
                     **macro})
    for kind in ("se", "sp"):
        t, ok = search_operating_threshold(val_vhd_y, val_vhd_s, kind, cfg)
        rows.append({"target": "VHD", "op": f"{kind}80", "threshold": t, "achieved": ok,
                     "n_test": int(len(test_vhd_y)),
                     "n_pos_test": int((test_vhd_y > 0.5).sum()),
                     **point_metrics(test_vhd_s, test_vhd_y, t)})
    return pd.DataFrame(rows)


def evaluate_split(model, loader, dataset, device):
    model.eval()
    probs, ys, ms = [], [], []
    with torch.no_grad():
        for x, tab, y, m, ph in tqdm(loader, desc="eval", leave=False):
            logits = model(x.to(device), tab.to(device), phase_mask=ph.to(device))
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
            ys.append(y.numpy())
            ms.append(m.numpy())
    return np.concatenate(probs), np.concatenate(ys), np.concatenate(ms)


def build_model(cfg):
    spec = importlib.util.spec_from_file_location("vhdnet_model", str(cfg.MODEL_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.ValveNetFirstPaper(
        num_tabular_features=cfg.NUM_TABULAR_FEATURES,
        in_channels=12,
        num_classes=cfg.NUM_VALVES,
        dropout_prob=0.5,
        input_len=cfg.INPUT_LEN,
    )
    return model.to(cfg.DEVICE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(Path(__file__).parent / "config.py"))
    parser.add_argument("--fold", type=int, default=None, choices=range(0, 5))
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs
    fold = args.fold if args.fold is not None else cfg.FOLD
    max_samples = args.max_samples if args.max_samples is not None else cfg.MAX_SAMPLES

    seed = set_random_seed()
    logger.info("random seed for this run = %d (not configurable)", seed)

    data_dir, dfs, ys, masks, grades, datasets = load_splits(cfg, fold, max_samples)
    logger.info("data_dir=%s  train=%d  val=%d  test=%d",
                data_dir, len(datasets[cfg.TRAIN_SPLIT]),
                len(datasets[cfg.VAL_SPLIT]), len(datasets[cfg.TEST_SPLIT]))

    pim = cfg.PIN_MEMORY and cfg.DEVICE == "cuda"
    pw = cfg.NUM_WORKERS > 0
    loaders = {
        cfg.TRAIN_SPLIT: DataLoader(datasets[cfg.TRAIN_SPLIT], batch_size=cfg.BATCH_SIZE,
                                    shuffle=True, num_workers=cfg.NUM_WORKERS,
                                    drop_last=True, pin_memory=pim, persistent_workers=pw),
        cfg.VAL_SPLIT: DataLoader(datasets[cfg.VAL_SPLIT], batch_size=cfg.BATCH_SIZE,
                                  shuffle=False, num_workers=cfg.NUM_WORKERS,
                                  pin_memory=pim, persistent_workers=pw),
        cfg.TEST_SPLIT: DataLoader(datasets[cfg.TEST_SPLIT], batch_size=cfg.BATCH_SIZE,
                                   shuffle=False, num_workers=cfg.NUM_WORKERS,
                                   pin_memory=pim, persistent_workers=pw),
    }

    vhd_y = {s: build_vhd_flag(dfs[s], cfg) for s in [cfg.TRAIN_SPLIT, cfg.VAL_SPLIT, cfg.TEST_SPLIT]}

    y_tr, m_tr = ys[cfg.TRAIN_SPLIT], masks[cfg.TRAIN_SPLIT]
    pos_weight = np.ones((cfg.NUM_VALVES, cfg.NUM_CUTS), dtype=np.float32)
    for v in range(cfg.NUM_VALVES):
        for c in range(cfg.NUM_CUTS):
            sel = m_tr[:, v, c] > 0
            n_pos = float(y_tr[sel, v, c].sum())
            n_neg = float(sel.sum()) - n_pos
            if n_pos > 0:
                pos_weight[v, c] = min(n_neg / n_pos, cfg.POS_WEIGHT_CAP)

    model = build_model(cfg)
    criterion = MaskedOrdinalBCE(pos_weight=torch.from_numpy(pos_weight).to(cfg.DEVICE))
    optimizer = optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE,
                            weight_decay=cfg.WEIGHT_DECAY)
    steps = max(len(loaders[cfg.TRAIN_SPLIT]), 1)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.LEARNING_RATE,
        total_steps=max(cfg.EPOCHS * steps, 1),
        pct_start=cfg.SCHEDULER_PCT_START,
        div_factor=cfg.SCHEDULER_DIV_FACTOR,
        final_div_factor=cfg.SCHEDULER_FINAL_DIV,
    )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(cfg.OUTPUT_DIR) / f"fold{fold}" / stamp
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "run_meta.json").write_text(json.dumps({
        "fold": fold, "seed": seed, "config": str(Path(args.config).resolve()),
        "max_samples": max_samples,
    }, indent=2), encoding="utf-8")
    logger.info("run dir = %s", exp_dir)

    best_score, best_epoch, bad = -np.inf, -1, 0
    history = []

    if not args.eval_only:
        for epoch in range(1, cfg.EPOCHS + 1):
            model.train()
            running, nb = 0.0, 0
            for x, tab, y, m, ph in tqdm(loaders[cfg.TRAIN_SPLIT],
                                         desc=f"epoch {epoch}", leave=False):
                x, tab, y, m, ph = (x.to(cfg.DEVICE), tab.to(cfg.DEVICE), y.to(cfg.DEVICE),
                                    m.to(cfg.DEVICE), ph.to(cfg.DEVICE))
                optimizer.zero_grad()
                logits = model(x, tab, phase_mask=ph)
                loss = criterion(logits, y, m)
                if not torch.isfinite(loss):
                    optimizer.zero_grad()
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                optimizer.step()
                scheduler.step()
                running += loss.item()
                nb += 1

            val_p, val_y, val_m = evaluate_split(model, loaders[cfg.VAL_SPLIT],
                                                 datasets[cfg.VAL_SPLIT], cfg.DEVICE)
            val_auroc, val_auprc = masked_metrics(val_y, val_p, val_m)
            score = vhd_score(val_p, cfg.SELECT_CUT)
            sel = float(roc_auc_score(vhd_y[cfg.VAL_SPLIT], score))
            sel_auprc = float(average_precision_score(vhd_y[cfg.VAL_SPLIT], score))

            history.append({
                "epoch": epoch,
                "train_loss": running / max(nb, 1),
                "val_auroc_mean": float(np.nanmean(val_auroc[:, cfg.SELECT_CUT])),
                "val_auprc_mean": float(np.nanmean(val_auprc[:, cfg.SELECT_CUT])),
                "val_vhd_noisy_or_auroc": sel,
                "val_vhd_noisy_or_auprc": sel_auprc,
            })
            logger.info("e%d loss=%.4f | valAUROC=%.4f valAUPRC=%.4f | VHD AUROC=%.4f AUPRC=%.4f",
                        epoch, running / max(nb, 1),
                        history[-1]["val_auroc_mean"], history[-1]["val_auprc_mean"],
                        sel, sel_auprc)

            if sel_auprc > best_score:
                best_score, best_epoch, bad = sel_auprc, epoch, 0
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "val_vhd_auprc": sel_auprc, "seed": seed}, exp_dir / "best_model.pth")
            else:
                bad += 1
                if bad >= cfg.PATIENCE:
                    logger.info("early stop at epoch %d (best %d)", epoch, best_epoch)
                    break
            pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)

        pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)
        ckpt_path = exp_dir / "best_model.pth"
    else:
        if not args.checkpoint:
            raise SystemExit("--eval_only 需要 --checkpoint")
        ckpt_path = Path(args.checkpoint)

    state = torch.load(ckpt_path, map_location=cfg.DEVICE, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)

    test_p, test_y, test_m = evaluate_split(model, loaders[cfg.TEST_SPLIT],
                                            datasets[cfg.TEST_SPLIT], cfg.DEVICE)
    auroc, auprc = masked_metrics(test_y, test_p, test_m)
    rows = []
    for v, name in enumerate(cfg.SHORT_NAMES):
        sel_mask = test_m[:, v, cfg.SELECT_CUT] > 0
        rows.append({"target": name,
                     "n_eval": int(sel_mask.sum()),
                     "n_pos": int(test_y[sel_mask, v, cfg.SELECT_CUT].sum()),
                     "auroc": auroc[v, cfg.SELECT_CUT],
                     "auprc": auprc[v, cfg.SELECT_CUT]})
    score = vhd_score(test_p, cfg.SELECT_CUT)
    rows.append({"target": "VHD",
                 "n_eval": len(score),
                 "n_pos": int(vhd_y[cfg.TEST_SPLIT].sum()),
                 "auroc": roc_auc_score(vhd_y[cfg.TEST_SPLIT], score),
                 "auprc": average_precision_score(vhd_y[cfg.TEST_SPLIT], score)})
    out = pd.DataFrame(rows)
    out.to_csv(exp_dir / "test_metrics.csv", index=False)

    val_p, val_y, val_m = evaluate_split(model, loaders[cfg.VAL_SPLIT],
                                         datasets[cfg.VAL_SPLIT], cfg.DEVICE)
    op = operating_points(val_p, val_y, val_m, test_p, test_y, test_m,
                          vhd_y[cfg.VAL_SPLIT], vhd_score(val_p, cfg.SELECT_CUT),
                          vhd_y[cfg.TEST_SPLIT], score, cfg)
    op.to_csv(exp_dir / "test_operating_points.csv", index=False)
    logger.info("operating points (cut=%s, thresholds from val):\n%s",
                cfg.CUT_NAMES[cfg.SELECT_CUT],
                op.drop(columns=["achieved"]).to_string(
                    index=False, float_format=lambda x: f"{x:.4f}"))
    logger.info("test metrics (cut=%s):\n%s", cfg.CUT_NAMES[cfg.SELECT_CUT],
                out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
