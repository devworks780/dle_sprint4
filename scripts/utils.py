import random
from dataclasses import replace

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import (
    Config,
    auxiliary_mass_config,
    density_config,
    full_resolution_config,
    high_resolution_config,
    longer_measured_mass_config,
    measured_mass_aux_config,
    measured_mass_config,
)
from .dataset import load_dishes, make_loader


class CalorieModel(nn.Module):
    def __init__(self, cfg, pretrained=True, text_config=None):
        super().__init__()
        local_weights = cfg.IMAGE_WEIGHTS
        overlay = {"file": str(local_weights)} if local_weights.is_file() else None
        self.image_encoder = timm.create_model(cfg.IMAGE_MODEL, pretrained=pretrained, num_classes=0,
                                               pretrained_cfg_overlay=overlay)
        self.text_encoder = (AutoModel.from_pretrained(cfg.TEXT_MODEL, local_files_only=True) if pretrained
                             else AutoModel.from_config(text_config))
        self.image_projection = nn.Sequential(nn.Linear(self.image_encoder.num_features, 128), nn.GELU())
        self.text_projection = nn.Sequential(nn.Linear(self.text_encoder.config.hidden_size, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.mass_head = nn.Linear(256, 1) if cfg.MASS_LOSS_WEIGHT else None
        self.predict_density = cfg.PREDICT_DENSITY
        self.requires_measured_mass = cfg.USE_MEASURED_MASS or self.predict_density
        self.measured_mass_projection = nn.Sequential(
            nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 256)
        ) if cfg.USE_MEASURED_MASS and not self.predict_density else None
        if self.measured_mass_projection is not None:
            nn.init.zeros_(self.measured_mass_projection[-1].weight)
            nn.init.zeros_(self.measured_mass_projection[-1].bias)
        self.cross_attention = nn.MultiheadAttention(128, 4, batch_first=True) if cfg.CROSS_ATTENTION else None
        if self.cross_attention is not None:
            nn.init.zeros_(self.cross_attention.out_proj.weight)
            nn.init.zeros_(self.cross_attention.out_proj.bias)

    def forward(self, images, tokens, measured_mass=None):
        if self.requires_measured_mass and measured_mass is None:
            raise ValueError("Measured portion mass is required for this model")
        hidden = self.text_encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        # Токены заполнения не участвуют в среднем векторе состава.
        text = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        if self.cross_attention is None:
            image = self.image_projection(self.image_encoder(images))
        else:
            # Текстовые токены обращаются к пространственным признакам снимка.
            features = self.image_encoder.forward_features(images)
            image = self.image_projection(self.image_encoder.forward_head(features))
            regions = self.image_projection(features.flatten(2).transpose(1, 2))
            attended, _ = self.cross_attention(self.text_projection(hidden), regions, regions, need_weights=False)
            image = image + (attended * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        combined = torch.cat((image, self.text_projection(text)), dim=1)
        mass = self.mass_head(combined).squeeze(-1) * 200 if self.mass_head is not None else None
        if self.measured_mass_projection is not None:
            mass_feature = (measured_mass / 200).log1p().unsqueeze(1)
            combined = combined + self.measured_mass_projection(mass_feature)
        estimate = self.head(combined).squeeze(-1)
        if self.predict_density:
            # Сеть оценивает ккал на 100 г. Измеренная масса переводит их в ккал порции.
            calories_per_100g = estimate * 125
            calories = calories_per_100g * measured_mass / 100
        else:
            calories = estimate * 250
        return calories, mass


def run_epoch(model, loader, device, criterion, optimizer=None, mass_weight=0.0, flip=False):
    training = optimizer is not None
    model.train(training)
    records = []
    with torch.set_grad_enabled(training):
        for images, tokens, targets, masses, dish_ids in loader:
            targets = targets.to(device, non_blocking=True)
            measured_mass = masses.to(device) if model.requires_measured_mass else None
            if training:
                optimizer.zero_grad(set_to_none=True)
            images, tokens = images.to(device, non_blocking=True), tokens.to(device)
            predictions, predicted_mass = model(images, tokens, measured_mass)
            if flip:
                # Отражение при оценке используется для усреднения прогнозов.
                flipped_predictions, _ = model(images.flip(-1), tokens, measured_mass)
                predictions = (predictions + flipped_predictions) / 2
            loss = criterion(predictions, targets)
            if training:
                if mass_weight:
                    loss = loss + mass_weight * criterion(predicted_mass, masses.to(device))
                loss.backward()
                optimizer.step()
            records.extend(zip(dish_ids, targets.cpu().tolist(), predictions.detach().cpu().tolist()))
    # Считаем MAE по блюдам, чтобы неполный последний батч имел корректный вес.
    results = pd.DataFrame(records, columns=["dish_id", "actual", "prediction"])
    results["absolute_error"] = (results["actual"] - results["prediction"]).abs()
    return results


def train(cfg):
    # Фиксируем сплит, перемешивание, аугментации и инициализацию параметров.
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(cfg.DEVICE)
    if device.type == "cpu":
        torch.set_num_threads(cfg.CPU_THREADS)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select the GPU kernel on the training VM.")

    dishes = load_dishes(cfg.DATA_DIR)
    # Для обучения и выбора чекпойнта используем только исходный split train.
    rows = dishes.loc[dishes["split"].eq("train")]
    train_rows, val_rows = train_test_split(rows, test_size=cfg.VALIDATION_SIZE, random_state=cfg.SEED)
    tokenizer = AutoTokenizer.from_pretrained(cfg.TEXT_MODEL, local_files_only=True)
    generator = torch.Generator().manual_seed(cfg.SEED)
    train_loader = make_loader(train_rows, cfg, tokenizer, training=True, generator=generator)
    val_loader = make_loader(val_rows, cfg, tokenizer)
    if cfg.INIT_CHECKPOINT is None:
        model = CalorieModel(cfg)
    else:
        # При дообучении переносим общие веса и исключаем удалённые головы.
        initial = torch.load(cfg.INIT_CHECKPOINT, map_location="cpu", weights_only=True)
        settings = initial["text_config"].copy()
        text_config = AutoConfig.for_model(settings.pop("model_type"), **settings)
        model = CalorieModel(cfg, pretrained=False, text_config=text_config)
        initial_weights = initial["weights"]
        if model.mass_head is None:
            initial_weights = {name: value for name, value in initial_weights.items()
                               if not name.startswith("mass_head.")}
        if model.predict_density:
            initial_weights = {name: value for name, value in initial_weights.items()
                               if not name.startswith("measured_mass_projection.")}
        missing, unexpected = model.load_state_dict(initial_weights, strict=False)
        allowed_missing = {"mass_head.weight", "mass_head.bias"}
        if model.cross_attention is not None:
            allowed_missing.update(f"cross_attention.{name}" for name in model.cross_attention.state_dict())
        if model.measured_mass_projection is not None:
            allowed_missing.update(f"measured_mass_projection.{name}"
                                   for name in model.measured_mass_projection.state_dict())
        if unexpected or set(missing) - allowed_missing:
            raise RuntimeError(f"Incompatible initial checkpoint: missing={missing}, unexpected={unexpected}")
        del initial_weights, initial
    model = model.to(device)
    # Разные скорости для предобученных энкодеров и новых слоёв.
    parameter_groups = [
        {"params": model.text_encoder.parameters(), "lr": cfg.TEXT_LR},
        {"params": model.image_encoder.parameters(), "lr": cfg.IMAGE_LR},
        {"params": model.text_projection.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.image_projection.parameters(), "lr": cfg.CLASSIFIER_LR},
        {"params": model.head.parameters(), "lr": cfg.CLASSIFIER_LR},
    ]
    if model.mass_head is not None:
        parameter_groups.append({"params": model.mass_head.parameters(), "lr": cfg.CLASSIFIER_LR})
    if model.cross_attention is not None:
        parameter_groups.append({"params": model.cross_attention.parameters(), "lr": cfg.CLASSIFIER_LR})
    if model.measured_mass_projection is not None:
        parameter_groups.append({"params": model.measured_mass_projection.parameters(), "lr": cfg.CLASSIFIER_LR})
    optimizer = AdamW(parameter_groups)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS) if cfg.COSINE_DECAY else None
    # Ошибка считается для калорийности всей порции, даже при прогнозе на 100 г.
    criterion = nn.L1Loss()
    cfg.CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(cfg.CHECKPOINT.with_suffix(".tokenizer"))
    best_mae, stale_epochs = float("inf"), 0
    history = []
    baseline = (val_rows["total_calories"] - train_rows["total_calories"].median()).abs().mean()
    print(f"Устройство: {device} | train: {len(train_rows)} | val: {len(val_rows)} | MAE медианы: {baseline:.2f}", flush=True)
    print(f"Обучающих примеров за эпоху: {len(train_loader.dataset)}", flush=True)

    for epoch in range(1, cfg.EPOCHS + 1):
        train_mae = run_epoch(model, train_loader, device, criterion, optimizer,
                              cfg.MASS_LOSS_WEIGHT)["absolute_error"].mean()
        val_mae = run_epoch(model, val_loader, device, criterion)["absolute_error"].mean()
        if not np.isfinite([train_mae, val_mae]).all():
            raise RuntimeError("Non-finite training or validation MAE")
        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        print(f"Эпоха {epoch:02d} | train MAE {train_mae:.2f} | val MAE {val_mae:.2f}", flush=True)
        if val_mae < best_mae:
            best_mae, stale_epochs = val_mae, 0
            temporary_path = cfg.CHECKPOINT.with_suffix(".tmp")
            # Готовый файл заменяет предыдущий чекпойнт только после записи весов.
            torch.save({"weights": model.state_dict(), "epoch": epoch, "val_mae": float(val_mae),
                        "text_config": model.text_encoder.config.to_dict()}, temporary_path)
            temporary_path.replace(cfg.CHECKPOINT)
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.PATIENCE:
                break
        if scheduler is not None:
            scheduler.step()
    history = pd.DataFrame(history)
    history.to_csv(cfg.CHECKPOINT.with_suffix(".csv"), index=False)
    return history


def train_final_model(reuse_intermediate=True):
    """Воспроизводим цепочку обучения итогового чекпойнта."""
    base = Config()
    stages = (
        base, high_resolution_config(base), auxiliary_mass_config(base),
        full_resolution_config(base), measured_mass_aux_config(base),
        measured_mass_config(base), longer_measured_mass_config(base),
        density_config(base),
    )
    # На Mac используем исходные настройки, на других машинах доступен CPU.
    for index, stage in enumerate(stages, start=1):
        is_final = index == len(stages)
        if reuse_intermediate and not is_final and stage.CHECKPOINT.is_file():
            continue
        if stage.DEVICE == "mps" and not torch.backends.mps.is_available():
            stage = replace(stage, DEVICE="cpu")
        print(f"Шаг {index}/{len(stages)} | {stage.CHECKPOINT.name}", flush=True)
        history = train(stage)
    return history


def predict(cfg, split="test", flip=False):
    device = torch.device(cfg.DEVICE)
    if device.type == "cpu":
        torch.set_num_threads(cfg.CPU_THREADS)
    # Восстанавливаем архитектуру и токенизатор из сохранённых артефактов.
    checkpoint = torch.load(cfg.CHECKPOINT, map_location="cpu", weights_only=True)
    text_settings = checkpoint["text_config"].copy()
    text_config = AutoConfig.for_model(text_settings.pop("model_type"), **text_settings)
    model = CalorieModel(cfg, pretrained=False, text_config=text_config).to(device)
    model.load_state_dict(checkpoint["weights"])
    tokenizer = AutoTokenizer.from_pretrained(cfg.CHECKPOINT.with_suffix(".tokenizer"))
    dishes = load_dishes(cfg.DATA_DIR)
    if split == "val":
        rows = dishes.loc[dishes["split"].eq("train")]
        _, rows = train_test_split(rows, test_size=cfg.VALIDATION_SIZE, random_state=cfg.SEED)
    elif split == "test":
        rows = dishes.loc[dishes["split"].eq("test")]
    else:
        raise ValueError(f"Unknown evaluation split: {split}")
    loader = make_loader(rows, cfg, tokenizer)
    results = run_epoch(model, loader, device, nn.L1Loss(), flip=flip)
    return results.merge(rows[["dish_id", "ingredients", "total_mass"]], on="dish_id", validate="one_to_one")


def predict_test(cfg):
    return predict(cfg, split="test")
