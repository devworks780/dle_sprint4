from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Пути считаются относительно корня репозитория при запуске ноутбука.
    DATA_DIR: Path = Path("data")
    CHECKPOINT: Path = Path("artifacts/calorie_model.pt")
    IMAGE_MODEL: str = "resnet18"
    TEXT_MODEL: str = "distilbert-base-uncased-distilled-squad"
    IMAGE_WEIGHTS: Path = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    BATCH_SIZE: int = 16
    IMAGE_SIZE: int = 96
    MAX_TOKENS: int = 64
    EPOCHS: int = 12
    PATIENCE: int = 5
    VALIDATION_SIZE: float = 0.15
    TEXT_LR: float = 2e-5
    IMAGE_LR: float = 1e-4
    CLASSIFIER_LR: float = 1e-3
    SEED: int = 42
    WORKERS: int = 0
    DEVICE: str = "cpu"
    CPU_THREADS: int = 6
    INIT_CHECKPOINT: Path | None = None
    MASS_LOSS_WEIGHT: float = 0.0
    CENTER_CROP_FRACTION: float = 1.0
    CROSS_ATTENTION: bool = False
    ALL_AUGMENTATION_VARIANTS: bool = False
    TRAIN_CROP_VARIANT: float | None = None
    USE_MEASURED_MASS: bool = False
    COSINE_DECAY: bool = False
    PREDICT_DENSITY: bool = False


def high_resolution_config(base=None):
    base = Config() if base is None else base
    return replace(base, DEVICE="mps", IMAGE_SIZE=160, EPOCHS=8, PATIENCE=4,
                   IMAGE_LR=3e-5, TEXT_LR=5e-6, CLASSIFIER_LR=2e-4,
                   INIT_CHECKPOINT=base.CHECKPOINT, CHECKPOINT=Path("artifacts/calorie_model_mps160.pt"))


def auxiliary_mass_config(base=None):
    high_resolution = high_resolution_config(base)
    return replace(high_resolution, EPOCHS=6, MASS_LOSS_WEIGHT=0.3,
                   INIT_CHECKPOINT=high_resolution.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps160_mass.pt"))


def full_resolution_config(base=None):
    auxiliary = auxiliary_mass_config(base)
    return replace(auxiliary, IMAGE_SIZE=224, EPOCHS=5, PATIENCE=3,
                   IMAGE_LR=1e-5, TEXT_LR=3e-6, CLASSIFIER_LR=1e-4,
                   INIT_CHECKPOINT=auxiliary.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_mass.pt"))


def cropped_config(base=None):
    full = full_resolution_config(base)
    return replace(full, CENTER_CROP_FRACTION=0.85, EPOCHS=5, PATIENCE=3,
                   INIT_CHECKPOINT=full.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_crop.pt"))


def attention_config(base=None):
    full = full_resolution_config(base)
    return replace(full, CROSS_ATTENTION=True, EPOCHS=5,
                   INIT_CHECKPOINT=full.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_attention.pt"))


def attention_control_config(base=None):
    return replace(attention_config(base), CROSS_ATTENTION=False,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_control.pt"))


def all_augmentations_config(base=None):
    full = full_resolution_config(base)
    return replace(full, ALL_AUGMENTATION_VARIANTS=True, EPOCHS=3, PATIENCE=3,
                   INIT_CHECKPOINT=full.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_all_aug.pt"))


def all_augmentations_with_crop_config(base=None):
    augmented = all_augmentations_config(base)
    return replace(augmented, TRAIN_CROP_VARIANT=0.85, EPOCHS=1,
                   INIT_CHECKPOINT=augmented.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_all_aug_crop.pt"))


def measured_mass_aux_config(base=None):
    full = full_resolution_config(base)
    return replace(full, USE_MEASURED_MASS=True, EPOCHS=5, PATIENCE=3,
                   IMAGE_LR=1e-5, TEXT_LR=3e-6, CLASSIFIER_LR=3e-4,
                   INIT_CHECKPOINT=full.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_measured_mass.pt"))


def measured_mass_config(base=None):
    measured = measured_mass_aux_config(base)
    return replace(measured, MASS_LOSS_WEIGHT=0.0,
                   INIT_CHECKPOINT=measured.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_measured_mass_calories_only.pt"))


def longer_measured_mass_config(base=None):
    current = measured_mass_config(base)
    return replace(current, EPOCHS=8, PATIENCE=8,
                   IMAGE_LR=5e-6, TEXT_LR=1.5e-6, CLASSIFIER_LR=1.5e-4, COSINE_DECAY=True,
                   INIT_CHECKPOINT=current.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_measured_mass_longer.pt"))


def density_config(base=None):
    # Итоговый вариант продолжает обучение модели с измеренной массой.
    current = longer_measured_mass_config(base)
    return replace(current, PREDICT_DENSITY=True, EPOCHS=6, PATIENCE=4,
                   IMAGE_LR=1e-5, TEXT_LR=2e-6, CLASSIFIER_LR=3e-4,
                   INIT_CHECKPOINT=current.CHECKPOINT,
                   CHECKPOINT=Path("artifacts/calorie_model_mps224_density.pt"))
