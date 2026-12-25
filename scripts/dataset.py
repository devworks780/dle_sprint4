import albumentations as A
import pandas as pd
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
from torch.utils.data import Dataset, DataLoader, default_collate


def load_dishes(data_dir):
    dishes = pd.read_csv(data_dir / "dish.csv")
    names = pd.read_csv(data_dir / "ingredients.csv").set_index("id")["ingr"]
    if not names.index.is_unique or names.isna().any():
        raise ValueError("Invalid ingredient dictionary")

    def decode(value):
        if pd.isna(value):
            return ""
        # Сохраняем порядок продуктов при замене технических ID на названия.
        ids = [int(token.strip().removeprefix("ingr_")) for token in value.split(";") if token.strip()]
        return ", ".join(names.loc[ids])

    dishes["ingredients"] = dishes["ingredients"].map(decode)
    return dishes


class DishDataset(Dataset):
    def __init__(self, rows, cfg, training):
        self.rows = rows.reset_index(drop=True)
        self.image_dir = cfg.DATA_DIR / "images"
        # Дополнительный обрезанный кадр используется только как обучающий вариант.
        self.crop_fractions = (cfg.CENTER_CROP_FRACTION,)
        if training and cfg.TRAIN_CROP_VARIANT is not None:
            if not cfg.ALL_AUGMENTATION_VARIANTS or not 0 < cfg.TRAIN_CROP_VARIANT < cfg.CENTER_CROP_FRACTION:
                raise ValueError("TRAIN_CROP_VARIANT requires all augmentations and a smaller crop fraction")
            self.crop_fractions += (cfg.TRAIN_CROP_VARIANT,)
        if not 0 < cfg.CENTER_CROP_FRACTION <= 1:
            raise ValueError("CENTER_CROP_FRACTION must be in (0, 1]")
        def compose(augmentations):
            return A.Compose([
                A.LongestMaxSize(max_size=cfg.IMAGE_SIZE),
                A.PadIfNeeded(min_height=cfg.IMAGE_SIZE, min_width=cfg.IMAGE_SIZE),
                *augmentations, A.Normalize(), ToTensorV2(),
            ], seed=cfg.SEED)

        if training and cfg.ALL_AUGMENTATION_VARIANTS:
            def tone():
                return A.RandomBrightnessContrast(
                    brightness_limit=(0.08, 0.08), contrast_limit=(0.08, 0.08), p=1)

            # Четыре явные версии каждого кадра включаются в одну эпоху.
            self.transforms = [
                compose([]),
                compose([A.HorizontalFlip(p=1)]),
                compose([tone()]),
                compose([A.HorizontalFlip(p=1), tone()]),
            ]
        elif training:
            self.transforms = [compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(
                brightness_limit=0.1, contrast_limit=0.1, p=0.3)])]
        else:
            self.transforms = [compose([])]

    def __len__(self):
        return len(self.rows) * len(self.crop_fractions) * len(self.transforms)

    def __getitem__(self, index):
        # Индекс определяет блюдо, геометрию кадра и вариант преобразования.
        row_index, view = divmod(index, len(self.crop_fractions) * len(self.transforms))
        crop_index, variant = divmod(view, len(self.transforms))
        crop_fraction = self.crop_fractions[crop_index]
        row = self.rows.iloc[row_index]
        with Image.open(self.image_dir / row.dish_id / "rgb.png") as photo:
            photo = photo.convert("RGB")
            if crop_fraction < 1.0:
                # Центральную обрезку делаем до масштабирования и аугментаций.
                width, height = photo.size
                crop_width = max(1, round(width * crop_fraction))
                crop_height = max(1, round(height * crop_fraction))
                left, top = (width - crop_width) // 2, (height - crop_height) // 2
                photo = photo.crop((left, top, left + crop_width, top + crop_height))
            image = self.transforms[variant](image=np.asarray(photo))["image"]
        return image, row.ingredients, np.float32(row.total_calories), np.float32(row.total_mass), row.dish_id


class DishCollator:
    def __init__(self, tokenizer, max_tokens):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, samples):
        images, ingredients, targets, masses, dish_ids = default_collate(samples)
        # Дополняем токены до длины самой длинной последовательности в батче.
        tokens = self.tokenizer(list(ingredients), padding=True, truncation=True,
                                max_length=self.max_tokens, return_tensors="pt")
        return images, tokens, targets, masses, dish_ids


def make_loader(rows, cfg, tokenizer, training=False, generator=None):
    return DataLoader(DishDataset(rows, cfg, training), batch_size=cfg.BATCH_SIZE,
                      shuffle=training, num_workers=cfg.WORKERS, generator=generator,
                      pin_memory=cfg.DEVICE.startswith("cuda"),
                      collate_fn=DishCollator(tokenizer, cfg.MAX_TOKENS))
