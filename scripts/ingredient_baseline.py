from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from .dataset import load_dishes


def _ingredient_features(rows):
    return [
        {f"ingredient:{name.strip()}": 1 for name in text.split(", ") if name.strip()}
        for text in rows["ingredients"]
    ]


def ingredient_mass_baseline(cfg, split="val"):
    """Оцениваем калорийность на 100 г по составу и пересчитываем её на порцию."""
    dishes = load_dishes(cfg.DATA_DIR)
    train = dishes.loc[dishes["split"].eq("train")]
    train, validation = train_test_split(
        train, test_size=cfg.VALIDATION_SIZE, random_state=cfg.SEED
    )
    if split == "val":
        evaluation = validation
    elif split == "test":
        evaluation = dishes.loc[dishes["split"].eq("test")]
    else:
        raise ValueError(f"Unknown evaluation split: {split}")

    # Словарь ингредиентов строится по train, без использования валидации и test.
    vectorizer = DictVectorizer()
    features = vectorizer.fit_transform(_ingredient_features(train))
    density = 100 * train["total_calories"] / train["total_mass"]
    # Ошибка в ккал на 100 г сильнее влияет на прогноз для тяжёлой порции.
    weights = train["total_mass"] / train["total_mass"].mean()
    estimator = Ridge(alpha=3.0, solver="lsqr")
    estimator.fit(features, density, sample_weight=weights)
    evaluation_features = vectorizer.transform(_ingredient_features(evaluation))
    result = evaluation[["dish_id", "ingredients", "total_mass", "total_calories"]].rename(
        columns={"total_calories": "actual"}
    ).set_index("dish_id").sort_index()
    predicted_density = estimator.predict(evaluation_features).clip(min=0)
    predictions = evaluation[["dish_id", "total_mass"]].assign(
        prediction=predicted_density * evaluation["total_mass"] / 100
    ).set_index("dish_id")
    result["prediction"] = predictions["prediction"]
    result["absolute_error"] = (result["actual"] - result["prediction"]).abs()
    return result
