"""Учебный скрипт для предсказания annual_premium по медицинскому датасету.

Этот файл перенесён из ноутбука и адаптирован под структуру
medical_insurance.csv из текущего workspace.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "medical_insurance.csv"
METADATA_PATH = BASE_DIR / "dataset-metadata.json"
RESULTS_PATH = BASE_DIR / "results.png"

TARGET_COLUMN = "annual_premium"
ID_COLUMNS = ["person_id"]
LEAKAGE_COLUMNS = ["monthly_premium"]

RANDOM_SEED = 42
TEST_SIZE = 0.2
BATCH_SIZE = 256
NUM_EPOCHS = 20
LEARNING_RATE = 0.01


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


class InsuranceDataset(Dataset):
    """Кастомный Dataset для работы с тензорами PyTorch."""

    def __init__(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.targets[index]


class InsuranceNet(nn.Module):
    """Простая MLP-модель для регрессии."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл {DATASET_PATH.name}. Положите его рядом с main.py."
        )

    return pd.read_csv(DATASET_PATH)


def print_metadata_preview() -> None:
    metadata = load_metadata()
    if not metadata:
        return

    record_sets = metadata.get("recordSet", [])
    target_record_set = next(
        (record_set for record_set in record_sets if record_set.get("name") == DATASET_PATH.name),
        None,
    )
    if target_record_set is None:
        return

    fields = target_record_set.get("field", [])
    preview_rows = []
    for field in fields[:10]:
        preview_rows.append(
            {
                "column_name": field.get("name"),
                "description": field.get("description"),
                "type": ", ".join(field.get("dataType", [])),
            }
        )

    preview_df = pd.DataFrame(preview_rows)
    print("\nПервые колонки из metadata:")
    print(preview_df.to_string(index=False))


def analyze_data(df: pd.DataFrame) -> None:
    print("\n[2/7] Анализ датасета...")
    print(f"  Размер датасета: {df.shape[0]} строк, {df.shape[1]} колонок")
    print(f"  Колонки: {list(df.columns)}")
    print("\n  Первые 3 строки:")
    print(df.head(3).to_string())
    print("\n  Типы данных:")
    print(df.dtypes.to_string())
    print(f"\n  Пропущенные значения: {df.isnull().sum().sum()} (всего)")
    print("\n  Статистика по числовым признакам:")
    print(df.describe(include=[np.number]).round(2).to_string())


def preprocess_data(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, StandardScaler, list[str]]:
    print("\n[3/7] Предобработка данных...")

    missing_columns = [column for column in [TARGET_COLUMN, *ID_COLUMNS] if column not in df.columns]
    if missing_columns:
        raise ValueError(f"В датасете не найдены обязательные колонки: {missing_columns}")

    work_df = df.copy()

    feature_columns_to_drop = [TARGET_COLUMN, *ID_COLUMNS]
    feature_columns_to_drop.extend(column for column in LEAKAGE_COLUMNS if column in work_df.columns)

    target = work_df[TARGET_COLUMN].astype(np.float32).to_numpy().reshape(-1, 1)
    feature_frame = work_df.drop(columns=feature_columns_to_drop)

    categorical_columns = feature_frame.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if categorical_columns:
        feature_frame = pd.get_dummies(feature_frame, columns=categorical_columns, drop_first=True)

    numeric_columns = feature_frame.select_dtypes(include=[np.number]).columns.tolist()
    feature_frame[numeric_columns] = feature_frame[numeric_columns].fillna(feature_frame[numeric_columns].median())

    print(f"  ✓ Категориальные признаки закодированы: {categorical_columns}")
    print(f"  Итоговые колонки признаков: {list(feature_frame.columns)}")
    print(f"  Размер после encoding: {feature_frame.shape}")

    x_train, x_test, y_train, y_test = train_test_split(
        feature_frame.to_numpy(dtype=np.float32),
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )

    print(f"\n  Train размер: {x_train.shape[0]} объектов")
    print(f"  Test размер:  {x_test.shape[0]} объектов")

    scaler_x = StandardScaler()
    x_train_scaled = scaler_x.fit_transform(x_train)
    x_test_scaled = scaler_x.transform(x_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    print("\n  ✓ Нормализация выполнена")
    print(f"  Среднее X до нормализации: {x_train.mean():.2f}")
    print(f"  Среднее X после нормализации: {x_train_scaled.mean():.4f} (≈ 0)")

    return x_train_scaled, x_test_scaled, y_train_scaled, y_test_scaled, scaler_x, scaler_y, list(feature_frame.columns)


def build_dataloaders(
    x_train_scaled: np.ndarray,
    x_test_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    y_test_scaled: np.ndarray,
) -> tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    print("\n[4/7] Создание PyTorch Dataset и DataLoader...")

    x_train_tensor = torch.tensor(x_train_scaled, dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32)

    print(f"  X_train tensor shape: {x_train_tensor.shape}")
    print(f"  y_train tensor shape: {y_train_tensor.shape}")
    print(f"  X_test tensor shape:  {x_test_tensor.shape}")
    print(f"  y_test tensor shape:  {y_test_tensor.shape}")
    print(f"  Тип данных: {x_train_tensor.dtype}")

    train_dataset = InsuranceDataset(x_train_tensor, y_train_tensor)
    test_dataset = InsuranceDataset(x_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"\n  Batch size: {BATCH_SIZE}")
    print(f"  Кол-во батчей в train: {len(train_loader)}")
    print(f"  Кол-во батчей в test:  {len(test_loader)}")

    sample_x, sample_y = next(iter(train_loader))
    print("\n  Пример одного батча:")
    print(f"  X batch shape: {sample_x.shape}  ← [batch_size, n_features]")
    print(f"  y batch shape: {sample_y.shape}  ← [batch_size, 1]")

    return train_loader, test_loader, x_train_tensor, x_test_tensor, y_train_tensor, y_test_tensor


def create_model(input_size: int) -> InsuranceNet:
    print("\n[5/7] Создание модели...")
    print(f"  Кол-во входных признаков: {input_size}")

    model = InsuranceNet(input_size=input_size)
    print("\n  Архитектура модели:")
    print(model)

    total_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"\n  Всего параметров: {total_params}")
    return model


def create_optimizer_and_loss(model: nn.Module) -> tuple[nn.Module, torch.optim.Optimizer]:
    print("\n[6/7] Настройка функции потерь и оптимизатора...")
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adagrad(model.parameters(), lr=LEARNING_RATE)
    print("\n  Loss function: MSELoss")
    print(f"  Optimizer: Adagrad (lr={LEARNING_RATE})")
    return criterion, optimizer


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[list[float], list[float]]:
    print("\n[7/7] Обучение модели...")

    train_losses: list[float] = []
    test_losses: list[float] = []

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_train_loss = 0.0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        epoch_test_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                predictions = model(batch_x)
                loss = criterion(predictions, batch_y)
                epoch_test_loss += loss.item()

        avg_test_loss = epoch_test_loss / len(test_loader)
        test_losses.append(avg_test_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"  Эпоха [{epoch + 1:3d}/{NUM_EPOCHS}] | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Test Loss:  {avg_test_loss:.4f}"
            )

    print("\n  ✓ Обучение завершено!")
    return train_losses, test_losses


def evaluate_model(
    model: nn.Module,
    x_test_tensor: torch.Tensor,
    y_test_scaled: np.ndarray,
    scaler_y: StandardScaler,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    print("\nОценка модели...")

    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(x_test_tensor)

    y_pred = scaler_y.inverse_transform(y_pred_scaled.detach().cpu().numpy())
    y_true = scaler_y.inverse_transform(y_test_scaled)

    mae = float(np.mean(np.abs(y_pred - y_true)))
    mse = float(np.mean((y_pred - y_true) ** 2))
    rmse = float(np.sqrt(mse))
    r2 = float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))

    print("\n  === РЕЗУЛЬТАТЫ НА ТЕСТОВОЙ ВЫБОРКЕ ===")
    print(f"  MAE  (средняя абсолютная ошибка): ${mae:.2f}")
    print(f"  RMSE (корень из MSE):             ${rmse:.2f}")
    print(f"  R²   (коэффициент детерминации):  {r2:.4f}")
    print(f"\n  Среднее реальное значение: ${np.mean(y_true):.2f}")
    print(f"  Ошибка (RMSE/mean):        {rmse / np.mean(y_true) * 100:.1f}%")

    return y_pred, y_true, mae, mse, rmse, r2


def plot_results(
    train_losses: list[float],
    test_losses: list[float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    r2: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Учебный проект: Регрессия страховых выплат (PyTorch)", fontsize=14, fontweight="bold")

    axes[0].plot(train_losses, label="Train Loss", color="steelblue", linewidth=2)
    axes[0].plot(test_losses, label="Test Loss", color="darkorange", linewidth=2)
    axes[0].set_title("График потерь (MSE Loss) по эпохам")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("MSE Loss (нормализованные данные)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].annotate(
        f"Final Train: {train_losses[-1]:.4f}",
        xy=(len(train_losses) - 1, train_losses[-1]),
        xytext=(-60, 20),
        textcoords="offset points",
        fontsize=9,
        color="steelblue",
    )

    axes[1].scatter(y_true, y_pred, alpha=0.5, s=20, color="steelblue", label="Предсказания")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Идеальное предсказание")
    axes[1].set_title(f"Предсказания vs Реальные значения\nR² = {r2:.3f}")
    axes[1].set_xlabel("Реальное значение ($)")
    axes[1].set_ylabel("Предсказанное значение ($)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_PATH, dpi=150, bbox_inches="tight")
    print(f"\n  ✓ График сохранён в {RESULTS_PATH.name}")
    plt.close(fig)


def main() -> None:
    set_seed(RANDOM_SEED)

    print("=" * 60)
    print("УЧЕБНЫЙ ПРОЕКТ: Регрессия страховых выплат (PyTorch)")
    print("=" * 60)

    print_metadata_preview()

    print("\n[1/7] Загрузка данных...")
    df = load_data()
    print(f"  ✓ Файл {DATASET_PATH.name} успешно загружен")

    analyze_data(df)

    x_train_scaled, x_test_scaled, y_train_scaled, y_test_scaled, scaler_x, scaler_y, feature_names = preprocess_data(df)

    train_loader, test_loader, x_train_tensor, x_test_tensor, y_train_tensor, y_test_tensor = build_dataloaders(
        x_train_scaled,
        x_test_scaled,
        y_train_scaled,
        y_test_scaled,
    )

    model = create_model(input_size=x_train_tensor.shape[1])
    criterion, optimizer = create_optimizer_and_loss(model)
    train_losses, test_losses = train_model(model, train_loader, test_loader, criterion, optimizer)
    y_pred, y_true, mae, mse, rmse, r2 = evaluate_model(model, x_test_tensor, y_test_scaled, scaler_y)
    plot_results(train_losses, test_losses, y_true, y_pred, r2)

    print("\n" + "=" * 60)
    print("ИТОГ ПРОЕКТА")
    print("=" * 60)
    print(f"  Датасет: {len(df)} объектов, {len(feature_names)} признаков")
    print(f"  Архитектура: {x_train_tensor.shape[1]} → 64 → 32 → 1 (ReLU)")
    print(f"  Эпох обучения: {NUM_EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Optimizer: Adagrad (lr={LEARNING_RATE})")
    print("  Loss function: MSELoss")
    print(f"  MAE:  ${mae:.2f}")
    print(f"  RMSE: ${rmse:.2f}")
    print(f"  R²:   {r2:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()