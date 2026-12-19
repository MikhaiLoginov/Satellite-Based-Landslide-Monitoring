"""Дообучение ADSMS U-Net на снимках HR-GLDD.

Запуск из корня проекта
python HR-GLDD_run/scripts/run_hrgldd.py --train
python HR-GLDD_run/scripts/hrgldd.py
"""

# Библиотеки и параметры опыта

import csv
import json
import os
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "6"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import tensorflow as tf
from tensorflow.keras.layers import (
    AveragePooling2D, Conv2D, Conv2DTranspose, Input, MaxPooling2D, concatenate
)

# При обычном запуске все пути считаются от расположения скрипта.
if "__file__" in globals():
    RUN_DIR = Path(__file__).resolve().parents[1]
else:
    # Для интерактивного запуска откройте корень проекта.
    RUN_DIR = Path.cwd() / "HR-GLDD_run"

ROOT = RUN_DIR.parent
DATA = RUN_DIR / "data"
MODEL = RUN_DIR / "model"
METRICS = RUN_DIR / "metrics"
PREDICTIONS = RUN_DIR / "predictions"
NEPAL_WEIGHTS = ROOT / "Weights" / "weights_Nepal.hdf5"

# Блоки сети и функции потерь взяты из проекта Bhuyan и Nava.
sys.path.insert(0, str(ROOT / "Codes" / "Utility functions"))
from attention_Unets import AttnGatingBlock, UnetConv2D, UnetGatingSignal, kinit
from losses import focal_tversky, tversky_loss

BATCH_SIZE = 8
EPOCHS = 4
LEARNING_RATE = 0.0001
THRESHOLDS = np.arange(1, 20) / 20  # От 0,05 до 0,95 с шагом 0,05.


# 2 Загрузка снимков и расчёт пятого канала

def load_data(split):
    X = np.load(DATA / f"{split}X.npy")
    y = np.load(DATA / f"{split}Y.npy")
    print(f"{split} — снимки {X.shape}, маски {y.shape}")
    return X, y


def prepare_images(X):
    # Предполагаем порядок Blue, Green, Red, NIR. Каналы уже нормированы.
    red = X[..., 2]
    nir = X[..., 3]
    denominator = nir + red

    # Если оба значения нулевые, оставляем индекс равным нулю.
    ndvi = np.zeros_like(red)
    np.divide(nir - red, denominator, out=ndvi, where=denominator != 0)

    images = np.concatenate([X, ndvi[..., None]], axis=-1)
    return images * 255.0  # Масштаб, выбранный для весов Nepal.


# 3 Сборка ADSMS U-Net по Inference_v1.ipynb (см. LICENSE.md)

def add_scale(image, pooled, filters, name):
    """Добавляем к признакам предыдущего слоя уменьшенную копию снимка."""
    features = Conv2D(filters, 3, padding="same", activation="relu", name=name)(image)
    return concatenate([features, pooled], axis=3)


def upsample(features, skip, filters, name):
    """Увеличиваем карту вдвое и возвращаем детали с предыдущих уровней."""
    enlarged = Conv2DTranspose(
        filters, 3, strides=2, padding="same", activation="relu", kernel_initializer=kinit
    )(features)
    return concatenate([enlarged, skip], name=name)


def build_model():
    # Один и тот же снимок в четырёх масштабах.
    image = Input(shape=(128, 128, 5), name="input_scale1")
    scale2 = AveragePooling2D(2, name="input_scale2")(image)
    scale3 = AveragePooling2D(2, name="input_scale3")(scale2)
    scale4 = AveragePooling2D(2, name="input_scale4")(scale3)

    # Кодировщик. На каждом уровне сохраняем признаки для восстановления границ.
    conv1 = UnetConv2D(image, 32, is_batchnorm=True, name="conv1")
    level2 = add_scale(scale2, MaxPooling2D(2)(conv1), 64, "conv_scale2")
    conv2 = UnetConv2D(level2, 64, is_batchnorm=True, name="conv2")

    level3 = add_scale(scale3, MaxPooling2D(2)(conv2), 128, "conv_scale3")
    conv3 = UnetConv2D(level3, 128, is_batchnorm=True, name="conv3")
    level4 = add_scale(scale4, MaxPooling2D(2)(conv3), 256, "conv_scale4")
    conv4 = UnetConv2D(level4, 64, is_batchnorm=True, name="conv4")

    pool4 = MaxPooling2D(2, name="pool4")(conv4)
    center = UnetConv2D(pool4, 512, is_batchnorm=True, name="center")

    # Декодер. Блоки внимания выделяют важные для маски участки.
    gate1 = UnetGatingSignal(center, is_batchnorm=True, name="g1")
    attention1 = AttnGatingBlock(conv4, gate1, 128, "_1")
    up1 = upsample(center, attention1, 32, "up1")

    gate2 = UnetGatingSignal(up1, is_batchnorm=True, name="g2")
    attention2 = AttnGatingBlock(conv3, gate2, 64, "_2")
    up2 = upsample(up1, attention2, 64, "up2")

    # Как в исходном ноутбуке, сигнал для g3 тоже берём из up1.
    gate3 = UnetGatingSignal(up1, is_batchnorm=True, name="g3")
    attention3 = AttnGatingBlock(conv2, gate3, 32, "_3")
    up3 = upsample(up2, attention3, 32, "up3")
    up4 = upsample(up3, conv1, 32, "up4")

    # Первые три маски помогают обучению. Последняя имеет размер 128 × 128.
    conv6 = UnetConv2D(up1, 256, is_batchnorm=True, name="conv6")
    conv7 = UnetConv2D(up2, 128, is_batchnorm=True, name="conv7")
    conv8 = UnetConv2D(up3, 64, is_batchnorm=True, name="conv8")
    conv9 = UnetConv2D(up4, 32, is_batchnorm=True, name="conv9")

    pred1 = Conv2D(1, 1, activation="sigmoid", name="pred1")(conv6)
    pred2 = Conv2D(1, 1, activation="sigmoid", name="pred2")(conv7)
    pred3 = Conv2D(1, 1, activation="sigmoid", name="pred3")(conv8)
    final = Conv2D(1, 1, activation="sigmoid", name="final")(conv9)

    return tf.keras.Model(inputs=[image], outputs=[pred1, pred2, pred3, final])


# 4 Проверка качества и подбор порога

def predict(model, images):
    predictions = model.predict(images, batch_size=BATCH_SIZE, verbose=0)
    return predictions[-1]  # Маска исходного размера.


Scores = namedtuple("Scores", ["precision", "recall", "f1", "iou"])


def scores(y_true, mask):
    """Сравниваем маску модели с ручной разметкой по пикселям."""
    overlap = np.sum(y_true * mask)
    predicted = mask.sum()
    actual = y_true.sum()

    precision = overlap / predicted if predicted else 0
    recall = overlap / actual if actual else 0
    total = predicted + actual
    f1 = 2 * overlap / total if total else 0
    iou = overlap / (total - overlap) if total else 0

    return Scores(float(precision), float(recall), float(f1), float(iou))


def best_threshold(y_val, probabilities):
    # Проверяем пороги только на val. При равном F1 оставляем меньший порог.
    best_f1 = -1
    for threshold in THRESHOLDS:
        mask = probabilities > threshold
        result = scores(y_val, mask)
        if result.f1 > best_f1:
            best_f1 = result.f1
            best = threshold, result
    return best


# 5 Подготовка к дообучению

def freeze_encoder(model):
    # Сохраняем признаки, которые сеть уже научилась выделять на снимках Непала.
    for layer in model.layers:
        if layer.name == "pool4":
            break
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=[focal_tversky, focal_tversky, focal_tversky, tversky_loss],
    )


def training_masks(y_train):
    # Для трёх вспомогательных выходов нужны уменьшенные копии разметки.
    masks = []
    for size in (16, 32, 64):
        small_mask = tf.image.resize(y_train, (size, size), method="nearest")
        masks.append(small_mask.numpy())
    masks.append(y_train)
    return masks


# 6 Дообучение и выбор лучшей эпохи

def train():
    MODEL.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    model = build_model()
    tf.keras.utils.set_random_seed(42)
    model.load_weights(str(NEPAL_WEIGHTS))

    X_train, y_train = load_data("train")
    X_val, y_val = load_data("val")
    X_train = prepare_images(X_train)
    X_val = prepare_images(X_val)

    freeze_encoder(model)
    targets = training_masks(y_train)
    best_f1 = -1

    with (METRICS / "history.csv").open("w", newline="") as file:
        history = csv.writer(file)
        history.writerow(["epoch", "threshold", *Scores._fields])

        for epoch in range(EPOCHS + 1):
            # На нулевом шаге проверяем исходные веса для Непала.
            if epoch > 0:
                model.fit(X_train, targets, batch_size=BATCH_SIZE, epochs=1, verbose=2)

            probabilities = predict(model, X_val)
            threshold, result = best_threshold(y_val, probabilities)
            print(f"Эпоха {epoch}   Порог {threshold:.2f}   F1 на val {result.f1:.4f}")
            history.writerow([epoch, threshold, *result])
            file.flush()

            if result.f1 > best_f1:
                best_f1 = result.f1
                model.save_weights(str(MODEL / "best.h5"))
                choice = {"epoch": epoch, "threshold": threshold, "val": result}
                (MODEL / "choice.json").write_text(json.dumps(choice), encoding="utf-8")

    print(f"Лучший F1 на проверочной выборке — {best_f1:.4f}")
    print("Веса сохранены в", MODEL / "best.h5")


# 7 Запуск

if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    else:
        print("Из корня проекта выполните python HR-GLDD_run/scripts/run_hrgldd.py --train")
