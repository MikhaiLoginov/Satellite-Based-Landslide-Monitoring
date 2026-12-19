"""Проверка модели на HR-GLDD.

python HR-GLDD_run/scripts/hrgldd.py           — сравнить исходную и дообученную модели
python HR-GLDD_run/scripts/hrgldd.py --train   — заново провести дообучение
"""

# 1 Библиотеки и функции для работы с моделью

import csv
import json
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_hrgldd import (
    NEPAL_WEIGHTS, MODEL, METRICS, PREDICTIONS,
    Scores, best_threshold, build_model,
    load_data, predict, prepare_images, scores, train,
)


# 2 Предсказание для снимка и трёх его отражений

def predict_with_flips(model, images, original):
    total = original.copy()

    # Отражаем по вертикали, по горизонтали и по обеим осям.
    for axes in [(1,), (2,), (1, 2)]:
        flipped = np.flip(images, axis=axes).copy()
        probabilities = predict(model, flipped)

        # Возвращаем ответ в исходное положение, чтобы совпали пиксели.
        total += np.flip(probabilities, axis=axes)

    return total / 4


#  3 Сравнение двух вариантов на проверочной выборке

def validate(model):
    X_val, y_val = load_data("val")
    images = prepare_images(X_val)

    plain = predict(model, images)
    mirror = predict_with_flips(model, images, plain)

    best_f1 = -1
    with (METRICS / "validation.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "threshold", *Scores._fields])

        for mode, probabilities in [("plain", plain), ("mirror", mirror)]:
            threshold, result = best_threshold(y_val, probabilities)
            writer.writerow([mode, threshold, *result])
            print(f"{mode:6}   Порог {threshold:.2f}   F1 на val {result.f1:.4f}")

            if result.f1 > best_f1:
                best_f1 = result.f1
                best_mode = mode
                selected_threshold = threshold

    return best_mode, selected_threshold


# 4 Общие метрики и результаты по отдельным снимкам

def save_metrics(y_test, variants):
    with (METRICS / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "threshold", *Scores._fields, "TP", "FP", "FN", "TN"])

        for name, probabilities, threshold in variants:
            mask = probabilities > threshold
            result = scores(y_test, mask)

            tp = int(np.sum(mask * y_test))  # Правильно найденные пиксели оползня
            fp = int(mask.sum()) - tp       # Лишние выделения
            fn = int(y_test.sum()) - tp     # Пропуски
            tn = y_test.size - tp - fp - fn

            writer.writerow([name, threshold, *result, tp, fp, fn, tn])
            print(f"{name:20}   F1 {result.f1:.4f}   IoU {result.iou:.4f}")


def save_tile_scores(y_test, masks):
    results = []
    for truth, mask in zip(y_test, masks):
        results.append(scores(truth, mask))

    indices = np.arange(len(results))
    np.savetxt(
        METRICS / "per_tile.csv", np.column_stack((indices, results)), delimiter=",",
        header="test_index,precision,recall,f1,iou", comments="",
        fmt=["%d", "%.7f", "%.7f", "%.7f", "%.7f"],
    )

    f1 = np.array([result.f1 for result in results])
    empty = np.count_nonzero(masks.sum(axis=(1, 2, 3)) == 0)
    print("Процентили F1 (10, 25, 50, 75, 90) =", np.percentile(f1, [10, 25, 50, 75, 90]))
    print(f"Пустых масок — {empty} из {len(masks)}")
    return f1


# 5 Сравнение с ручной разметкой

def error_map(truth, mask):
    colors = np.zeros((*truth.shape, 3))
    colors[mask & truth] = [0.08, 0.72, 0.56]  # Совпадения
    colors[mask & ~truth] = [1, 0.49, 0.18]    # Лишние выделения
    colors[~mask & truth] = [0.32, 0.56, 1]    # Пропуски
    return colors


def draw_examples(X_test, y_test, masks, f1):
    # Берём слабый, средний и сильный результаты по F1.
    positions = np.rint((len(f1) - 1) * np.array([0.1, 0.5, 0.9])).astype(int)
    indices = np.argsort(f1)[positions]

    canvas = Image.new("RGB", (1260, 1040), "white")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=24):
        try:
            font = ImageFont.truetype("arial.ttf", size)
        except OSError:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        draw.text((x, y), text, font=font, fill="#162840", anchor="mm")

    label(630, 38, "HR-GLDD   /   10-й, 50-й и 90-й процентили F1 по фрагментам", 32)
    titles = ["Снимок", "Разметка", "Модель", "Ошибки и совпадения"]
    for column, title in enumerate(titles):
        label(280 + 274 * column, 98, title, 22)

    for row, index in enumerate(indices):
        # Меняем яркость только при выводе снимка на рисунок.
        rgb = np.clip(X_test[index][..., [2, 1, 0]], 0, 1) ** 0.6
        truth = y_test[index, ..., 0].astype(bool)
        mask = masks[index, ..., 0]
        errors = error_map(truth, mask)

        top = 130 + 280 * row
        label(77, top + 104, f"№ {index}")
        label(77, top + 148, f"F1 {f1[index]:.3f}", 22)

        for column, data in enumerate([rgb, truth, mask, errors]):
            image = Image.fromarray((data * 255).astype("uint8"))
            image = image.resize((256, 256), Image.Resampling.NEAREST)
            canvas.paste(image, (152 + 274 * column, top))

    legend = ("Зелёный — совпадение     •     Оранжевый — ложное выделение"
              "     •     Синий — пропуск")
    label(630, 995, legend, 24)
    canvas.save(PREDICTIONS / "comparison.png")


# 6 Проверка на тестовых снимках

def evaluate():
    METRICS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    model = build_model()
    choice = json.loads((MODEL / "choice.json").read_text(encoding="utf-8"))
    print("Выбранная эпоха =", choice["epoch"])
    model.load_weights(str(MODEL / "best.h5"))
    mode, threshold = validate(model)

    # К тестовым данным переходим после выбора режима и порога.
    X_test, y_test = load_data("test")
    images = prepare_images(X_test)

    single = predict(model, images)
    probabilities = single
    if mode == "mirror":
        probabilities = predict_with_flips(model, images, single)

    masks = probabilities > threshold
    np.save(PREDICTIONS / "masks.npy", masks.astype("uint8"))

    # С теми же снимками проверяем исходную модель для Непала.
    model.load_weights(str(NEPAL_WEIGHTS))
    baseline = predict(model, images)

    # Порог 0,30 для исходных весов получен на val до первой эпохи.
    variants = [
        ("Nepal", baseline, 0.50),
        ("Nepal_val", baseline, 0.30),
        ("HR_GLDD_single", single, 0.50),
        ("HR_GLDD_single_val", single, choice["threshold"]),
        ("HR_GLDD", probabilities, 0.50),
        (mode + "_val", probabilities, threshold),
    ]
    save_metrics(y_test, variants)
    f1 = save_tile_scores(y_test, masks)
    draw_examples(X_test, y_test, masks, f1)


# 7 Запуск

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнить две модели на HR-GLDD")
    parser.add_argument("--train", action="store_true", help="Повторно обучить модель с заменой весов")
    if parser.parse_args().train:
        train()
    else:
        evaluate()
