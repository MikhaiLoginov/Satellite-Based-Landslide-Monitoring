"""Подготовить HR-GLDD v1 и проверить файлы без импорта TensorFlow."""

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen


RUN = Path(__file__).resolve().parents[1]
DATA = RUN / "data"
URL = "https://zenodo.org/records/7189381/files/{}?download=1"

# Контрольные суммы из карточки HR-GLDD v1 на Zenodo.
FILES = {
    "valX.npy": "d50d28888a8bd079b9dcae18cfc353a8",
    "valY.npy": "e4bd010d2e30131f5a2ca85f051ee797",
    "testX.npy": "faa334392c25c0774b12863ad83731ce",
    "testY.npy": "ea4572a889373d5151905ceffe3a2195",
    "trainX.npy": "1acff68e885a29458326a3021b637df0",
    "trainY.npy": "7ed39900a53f038068a0d16214f8534d",
}
WEIGHTS = {
    RUN.parent / "Weights/weights_Nepal.hdf5":
        "e6f9fe688b112eee64d203e7695a8b459755560268a2af4f5e6b52dec69d0b43",
    RUN / "model/best.h5":
        "8e586cdaabaacf9a20b84abdaa7006d2c739c8ec4311ddee04f4903b1b9effd3",
}


def verify(path, expected, algorithm):
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Контрольная сумма {path.name} не совпала с эталоном.")


def prepare(name, checksum, source, download):
    target = DATA / name
    if target.exists():
        verify(target, checksum, "md5")
        return
    if not download and source is None:
        raise FileNotFoundError(f"Нет {target}. Укажите --download или --from-dir.")
    DATA.mkdir(parents=True, exist_ok=True)
    print("Загрузка" if download else "Копирование", name, flush=True)
    # Сначала проверяем временную копию. Исходные данные не изменяем.
    with tempfile.TemporaryDirectory(dir=DATA) as folder:
        temp = Path(folder) / name
        stream = urlopen(URL.format(name), timeout=90) if download else (source / name).open("rb")
        with stream, temp.open("wb") as file:
            shutil.copyfileobj(stream, file)
        verify(temp, checksum, "md5")
        temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-dir", type=Path, help="Скопировать NPY из этой папки")
    mode.add_argument("--download", action="store_true", help="Скачать недостающие NPY с Zenodo")
    parser.add_argument("--train", action="store_true", help="Включить также обучающую выборку")
    args = parser.parse_args()
    for path, digest in WEIGHTS.items():
        verify(path, digest, "sha256")
        print("OK", path.name)
    for name, digest in FILES.items():
        if name.startswith("train") and not args.train:
            continue
        prepare(name, digest, args.from_dir, args.download)
        print("OK", name)
    print("Данные и веса первого эксперимента проверены.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Ошибка подготовки данных. {error}")
