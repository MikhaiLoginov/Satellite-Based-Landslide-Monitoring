# -*- coding: utf-8 -*-

"""
Авторы: Kushanav Bhuyan и Lorenzo Nava
"""

import os
from itertools import product
import rasterio as rio
from rasterio import windows
import skimage
import skimage.io
import numpy as np

from rasterio.plot import reshape_as_image
import rasterio.mask
from rasterio.features import rasterize

import pandas as pd
import geopandas as gpd
from shapely.geometry import mapping, Point, Polygon
from shapely.ops import cascaded_union

######################## Загрузка изображений TIFF ###############################
from typing import Any


def open_tif_image(input_path):
    # type: (function) -> np.array
    """Открывает изображение TIFF и возвращает массив NumPy.

        Параметры:
        input_path (str): путь к файлу изображения.

        Возвращает:
        np.array: массив пикселей изображения TIFF."""

    # Получение пути к изображению
    image_path = input_path
    # Чтение изображения
    im = skimage.io.imread(image_path, plugin="tifffile")
    return im


def get_list_file_names(folder_path):
    
    """Возвращает имена файлов в папке, исключая служебный файл .DS_Store.

    Параметры:
    folder_path (str): путь к папке с изображениями.

    Возвращает:
    list: имена файлов без фильтрации по расширению."""

    image_names = next(os.walk(folder_path))[2]
    if ".DS_Store" in image_names:
        image_names.remove(".DS_Store")
    print("Number of images: {}".format(len(image_names)))
    return image_names


def get_list_of_images_and_masks_with_same_dimension(image_names, images_path, masks_path, size):

    """Загружает пары изображений TIFF и масок с одинаковыми заданными размерами.

        Параметры:
        image_names (list): имена файлов изображений и соответствующих масок.
        images_path (str): путь к папке изображений с завершающим разделителем.
        masks_path (str): путь к папке масок с завершающим разделителем.
        size (int): требуемые высота и ширина изображения и маски.

        Возвращает:
        image, mask: массивы uint32; для масок добавляется ось каналов.
        Пары с размерами, отличными от size × size, пропускаются."""
    images = []
    masks = []
    i = 0
    for image in sorted(image_names):
        current_image = open_tif_image(images_path + image)  # type: np.array
        current_mask = open_tif_image(masks_path + image)  # type: np.array
        i+= 1
        if current_image.shape[0] == size and current_image.shape[1] == size and current_mask.shape[0] == size and current_mask.shape[1] == size:
                images.append(current_image)
                masks.append(current_mask)
    print("Images shape: {}, Mask shape: {}".format(len(images), len(masks)))
    image = np.array(images, dtype="uint32")
    mask = np.expand_dims(np.array(masks, dtype="uint32"), axis=3)
    print("Images shape: {}, Mask shape: {}".format(image.shape, mask.shape))
    return image, mask


def save_array(image_array, output_file_name, outputfolder):
    """Сохраняет массив NumPy в файл .npy.

    Параметры:
    image_array: сохраняемый массив NumPy.
    output_file_name: имя выходного файла.
    outputfolder: путь к папке сохранения с завершающим разделителем.
    """

    np.save(outputfolder + output_file_name , image_array)
    print("Image saved on {}".format(outputfolder))



######################## Предварительная обработка ###############################
def patch_images(input_path,  output_path, size):
    
    """Разбивает растр на фрагменты TIFF и сохраняет их в указанную папку.

    Параметры:
    input_path (str): путь к исходному растру.
    output_path (str): существующая папка для файлов tile_{}.tif.
    size (int): ширина и высота фрагмента в пикселях.

    Краевые фрагменты могут быть меньше size; геопривязка сохраняется.
    """

    size = size
    i = 0
    in_path = input_path


    out_path = output_path
    output_filename = 'tile_{}.tif'

    def get_tiles(ds, width=size, height=size):
        nols, nrows = ds.meta['width'], ds.meta['height']
        offsets = product(range(0, nols, width), range(0, nrows, height))
        big_window = windows.Window(col_off=0, row_off=0, width=nols, height=nrows)
        for col_off, row_off in  offsets:
            window =windows.Window(col_off=col_off, row_off=row_off, width=width, height=height).intersection(big_window)
            transform = windows.transform(window, ds.transform)
            yield window, transform


    with rio.open(input_path) as inds:
        tile_width, tile_height = size, size

        meta = inds.meta.copy()

        for window, transform in get_tiles(inds):
            print(window)
            meta['transform'] = transform
            meta['width'], meta['height'] = window.width, window.height
            i += 1
            outpath = os.path.join(out_path,output_filename.format(i))
            with rio.open(outpath, 'w', **meta) as outds:
                outds.write(inds.read(window=window))





def get_nonzero_files(images_array,masks_array):

    """Отбирает пары изображений и масок, для которых максимум маски не равен нулю.

    Параметры:
    images_array: массив изображений.
    masks_array: массив соответствующих масок.

    Возвращает:
    images, masks: отобранные массивы типа float32.
    """
    # 5. Удаление фрагментов с полностью нулевыми масками

    # Поиск фрагментов, у которых маска целиком состоит из нулей
    all_zeros = []
    for i in range(masks_array.shape[0]):
        if masks_array[i].max() == 0:
            all_zeros.append(i)
    print("There are: {} arrays with just 0 values, and {} arrays with non zero values ".format(len(all_zeros), (
                images_array.shape[0] - len(all_zeros))))
    images = []
    masks = []
    for i in range(images_array.shape[0]):
        if i not in all_zeros:
            images.append(images_array[i])
            masks.append(masks_array[i])

    # Преобразование списков в массивы NumPy
    images = np.array(images, dtype="float32")
    masks = np.array(masks, dtype="float32")
    print("Image shape: {}, Mask shape: {}".format(images.shape, masks.shape))
    return images, masks


def generate_mask(raster_path, shape_path, output_path, file_name):
    """Создаёт бинарную маску по полигонам с размерами и геопривязкой исходного растра.

    Параметры:
    raster_path: путь к изображению TIFF.
    shape_path: путь к шейп-файлу или GeoJSON с полигонами.
    output_path: папка для сохранения маски.
    file_name: имя выходного файла.

    Маска сохраняется как uint8: 0 — фон, 255 — полигон.
    Системы координат входных данных должны совпадать; перепроецирование не выполняется.
    """

    # Загрузка растра

    with rio.open(raster_path, "r") as src:
        raster_img = src.read()
        raster_meta = src.meta

    # Загрузка шейп-файла или GeoJSON
    train_df = gpd.read_file(shape_path)

    # Проверка совпадения систем координат растра и векторных данных
    if train_df.crs != src.crs:
        print(
            " Raster CRS : {}  Vetor CRS : {}.\n Convert to the same CRS!".format(
                src.crs, train_df.crs))

    # Преобразование координат полигона в координаты пикселей для создания маски
    def poly_from_utm(polygon, transform):
        poly_pts = []

        poly = cascaded_union(polygon)
        for i in np.array(poly.exterior.coords):
            poly_pts.append(~transform * tuple(i))

        new_poly = Polygon(poly_pts)
        return new_poly

    poly_shp = []
    im_size = (src.meta['height'], src.meta['width'])
    for num, row in train_df.iterrows():
        if row['geometry'].geom_type == 'Polygon':
            poly = poly_from_utm(row['geometry'], src.meta['transform'])
            poly_shp.append(poly)
        else:
            for p in row['geometry']:
                poly = poly_from_utm(p, src.meta['transform'])
                poly_shp.append(poly)

    mask = rasterize(shapes=poly_shp,
                     out_shape=im_size)

    # Сохранение бинарной маски
    mask = mask.astype("uint8")

    bin_mask_meta = src.meta.copy()
    bin_mask_meta.update({'count': 1})
    with rio.open(f"{output_path}/{file_name}" , 'w', **bin_mask_meta) as dst:
        dst.write(mask * 255, 1)






