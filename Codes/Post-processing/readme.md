# Обработка результатов модели

В этой папке находятся ноутбуки получения и анализа карт оползней после обучения модели.

1. `Inference_v1.ipynb` — обработка спутникового снимка обученной моделью, сшивка перекрывающихся фрагментов, сохранение TIFF и преобразование результата в шейп-файл. Код подготовлен при участии [Ashok Dahal](https://github.com/ashokdahal).
2. `sample_area_comparison.ipynb` — сопоставление предсказанных полигонов с ручной разметкой по максимальной площади пересечения; сохранение ID соответствий и площадей в шейп-файл и CSV.
3. `sample_temporal_subtraction.ipynb` — растеризация каталогов за два момента времени, вычисление разности Tn − Tn−1 и векторизация результата.

Пути в ноутбуках приведены как примеры и требуют согласования с расположением ваших данных. Для сравнения площадей и дат входные геоданные должны иметь согласованные системы координат.

Код расчёта частотно-площадного распределения оползней описан в работе [Rossi и соавт. (2012)](https://www.researchgate.net/publication/258621952_A_tool_for_the_estimation_of_the_distribution_of_landslide_area_in_R).

## Сравнение площадей

![Схема сравнения площадей](https://github.com/kushanavbhuyan/Large-scale-multi-spatiotemporal-landslide-mapping/blob/main/Images/AC.png)

## Вычитание каталогов разных дат

![Схема сравнения во времени](https://github.com/kushanavbhuyan/Large-scale-multi-spatiotemporal-landslide-mapping/blob/main/Images/TS.png)
