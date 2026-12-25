# Прикладные задачи машинного обучения

## ДЗ № 1. Классификация изображений

Найти и согласовать датасет. Обучить как минимум две разные архитектуры сетей, используя итеративную аугментацию, итеративную разморозку слоёв с адаптивным LR и псевдолейблинг.

[Решение на STL-10](https://github.com/HugoLoud/spbu-applied-machine-learning/tree/hw1_stl10_revision/hw1) · [Результаты](https://github.com/HugoLoud/spbu-applied-machine-learning/blob/hw1_stl10_revision/RESULTS.md)

## ДЗ № 2. Агрегация асессорских оценок

Сгенерировать или найти датасет асессорских оценок, посчитать по нему разные статистики и описать, почему они похожи на реальные данные. Применить Majority Vote, Weighted Majority Vote и Dawid–Skene. Замерить качество и сделать выводы.

[Решение на Toloka Relevance-2](https://github.com/HugoLoud/spbu-applied-machine-learning/tree/hw2_aggregation_revision/hw2) · [Отчёт](https://github.com/HugoLoud/spbu-applied-machine-learning/blob/hw2_aggregation_revision/hw2/REPORT.md)

## ДЗ № 3. Векторная квантизация

Взять три датасета — случайные векторы, эмбеддинги слов или текстов с выраженной кластерной структурой и случайные центры кластеров с добавлением шума. На каждом применить Product, Additive и Tree Quantization. Посчитать ошибку представления для каждого метода и сделать выводы.

[Отчёт](hw3/REPORT.md) · [Данные](hw3/datasets.py) · [Квантизаторы](hw3/quantizers.py) · [Упаковка индексов](hw3/packing.py) · [Эксперимент](hw3/experiment.py) · [Тесты](hw3/tests/test_quantization.py)

### Запуск

Ветка `hw3_vector_quantization`, Python 3.12 x64, CPU. Все команды выполняются в корне репозитория.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r hw3/requirements.txt
.\.venv\Scripts\python.exe -W error -m unittest discover -s hw3/tests -v
.\.venv\Scripts\python.exe -W error -m hw3.experiment
```

**Linux и macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r hw3/requirements.txt
.venv/bin/python -W error -m unittest discover -s hw3/tests -v
.venv/bin/python -W error -m hw3.experiment
```

Тесты выполняются без доступа к сети. При первом запуске эксперимента программа загружает два файла AG News общим объёмом около 31 МБ и проверяет SHA-256. Для запуска без сети после установки зависимостей достаточно заранее сохранить [train.csv](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv) и [test.csv](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv) в `hw3/data/`. Этот каталог исключён из Git.

### Результаты эксперимента

| Файл | Содержание |
|---|---|
| [clusters.csv](hw3/results/clusters.csv) | Проверка структуры исходных данных |
| [runs.csv](hw3/results/runs.csv) | 54 отдельных запуска с указанием seed |
| [summary.csv](hw3/results/summary.csv) | 18 комбинаций данных, метода и длины кода |

Повторный запуск пересоздаёт три таблицы. Параметры генерации заданы в `datasets.py`, список инициализаций — в `experiment.py`. MIT распространяется на код проекта.
