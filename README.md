# Прикладные задачи машинного обучения

## ДЗ № 1. Классификация изображений

Найти и согласовать датасет. Обучить как минимум две разные архитектуры сетей, используя итеративную аугментацию, итеративную разморозку слоёв с адаптивным LR и псевдолейблинг.

[Решение на STL-10](https://github.com/HugoLoud/spbu-applied-machine-learning/tree/b619041dc5c0892ba6df120a48efd988b2c7a712/hw1) · [PR № 1](https://github.com/HugoLoud/spbu-applied-machine-learning/pull/1)

## ДЗ № 2. Агрегация асессорских оценок

Сгенерировать или найти датасет асессорских оценок, посчитать по нему разные статистики и описать, почему они похожи на реальные данные. Применить Majority Vote, Weighted Majority Vote и Dawid–Skene. Замерить качество и сделать выводы.

[Отчёт](hw2/REPORT.md) · [Методы](hw2/aggregation.py) · [Эксперимент](hw2/experiment.py) · [Статистики и метрики](hw2/results) · [Тесты](hw2/tests/test_aggregation.py)

### Воспроизведение ДЗ № 2

Python 3.12 x64, CPU. Все команды выполняются в корне репозитория в ветке `hw2_crowd_aggregation`. Для Windows PowerShell используйте следующий блок.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r hw2/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s hw2/tests -v
.\.venv\Scripts\python.exe -m hw2.experiment
```

В Linux и macOS можно выполнить те же шаги через терминал.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r hw2/requirements.txt
.venv/bin/python -m unittest discover -s hw2/tests -v
.venv/bin/python -m hw2.experiment
```

Тесты работают без скачивания данных. Эксперимент при первом запуске загрузит [Relevance-2](https://tlk.s3.yandex.net/dataset/crowd-kit/relevance-2.zip) и проверит SHA-256. При необходимости сохраните исходный ZIP по пути `hw2/data/relevance-2.zip` без распаковки. Повторный запуск использует кэш. В `hw2/results` записываются итоговые таблицы, а в локальный `hw2/data/predictions.csv` — прогнозы по заданиям с эталоном. Исходная разметка и индивидуальные прогнозы не включены в Git. MIT распространяется на код проекта.
