# Прогноз цены объявления

В этом ДЗ по MLOps модель оценивает цену жилья по характеристикам объявления. Данные курса хранятся в Yandex Object Storage в файле `s3://mlops26-course-bucket/prepared/listings.csv`.

Скопируйте `.env.example` в `.env` и укажите ключи курса в `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Git и Docker игнорируют `.env`.

## Обучение

[01_training.ipynb](01_training.ipynb) читает CSV через boto3 и сравнивает бустинг с прогнозом по медиане цен из обучающей выборки. Для проверки берём объявления последнего снимка и исключаем из обучения их более ранние записи.

Из корня репозитория запустите Jupyter в окружении с Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/notebook.txt
jupyter lab 01_training.ipynb
```

Выполните ячейки по порядку. В последней таблице MAE показывает, на сколько в среднем прогноз отличается от цены в объявлении. RMSE сильнее реагирует на крупные ошибки.

## Сохранение модели

Откройте [02_pipeline.ipynb](02_pipeline.ipynb) командой `jupyter lab 02_pipeline.ipynb` в том же окружении и выполните все ячейки. Ноутбук читает данные из S3, обучает sklearn Pipeline и записывает предобработку вместе с бустингом в `artifacts/model.pkl`. Затем он загружает модель с диска и сравнивает её прогнозы с исходными.

## Обучение в Docker

Заполните `.env` ключами курса и запустите из корня репозитория:

```bash
docker compose up --build --exit-code-from train train
```

Сервис `train` читает CSV из S3, обучает Pipeline и выводит MAE и RMSE на контрольной выборке. После завершения контейнера модель остаётся в томе `models` по пути `/models/model.pkl`.

## Прогноз через API

Из корня репозитория запустите оба сервиса:

```bash
docker compose up --build
```

Когда обучение завершится, FastAPI загрузит модель из общего тома. В другом терминале отправьте [пример объявления](examples/request.json):

```bash
curl -fsS http://127.0.0.1:8001/predict \
  -H 'Content-Type: application/json' --data-binary @examples/request.json
```

Для этого объявления модель вернула `{"prediction":321.8876832176074}`. Это цена в единицах исходного CSV. Схема запроса доступна в [Swagger UI](http://127.0.0.1:8001/docs). Порт на компьютере можно изменить через `API_PORT`. Для остановки выполните `docker compose down`.

Код обучения находится в [listings/train.py](listings/train.py), обработчик запросов в [listings/api.py](listings/api.py). Общий том и порядок запуска заданы в [compose.yaml](compose.yaml).
