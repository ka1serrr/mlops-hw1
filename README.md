# Прогноз цены объявления

В этом ДЗ по MLOps модель оценивает цену жилья по характеристикам объявления. Данные курса хранятся в Yandex Object Storage в файле `s3://mlops26-course-bucket/prepared/listings.csv`.

Скопируйте `.env.example` в `.env` и укажите ключи курса в `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Git и Docker игнорируют `.env`.
