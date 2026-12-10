# Выбор датасетов для разработки и тестирования AutoML

## 1. Цель

Для разработки и тестирования системы, которая настраивает AutoML на основе пользовательского запроса и загруженных табличных данных, выбрано шестнадцать датасетов из разных предметных областей. Они охватывают бинарную и многоклассовую классификацию, регрессию, а также случаи, когда таргет требуется сформировать или уточнить.

Выбор сделан не только по типу ML-задачи. Датасеты позволяют исследовать дисбаланс классов, пропуски и специальные значения, связи нескольких таблиц, различия train/test, временные и групповые зависимости, а также риски утечек.

Подборка включает шесть относительно простых и десять основных датасетов. Простые датасеты используются для первичной разработки и функционального тестирования AutoML-агента: проверки определения таргета и типа задачи, выбора метрик, способа валидации и базовых параметров конфигурации. Для каждого из трёх типов задач выбрано по два датасета с готовым таргетом и одной исходной таблицей для обучения. Это позволяет проверять корректность работы агента на понятных постановках до перехода к более сложным сценариям.

Основные датасеты используются для проверки работы агента в более сложных условиях: при высокой размерности, больших объёмах данных, связях нескольких таблиц, необходимости формирования таргета и наличии нестандартных ограничений.

## 2. Группы датасетов

### 2.1. Бинарная классификация

| Датасет | Таргет | Наблюдений | Обоснование выбора | Группа |
|---|---|---:|---|---|
| [Bank Marketing](bank_marketing/EDA_bank_marketing.md) | `y` | 45 211 | Дисбаланс классов, `unknown`, специальный код `pdays = -1`, утечка через `duration` при прогнозе до звонка | Простые |
| [Online Shoppers Purchasing Intention](online_shoppers/EDA_online_shoppers.md) | `Revenue` | 12 330 | Дисбаланс, повторяющиеся записи, накопленные показатели сессии и риск утечки через `PageValues` | Простые |
| [IEEE-CIS Fraud Detection](ieee-fraud-detection/EDA_ieee_fraud_detection.md) | `isFraud` | 590 540 | Редкие мошеннические операции, разреженные признаки, частичное покрытие `identity`, отличия схем train/test и временная структура | Основные |
| [Bosch Production Line Performance](bosch-production-line-performance/EDA_bosch_production_line_performance.md) | `Response` | 1 183 747 | Редкий производственный брак, высокая размерность, структурные пропуски и измерения разных производственных станций | Основные |
| [Home Credit Default Risk](home-credit-default-risk/EDA_home_credit_default_risk.md) | `TARGET` | 307 511 | Кредитный риск, специальные значения, многочисленные связанные таблицы, неполная история и ограничения доступности признаков | Основные |
| [Olist Brazilian E-Commerce](olist_brazilian_ecommerce/EDA_olist_brazilian_ecommerce.md) | `late_delivery` (формируется из дат) | 96 470 с меткой | Прогноз просрочки доставки, формирование таргета, связи девяти таблиц, неоднозначные исходы и временная валидация | Основные |
| [SM Lab / Спортмастер](sm_lab_sales_funnel/EDA_sm_lab_sales_funnel.md) | `add_to_cart_flag` / `create_order_flag` | 7 000 000 | Два этапа воронки, утечка через последующие действия, повторные пользователи и несовместимость полных и сокращённых версий | Основные |
| [Т-Банк: Воронка авиабилетов](tbank_avia_funnel/EDA_tbank_avia_funnel.md) | Успешная покупка (по статусу сессии) | 38 561 сессия | Формирование исхода из событий экранов, редкие подтверждённые покупки, неоднозначные метки и зависимость сессий одного клиента | Основные |

### 2.2. Многоклассовая классификация

| Датасет | Таргет | Наблюдений | Обоснование выбора | Группа |
|---|---|---:|---|---|
| [Predict Students' Dropout and Academic Success](student_dropout/EDA_student_dropout.md) | `Target` | 4 424 | Три исхода обучения, категориальные коды, доступность академических результатов первого и второго семестров | Простые |
| [Diabetes 130-US Hospitals](diabetes/EDA_diabetes.md) | `readmitted` | 101 766 | Три класса, повторные госпитализации одних пациентов, пропуски `?`, признаки, доступные только к выписке | Простые |
| [Airbnb New User Bookings](airbnb-recruiting-new-user-bookings/EDA_airbnb_new_user_bookings.md) | `country_destination` | 213 451 | Двенадцать классов, преобладание `NDF`, специальные значения, утечка через `date_first_booking`, сдвиг train/test и ограничения журнала сессий | Основные |

### 2.3. Регрессия

| Датасет | Таргет | Наблюдений | Обоснование выбора | Группа |
|---|---|---:|---|---|
| [Ames Housing](ames_housing/EDA_ames_housing.md) | `SalePrice` | 1 460 | Числовые и категориальные признаки, структурные пропуски, необычные сочетания площади и цены | Простые |
| [Bike Sharing](bike_sharing/EDA_bike_sharing.md) | `cnt` | 17 379 | Почасовые наблюдения, отсутствующие часы, утечка через `casual` и `registered`, временная валидация | Простые |
| [Avito Demand Prediction](avito-demand-prediction/EDA_avito_demand_prediction.md) | `deal_probability` | 1 503 424 | Числовой таргет с преобладанием нулей, тексты, пропуски, аномалии цен и временные ограничения вспомогательных таблиц | Основные |
| [Rossmann Store Sales](rossmann-store-sales/EDA_rossmann_store_sales.md) | `Sales` | 1 017 209 | Прогноз выручки, закрытые магазины, сезонность, структурные пропуски и утечка через фактический `Customers` | Основные |

### 2.4. Задача, требующая уточнения таргета

| Датасет | Возможный таргет | Наблюдений | Обоснование выбора | Группа |
|---|---|---:|---|---|
| [Т-Банк: Коммуникации в Городе](tbank_gorod_communications/EDA_tbank_gorod_communications.md) | Факт или количество заказов выбранного сервиса (`orders_amt_*`) | 118 189 | Шесть счётчиков заказов вместо единого таргета, редкие события, нерегулярные наблюдения клиентов и неизвестный горизонт прогноза | Основные |

Для Т-Банка «Коммуникации в Городе» бинарная классификация или регрессия определяется только после выбора сервиса и определения таргета. Датасеты не объединяются между собой и не предполагают использования одной общей модели.

## 3. Какие возможности агента проверяются

| Проверяемая особенность | Датасеты | Ожидаемое действие агента |
|---|---|---|
| Определение и формирование таргета | Все шестнадцать | Определить готовый таргет, сформировать его из исходных полей или запросить уточнение; выбрать тип задачи |
| Дисбаланс классов и стоимость ошибок | Bank Marketing, Online Shoppers, Student Dropout, Diabetes, IEEE-CIS, Bosch, Home Credit, Olist, Airbnb, SM Lab, Т-Банк Авиа | Не ограничиваться accuracy; выбирать метрику с учётом постановки и редкости положительных исходов |
| Пропуски и специальные значения | Bank Marketing, Ames Housing, Diabetes, IEEE-CIS, Bosch, Home Credit, Avito, Airbnb, Olist, Т-Банк Авиа | Различать обычные пропуски, специальные коды, структурное отсутствие данных и неизвестные исходы |
| Категориальные признаки с числовыми кодами | Online Shoppers, Student Dropout, Bike Sharing, Diabetes | Не принимать коды категорий за непрерывные измерения |
| Связи таблиц и уровень наблюдения | IEEE-CIS, Bosch, Home Credit, Avito, Olist, Airbnb, Т-Банк Авиа | Определять ключи и кратность связей; агрегировать события без размножения основных наблюдений |
| Утечки и доступность признаков | Bank Marketing, Bike Sharing, Ames Housing, Online Shoppers, Student Dropout, Diabetes, Rossmann, Airbnb, SM Lab, Olist, Avito, Home Credit, Т-Банк Авиа, Т-Банк Город | Учитывать момент прогноза; исключать недоступные будущие события и признаки, раскрывающие ответ |
| Временные и групповые зависимости | Bank Marketing, Bike Sharing, Ames Housing, Diabetes, IEEE-CIS, Bosch, Rossmann, Avito, Airbnb, Olist, SM Lab, оба датасета Т-Банка | Выбирать временное или групповое разбиение в соответствии со сценарием применения модели |
| Различия схем и выборок | IEEE-CIS, Home Credit, Rossmann, Avito, Airbnb, SM Lab | Проверять согласованность train/test или версий данных, не считать пересекающиеся выборки независимыми |
| Аномалии и ограничения интерпретации | Все шестнадцать | Проверять необычные значения с учётом предметной области и не объявлять неподтверждённые причины доказанными |

При разработке инструмента EDA дополнительно предусматривается сравнение распределений признаков по осмысленным временным периодам при наличии соответствующих данных, расчёт PSI или других показателей дрифта и расширение визуализации распределений.

Эти результаты служат ориентирами для дальнейшего сравнения ручного анализа с конфигурациями, которые будет формировать AutoML-агент.

## 4. Структура и воспроизведение EDA

Для каждого датасета предусмотрена отдельная папка с ноутбуком `.ipynb` и одноимённым отчётом `.md`. Исходные данные загружаются отдельно по ссылкам в отчётах и размещаются рядом с ноутбуком; исходные архивы и таблицы в репозиторий не включаются.

| Папка | Ноутбук | Данные для запуска | Источник |
|---|---|---|---|
| `bank_marketing/` | [`EDA_bank_marketing.ipynb`](bank_marketing/EDA_bank_marketing.ipynb) | `bank+marketing.zip` | [UCI](https://archive.ics.uci.edu/dataset/222/bank+marketing) |
| `online_shoppers/` | [`EDA_online_shoppers.ipynb`](online_shoppers/EDA_online_shoppers.ipynb) | `online+shoppers+purchasing+intention+dataset.zip` | [UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) |
| `student_dropout/` | [`EDA_student_dropout.ipynb`](student_dropout/EDA_student_dropout.ipynb) | `predict+students+dropout+and+academic+success.zip` | [UCI](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) |
| `diabetes/` | [`EDA_diabetes.ipynb`](diabetes/EDA_diabetes.ipynb) | `diabetes+130-us+hospitals+for+years+1999-2008.zip` | [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) |
| `ames_housing/` | [`EDA_ames_housing.ipynb`](ames_housing/EDA_ames_housing.ipynb) | `house-prices-advanced-regression-techniques.zip` | [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) |
| `bike_sharing/` | [`EDA_bike_sharing.ipynb`](bike_sharing/EDA_bike_sharing.ipynb) | `bike+sharing+dataset.zip` | [UCI](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) |
| `ieee-fraud-detection/` | [`EDA_ieee_fraud_detection.ipynb`](ieee-fraud-detection/EDA_ieee_fraud_detection.ipynb) | `ieee-fraud-detection.zip` | [Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) |
| `bosch-production-line-performance/` | [`EDA_bosch_production_line_performance.ipynb`](bosch-production-line-performance/EDA_bosch_production_line_performance.ipynb) | Шесть архивов `train_*.csv.zip` и `test_*.csv.zip` | [Kaggle](https://www.kaggle.com/competitions/bosch-production-line-performance/data) |
| `home-credit-default-risk/` | [`EDA_home_credit_default_risk.ipynb`](home-credit-default-risk/EDA_home_credit_default_risk.ipynb) | Архивы с заявками и кредитными историями (`*.zip`) | [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) |
| `olist_brazilian_ecommerce/` | [`EDA_olist_brazilian_ecommerce.ipynb`](olist_brazilian_ecommerce/EDA_olist_brazilian_ecommerce.ipynb) | `archive.zip` (девять CSV) | [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) |
| `sm_lab_sales_funnel/` | [`EDA_sm_lab_sales_funnel.ipynb`](sm_lab_sales_funnel/EDA_sm_lab_sales_funnel.ipynb) | `SM Lab DATASET-20261119T095343Z-1-001.zip` | [DANO 2024](https://dano.hse.ru/data2024) |
| `tbank_avia_funnel/` | [`EDA_tbank_avia_funnel.ipynb`](tbank_avia_funnel/EDA_tbank_avia_funnel.ipynb) | `dano_dataset_avia_hashed_corrected_s.xlsx` | DANO, предоставленный набор данных |
| `airbnb-recruiting-new-user-bookings/` | [`EDA_airbnb_new_user_bookings.ipynb`](airbnb-recruiting-new-user-bookings/EDA_airbnb_new_user_bookings.ipynb) | Шесть архивов `*.csv.zip` | [Kaggle](https://www.kaggle.com/competitions/airbnb-recruiting-new-user-bookings/data) |
| `avito-demand-prediction/` | [`EDA_avito_demand_prediction.ipynb`](avito-demand-prediction/EDA_avito_demand_prediction.ipynb) | `train.zip`, `test.zip`, `*_active.zip`, `periods_*.zip` | [Kaggle](https://www.kaggle.com/competitions/avito-demand-prediction/data) |
| `rossmann-store-sales/` | [`EDA_rossmann_store_sales.ipynb`](rossmann-store-sales/EDA_rossmann_store_sales.ipynb) | `rossmann-store-sales.zip` | [Kaggle](https://www.kaggle.com/competitions/rossmann-store-sales/data) |
| `tbank_gorod_communications/` | [`EDA_tbank_gorod_communications.ipynb`](tbank_gorod_communications/EDA_tbank_gorod_communications.ipynb) | `коммуникации по Городу.csv` | DANO, предоставленный набор данных |

Для запуска используются Python, Jupyter, `pandas`, `numpy`, `matplotlib` и `seaborn`; для чтения XLSX в датасете Т-Банка с воронкой авиабилетов также требуется `openpyxl`. Точный перечень исходных файлов и ссылки на них приведены в соответствующих `.md`.

Ноутбуки выполняются последовательно сверху вниз в папке датасета. Расчёты и графики находятся в `.ipynb`, а результаты исследования и выводы - в `.md`.

## 5. Результат этапа

Для шестнадцати датасетов исследованы таргеты и возможные типы задач, качество и структура данных, зависимости наблюдений, различия выборок и риски утечек. Отдельно выделены случаи, когда до обучения необходимо сформировать метку, определить горизонт прогноза или подтвердить доступность признаков. Полученные результаты составляют основу для первичной проверки конфигураций AutoML-агента на простых датасетах и дальнейшей оценки на основных датасетах.