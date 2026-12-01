# Hotel Reservations Cancellation Prediction

An end-to-end machine learning project that predicts whether a hotel booking will be **canceled** or **not canceled**, using customer, booking, and pricing attributes.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Overview

Online booking channels have changed how hotels receive reservations. A large share of bookings are canceled at little or no cost to the guest, which leads to lost revenue and poor capacity planning for the hotel.

This project builds a complete supervised **binary classification** workflow — from raw data cleaning and exploratory analysis to hyperparameter-tuned models and interpretation — to flag bookings that are likely to be canceled so that hotels can act early (overbooking strategy, deposits, targeted retention offers).

**Target variable:** `booking_status` (`Canceled` / `Not_Canceled`)

---

## Dataset

**File:** [`Hotel Reservations.csv`](Hotel%20Reservations.csv)

| Property | Value |
| --- | --- |
| Rows | 36,275 |
| Columns | 19 |
| Canceled | 11,885 (32.8%) |
| Not canceled | 24,390 (67.2%) |

**Feature groups**

| Group | Features |
| --- | --- |
| Guest composition | `no_of_adults`, `no_of_children`, `repeated_guest` |
| Stay details | `no_of_weekend_nights`, `no_of_week_nights`, `type_of_meal_plan`, `room_type_reserved` |
| Booking timing | `lead_time`, `arrival_year`, `arrival_month`, `arrival_date` |
| Services | `required_car_parking_space`, `no_of_special_requests` |
| Channel | `market_segment_type` |
| History | `no_of_previous_cancellations`, `no_of_previous_bookings_not_canceled` |
| Pricing | `avg_price_per_room` |
| Target | `booking_status` |

---

## ML Workflow

1. **Data cleaning** — dropped `Booking_ID`, engineered a single `date of arrival` feature from the year/month/day columns, removed rows with missing or invalid values (e.g. zero adults).
2. **Exploratory Data Analysis** — univariate and bivariate analysis of guest composition, stay length, arrival date, services, lead time, market segment, guest history, and price against the cancellation label.
3. **Feature preparation** — IQR-based outlier removal on `lead_time` and `avg_price_per_room`, label encoding of categorical variables, and standard scaling of continuous features.
4. **Correlation analysis** — correlation heatmap to inspect linear relationships and redundancy.
5. **Modeling** — `train_test_split` (80/20, stratified by random seed) followed by three classifiers.
6. **Hyperparameter tuning** — `GridSearchCV` with 5-fold cross-validation for every model:
   - Decision Tree — `max_depth`, `min_samples_leaf`, `min_samples_split`, `criterion`
   - Random Forest — same tree-space grid
   - Logistic Regression — `penalty`, `C`, `solver`
7. **Evaluation** — confusion matrices, classification reports, accuracy / MAE / MSE, side-by-side model comparison, and feature importance.
8. **Interpretation** — feature importances used to explain *why* bookings are canceled.

---

## Results

Evaluated on the held-out test set (6,725 bookings):

| Model | Accuracy | Precision (canceled) | Recall (canceled) | F1 (weighted) |
| --- | --- | --- | --- | --- |
| **Decision Tree** | **84.7%** | 0.87 | 0.91 | **0.85** |
| Random Forest | 84.0% | 0.84 | 0.95 | 0.83 |
| Logistic Regression | 79.6% | 0.82 | 0.90 | 0.79 |

The **Decision Tree classifier** is the best overall model on accuracy and weighted F1, while Random Forest has the highest recall for cancellations (0.95) — useful when missing a cancellation is more expensive than a false alarm.

### Key insights from EDA

- **Lead time is the strongest driver** — bookings made far in advance cancel much more often than last-minute bookings.
- **Market segment matters** — online-channel reservations account for the largest share of cancellations.
- Couples (2 adults, no children) cancel most often; reservations with children cancel less.
- Cancellations are higher in 2018 than 2017, peaking in **July** and **October**.
- Optional services (meal plan, parking, special requests) have little effect on cancellation.

---

## Project Structure

```
ml/
├── Hotel Reservations Cancelation Prediction.ipynb   # Full analysis & modeling notebook
├── Hotel Reservations Cancelation Prediction.pdf     # Exported report (read-only version)
├── Hotel Reservations.csv                            # Dataset (36,275 rows)
├── description.md                                    # Project overview & data dictionary
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/Aayush5154/ml.git
cd ml

# 2. Create an environment and install dependencies
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt

# 3. Launch the notebook
jupyter notebook "Hotel Reservations Cancelation Prediction.ipynb"
```

The notebook reads `Hotel Reservations.csv` from the same directory, so run it from the repository root.

---

## Tech Stack

- **Python**
- **pandas / NumPy** — data manipulation
- **Matplotlib / Seaborn** — visualization
- **scikit-learn** — preprocessing, models, `GridSearchCV`, metrics
- **Jupyter Notebook** — analysis environment

---

## License & Acknowledgement

Released under the [MIT License](LICENSE).

This project is adapted from the **Hotel Reservations Cancellation Prediction** project in
[Sukhman Singh's Data-Science-Projects](https://github.com/SUKHMAN-SINGH-1612/Data-Science-Projects)
(MIT License, © 2023 Sukhman Singh). The original analysis, notebook, and dataset are credited to the original author.
