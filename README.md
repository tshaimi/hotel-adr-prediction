# Hotel Average Daily Rate (ADR) Prediction

Predicts a booking's **average daily rate** from the public Hotel Booking Demand dataset (**119,390 bookings**, 2 hotels in Portugal, 2015 to 2017), so a revenue team can price rooms and forecast income. Individual machine learning assignment, Hult International Business School (Fall 2026).

## What I did
1. **EDA**: distributions, a correlation heatmap, and ADR broken down by hotel type, customer type, lead time, length of stay, and special requests.
2. **Cleaning**: capped ADR and numeric outliers with the IQR rule, imputed missing values, and one-hot encoded the categorical columns.
3. **Feature selection with three methods**: SelectKBest (F-test), LASSO, and random-forest importance. Room type A, August arrivals, a large travel agent, City Hotel, and lead time ranked high across all three.
4. **Five regression models** on an 80/20 split, then tuned the best one.

## Results (20% test set)

| Model | RMSE | R² | MAE |
|---|---|---|---|
| Linear regression | 25.15 | 0.68 | 18.24 |
| Gradient boosting (default) | 23.24 | 0.73 | 16.93 |
| KNN | 20.82 | 0.78 | 12.22 |
| Decision tree | 19.18 | 0.81 | 8.67 |
| **Random forest** | **15.09** | **0.88** | **7.45** |

Two tuned random-forest settings did not beat the default (best tuned: R² 0.88, RMSE 15.27).

## Caveat and next step
The feature set still includes columns recorded **after** the stay (`reservation_status`, its date, `assigned_room_type`). A model used at booking time would not have them, so the next version drops them and re-scores the models.

## Run it
Open the notebook in Colab and upload `hotel_bookings.csv` (Kaggle: "Hotel booking demand").

**Stack:** Python, pandas, scikit-learn, seaborn
