# 🍎🥛 Food Supply Chain Demand Prediction

> A Machine Learning pipeline to predict **weekly food demand** for Fruits, Vegetables, Dairy & Meat — including weather, festival, and promotion effects.

---

## 📌 Project Overview

This project builds an end-to-end ML system to forecast weekly demand in a food supply chain. It helps businesses:

- **Reduce waste** by avoiding overstock of perishable goods
- **Prevent stockouts** during festivals and seasonal peaks
- **Optimize reorder quantities** based on shelf life and lead time
- **Understand demand drivers** like weather, promotions, and holidays

---

## 🗂️ Project Structure

```
food-supply-demand-prediction/
│
├── food_demand_prediction.py   # Main ML pipeline (data → features → model → forecast)
├── food_supply_data.csv        # Auto-generated synthetic dataset (replace with real data)
└── README.md                   # This file
```

---

## 📦 Dataset

The script auto-generates a realistic synthetic dataset if no CSV is found. It covers:

| Column | Description |
|---|---|
| `week_start_date` | Monday start of each week |
| `product_id` | Unique product identifier |
| `product_category` | Fruit / Vegetable / Dairy / Meat |
| `demand_kg` | 🎯 Target variable — weekly demand in kg |
| `avg_temp_c` | Average temperature that week |
| `rainfall_mm` | Rainfall in mm |
| `season` | Winter / Spring / Summer / Autumn |
| `unit_price` | Price per kg |
| `discount_pct` | Discount percentage (0–25%) |
| `is_on_promotion` | Promotion flag (0 or 1) |
| `is_festival_week` | Festival week flag (0 or 1) |
| `festival_name` | Festival name (Diwali, Pongal, Christmas, etc.) |
| `days_to_next_festival` | Days until next festival |
| `is_school_holiday` | School holiday flag |
| `shelf_life_days` | Product shelf life in days |
| `harvest_season` | Harvest season flag for fruits/veg |
| `cold_chain_ok` | Cold chain integrity flag for dairy/meat |

### Supported Products (out of the box)

| Product | Category | Shelf Life |
|---|---|---|
| Mango | Fruit | 7 days |
| Banana | Fruit | 6 days |
| Tomato | Vegetable | 5 days |
| Spinach | Vegetable | 4 days |
| Milk | Dairy | 5 days |
| Cheese | Dairy | 14 days |
| Chicken | Meat | 3 days |
| Mutton | Meat | 3 days |

---

## 🔧 Features Engineered

The pipeline automatically creates **33 features** from raw data:

**Time Features**
- Week number, month, quarter, year, season code

**Weather Features**
- Cold/hot weather flags, rain impact score

**Price & Promotion Features**
- Effective price (after discount), heavy discount flag, promotion indicator

**Festival Features**
- Festival urgency score (3 = very high, 0 = normal), days to next festival

**Food-Specific Features**
- Perishability risk score, cold chain flag, harvest season indicator

**Lag & Rolling Features**
- `demand_lag_1w`, `demand_lag_2w`, `demand_lag_4w`, `demand_lag_52w`
- `rolling_avg_4w`, `rolling_avg_8w`, `rolling_std_4w`, `demand_trend`

---

## 🤖 Model

Uses **Gradient Boosting Regressor** (scikit-learn) — a powerful ensemble tree model ideal for tabular food supply data.

```
Algorithm : Gradient Boosting Regressor
Trees     : 300 estimators
Max Depth : 6
Learning  : 0.05 (shrinkage)
Subsample : 0.8
Split     : Time-based (no data leakage)
```

### Why not a neural network?
For weekly tabular data with < 10,000 rows, tree-based models consistently outperform LSTMs. XGBoost or GBM is the industry standard for supply chain forecasting at this scale.

---

## 📊 Results

| Metric | Value | Meaning |
|---|---|---|
| **MAE** | ~48 kg | Average prediction error per product per week |
| **RMSE** | ~70 kg | Penalizes large errors more heavily |
| **MAPE** | ~8.8% | Percentage error — lower is better |
| **Accuracy** | **~91%** | Overall demand prediction accuracy |

### Top Predictors

```
rolling_avg_4w    ████████████████████████████████████  49.8%  ← Most powerful
demand_lag_1w     ████████████████████                  28.6%
demand_lag_52w    ████████                              11.7%
demand_lag_2w     █                                      1.1%
discount_pct      █                                      1.0%
avg_temp_c                                               0.9%
```

### Sample 4-Week Forecast

```
🥛 MILK_004     [Dairy]     :  1200 → 1081 → 1128 → 1325 kg (festival spike!)
🍅 TOMATO_002   [Vegetable] :   790 →  805 →  713 →  978 kg
🍗 CHICKEN_006  [Meat]      :   663 →  675 →  648 →  648 kg
🥭 MANGO_001    [Fruit]     :   410 →  458 →  392 →  494 kg
```

---

## 📦 Reorder Recommendation Engine

The model output feeds directly into a smart reorder calculator:

```
Reorder Qty   = (Predicted Demand + Safety Stock) − Usable Current Stock
Safety Stock  = Predicted Demand × 15%
Usable Stock  = min(current_stock, demand × shelf_life_factor)
Reorder Alert = 🔴 ORDER NOW  if stock < (demand × lead_time / 7)
              = ✅ SUFFICIENT otherwise
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/food-supply-demand-prediction.git
cd food-supply-demand-prediction
```

### 2. Install Dependencies

```bash
pip install scikit-learn pandas numpy
```

> 💡 Optional but recommended: install `xgboost` for better accuracy
> ```bash
> pip install xgboost
> ```

### 3. Run the Pipeline

```bash
python food_demand_prediction.py
```

The script will automatically:
1. ✅ Generate a synthetic dataset (or load your own CSV)
2. ✅ Engineer all 33 features
3. ✅ Train the Gradient Boosting model
4. ✅ Print evaluation metrics
5. ✅ Show 4-week demand forecast per product
6. ✅ Generate reorder recommendations

---

## 🔄 Using Your Own Data

Replace the synthetic data generation block with your real CSV:

```python
# Replace this line:
df = pd.read_csv('your_real_data.csv', parse_dates=['week_start_date'])
```

Make sure your CSV has these minimum required columns:

```
week_start_date, product_id, product_category, demand_kg,
avg_temp_c, rainfall_mm, unit_price, discount_pct,
is_on_promotion, is_festival_week, festival_name,
days_to_next_festival, shelf_life_days
```

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data manipulation & feature engineering |
| `numpy` | Numerical operations |
| `scikit-learn` | ML model, metrics, preprocessing |
| `xgboost` *(optional)* | Faster, more accurate boosting |

---

## 🔮 Future Improvements

- [ ] Add LSTM / Prophet model for comparison
- [ ] Streamlit dashboard for visual forecasting
- [ ] Multi-level forecasting (store → region → national)
- [ ] Real-time data ingestion from ERP/POS systems
- [ ] Automated retraining pipeline (MLflow / Airflow)
- [ ] REST API with FastAPI for integration

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙌 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

1. Fork the repo
2. Create your feature branch: `git checkout -b feature/add-lstm-model`
3. Commit your changes: `git commit -m 'Add LSTM model comparison'`
4. Push to the branch: `git push origin feature/add-lstm-model`
5. Open a Pull Request

---

## 📬 Contact

Built with ❤️ for the Food Supply Chain community.  
Feel free to open an issue or start a discussion!

---

> ⭐ If this project helped you, please give it a star on GitHub!
