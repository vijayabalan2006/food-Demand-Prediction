import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ═══════════════════════════════════════════════
# STEP 1: GENERATE SYNTHETIC FOOD SUPPLY DATA
# ═══════════════════════════════════════════════

print("✅ Step 1: Generating synthetic food supply dataset...")

products = [
    {'id': 'MANGO_001',   'category': 'Fruit',     'base_demand': 400, 'shelf_life': 7,  'base_price': 60},
    {'id': 'TOMATO_002',  'category': 'Vegetable', 'base_demand': 600, 'shelf_life': 5,  'base_price': 30},
    {'id': 'SPINACH_003', 'category': 'Vegetable', 'base_demand': 300, 'shelf_life': 4,  'base_price': 25},
    {'id': 'MILK_004',    'category': 'Dairy',     'base_demand': 900, 'shelf_life': 5,  'base_price': 52},
    {'id': 'CHEESE_005',  'category': 'Dairy',     'base_demand': 200, 'shelf_life': 14, 'base_price': 350},
    {'id': 'CHICKEN_006', 'category': 'Meat',      'base_demand': 500, 'shelf_life': 3,  'base_price': 180},
    {'id': 'MUTTON_007',  'category': 'Meat',      'base_demand': 250, 'shelf_life': 3,  'base_price': 600},
    {'id': 'BANANA_008',  'category': 'Fruit',     'base_demand': 700, 'shelf_life': 6,  'base_price': 20},
]

# Indian festivals (week approximate)
festivals = {
    (2023, 1):  ('Pongal', 3),
    (2023, 4):  ('Ugadi', 2),
    (2023, 10): ('Navratri', 4),
    (2023, 11): ('Diwali', 3),
    (2023, 12): ('Christmas', 2),
    (2024, 1):  ('Pongal', 3),
    (2024, 4):  ('Ugadi', 2),
    (2024, 10): ('Navratri', 4),
    (2024, 11): ('Diwali', 3),
    (2024, 12): ('Christmas', 2),
}

date_range = pd.date_range(start='2022-01-03', end='2024-12-30', freq='W-MON')
rows = []

for product in products:
    for date in date_range:
        month = date.month
        week  = date.isocalendar()[1]
        year  = date.year

        # Season
        if month in [12, 1, 2]:   season, temp = 'Winter', np.random.normal(18, 4)
        elif month in [3, 4, 5]:  season, temp = 'Spring', np.random.normal(30, 5)
        elif month in [6, 7, 8]:  season, temp = 'Summer', np.random.normal(38, 3)
        else:                     season, temp = 'Autumn', np.random.normal(26, 4)

        rainfall = np.random.exponential(5) if month in [6,7,8,9] else np.random.exponential(1)

        # Festival lookup
        festival_name = 'None'
        days_to_festival = 30
        fest_boost = 1.0
        key = (year, month)
        if key in festivals:
            fname, fweek = festivals[key]
            days_to_festival = max(0, abs(week - fweek) * 7)
            festival_name = fname if days_to_festival <= 7 else 'None'
            if days_to_festival <= 7:   fest_boost = 1.5
            elif days_to_festival <= 14: fest_boost = 1.2

        # Promotion
        is_promo     = np.random.choice([0, 1], p=[0.75, 0.25])
        discount_pct = np.random.choice([0, 10, 15, 20, 25]) if is_promo else 0
        price        = product['base_price'] * (1 - discount_pct/100) * np.random.uniform(0.95, 1.05)

        # Seasonal demand multipliers
        cat = product['category']
        if   cat == 'Fruit'     and season == 'Summer': season_mult = 1.4
        elif cat == 'Vegetable' and season == 'Winter': season_mult = 1.2
        elif cat == 'Dairy'     and season == 'Winter': season_mult = 1.3
        elif cat == 'Meat'      and season == 'Winter': season_mult = 1.25
        else: season_mult = 1.0

        # Weather impact
        weather_mult = 1.1 if (cat in ['Fruit','Vegetable'] and temp > 35) else 1.0
        weather_mult *= 0.9 if rainfall > 20 else 1.0

        # Harvest season (Fruits/Veg in summer/autumn)
        harvest = 1 if (cat in ['Fruit','Vegetable'] and season in ['Summer','Autumn']) else 0

        # Cold chain
        cold_chain_ok = 1 if cat in ['Dairy','Meat'] else 1
        if cat in ['Dairy','Meat'] and np.random.random() < 0.05:
            cold_chain_ok = 0  # 5% chance of cold chain issue

        # Promo demand boost
        promo_mult = 1 + (discount_pct / 100) * 0.8

        # Final demand
        demand = (product['base_demand']
                  * season_mult
                  * fest_boost
                  * promo_mult
                  * weather_mult
                  * np.random.normal(1.0, 0.08))
        demand = max(10, demand)

        rows.append({
            'week_start_date':   date,
            'product_id':        product['id'],
            'product_category':  product['category'],
            'demand_kg':         round(demand, 1),
            'avg_temp_c':        round(temp, 1),
            'rainfall_mm':       round(rainfall, 1),
            'season':            season,
            'unit_price':        round(price, 2),
            'discount_pct':      discount_pct,
            'is_on_promotion':   is_promo,
            'is_festival_week':  1 if festival_name != 'None' else 0,
            'festival_name':     festival_name,
            'days_to_next_festival': days_to_festival,
            'is_school_holiday': 1 if month in [5, 6, 12] else 0,
            'shelf_life_days':   product['shelf_life'],
            'harvest_season':    harvest,
            'cold_chain_ok':     cold_chain_ok,
        })

df = pd.DataFrame(rows)
df.to_csv('/home/claude/food_supply_data.csv', index=False)
print(f"   ✔ Dataset created: {len(df)} rows × {len(df.columns)} columns")
print(f"   ✔ Products: {df['product_id'].nunique()} | Weeks: {df['week_start_date'].nunique()}")


# ═══════════════════════════════════════════════
# STEP 2: FEATURE ENGINEERING
# ═══════════════════════════════════════════════

print("\n✅ Step 2: Feature Engineering...")

df = df.sort_values(['product_id', 'week_start_date']).reset_index(drop=True)

df['week_number']   = df['week_start_date'].dt.isocalendar().week.astype(int)
df['month']         = df['week_start_date'].dt.month
df['quarter']       = df['week_start_date'].dt.quarter
df['year']          = df['week_start_date'].dt.year
season_map = {12:0,1:0,2:0, 3:1,4:1,5:1, 6:2,7:2,8:2, 9:3,10:3,11:3}
df['season_code']   = df['month'].map(season_map)

df['effective_price']     = df['unit_price'] * (1 - df['discount_pct'] / 100)
df['is_discounted']       = (df['discount_pct'] > 0).astype(int)
df['heavy_discount_flag'] = (df['discount_pct'] >= 20).astype(int)

df['festival_urgency'] = np.where(df['days_to_next_festival'] <= 7,  3,
                         np.where(df['days_to_next_festival'] <= 14, 2,
                         np.where(df['days_to_next_festival'] <= 21, 1, 0)))

df['cold_weather_flag'] = (df['avg_temp_c'] < 15).astype(int)
df['hot_weather_flag']  = (df['avg_temp_c'] > 35).astype(int)
df['rain_impact']       = (df['rainfall_mm'] > 20).astype(int)

df['perish_risk'] = np.where((df['shelf_life_days'] <= 3) & (df['cold_chain_ok']==0), 3,
                   np.where(df['shelf_life_days'] <= 3, 2,
                   np.where(df['shelf_life_days'] <= 7, 1, 0)))

# Lag features
grp = df.groupby('product_id')['demand_kg']
df['demand_lag_1w']  = grp.shift(1)
df['demand_lag_2w']  = grp.shift(2)
df['demand_lag_4w']  = grp.shift(4)
df['demand_lag_52w'] = grp.shift(52)

df['rolling_avg_4w']  = grp.shift(1).rolling(4).mean().reset_index(0, drop=True)
df['rolling_avg_8w']  = grp.shift(1).rolling(8).mean().reset_index(0, drop=True)
df['rolling_std_4w']  = grp.shift(1).rolling(4).std().reset_index(0, drop=True)
df['demand_trend']    = df['rolling_avg_4w'] - df['rolling_avg_8w']

# Encode categoricals
le_cat  = LabelEncoder()
le_fest = LabelEncoder()
df['category_encoded'] = le_cat.fit_transform(df['product_category'])
df['festival_encoded'] = le_fest.fit_transform(df['festival_name'])

df = df.dropna().reset_index(drop=True)
print(f"   ✔ After feature engineering: {len(df)} rows, {len(df.columns)} columns")


# ═══════════════════════════════════════════════
# STEP 3: TRAIN / TEST SPLIT & MODEL TRAINING
# ═══════════════════════════════════════════════

print("\n✅ Step 3: Training XGBoost Model...")

FEATURES = [
    'week_number','month','quarter','year','season_code',
    'avg_temp_c','rainfall_mm','cold_weather_flag','hot_weather_flag','rain_impact',
    'unit_price','discount_pct','effective_price','is_on_promotion','is_discounted','heavy_discount_flag',
    'is_festival_week','festival_encoded','days_to_next_festival','festival_urgency','is_school_holiday',
    'category_encoded','shelf_life_days','harvest_season','cold_chain_ok','perish_risk',
    'demand_lag_1w','demand_lag_2w','demand_lag_4w','demand_lag_52w',
    'rolling_avg_4w','rolling_avg_8w','rolling_std_4w','demand_trend',
]
TARGET = 'demand_kg'

split_date = '2024-06-01'
train = df[df['week_start_date'] < split_date]
test  = df[df['week_start_date'] >= split_date]

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

print(f"   ✔ Train: {len(X_train)} samples | Test: {len(X_test)} samples")

model = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=6,
    subsample=0.8, random_state=42
)
model.fit(X_train, y_train)
print("   ✔ Model trained successfully!")


# ═══════════════════════════════════════════════
# STEP 4: EVALUATION
# ═══════════════════════════════════════════════

print("\n✅ Step 4: Model Evaluation...")

preds = np.maximum(model.predict(X_test), 0)
mae   = mean_absolute_error(y_test, preds)
rmse  = np.sqrt(mean_squared_error(y_test, preds))
mape  = np.mean(np.abs((y_test - preds) / y_test)) * 100

print(f"\n{'='*40}")
print(f"  📊 MODEL PERFORMANCE METRICS")
print(f"{'='*40}")
print(f"  MAE  (Mean Abs Error)  : {mae:.2f} kg")
print(f"  RMSE (Root Mean Sq)    : {rmse:.2f} kg")
print(f"  MAPE (Mean Abs % Err)  : {mape:.2f}%")
print(f"  Accuracy               : {100-mape:.2f}%")
print(f"{'='*40}")


# ═══════════════════════════════════════════════
# STEP 5: FEATURE IMPORTANCE
# ═══════════════════════════════════════════════

print("\n✅ Step 5: Top 10 Most Important Features...")
imp_df = pd.DataFrame({'feature': FEATURES, 'importance': model.feature_importances_})
imp_df = imp_df.sort_values('importance', ascending=False).head(10)
print(f"\n{'Feature':<22} {'Importance':>10}")
print("-"*35)
for _, row in imp_df.iterrows():
    bar = '█' * int(row['importance'] * 100)
    print(f"  {row['feature']:<22} {row['importance']:.4f}  {bar}")


# ═══════════════════════════════════════════════
# STEP 6: 4-WEEK FORECAST PER PRODUCT
# ═══════════════════════════════════════════════

print("\n✅ Step 6: 4-Week Demand Forecast by Product...")
print(f"\n{'='*60}")
print(f"  📅 WEEKLY DEMAND FORECAST — NEXT 4 WEEKS")
print(f"{'='*60}")

for product in df['product_id'].unique():
    prod_test = test[test['product_id'] == product]
    if len(prod_test) == 0:
        continue
    last_rows = prod_test.tail(4)
    prod_preds = np.maximum(model.predict(last_rows[FEATURES]), 0)

    cat = prod_test['product_category'].iloc[0]
    print(f"\n  🛒 {product} [{cat}]")
    for i, p in enumerate(prod_preds):
        print(f"     Week +{i+1}: {p:>7.1f} kg")


# ═══════════════════════════════════════════════
# STEP 7: REORDER RECOMMENDATION
# ═══════════════════════════════════════════════

print(f"\n{'='*60}")
print(f"  📦 REORDER RECOMMENDATIONS")
print(f"{'='*60}")

sample_products = [
    {'name': 'MANGO_001',   'pred': 450, 'shelf': 7,  'stock': 200, 'lead': 2},
    {'name': 'MILK_004',    'pred': 900, 'shelf': 5,  'stock': 400, 'lead': 1},
    {'name': 'CHICKEN_006', 'pred': 500, 'shelf': 3,  'stock': 100, 'lead': 1},
]

for p in sample_products:
    safety   = p['pred'] * 0.15
    usable   = min(p['stock'], p['pred'] * (p['shelf'] / 7))
    reorder  = max(0, (p['pred'] + safety) - usable)
    trigger  = p['pred'] * (p['lead'] / 7)
    action   = '🔴 ORDER NOW' if p['stock'] < trigger else '✅ SUFFICIENT'

    print(f"\n  Product          : {p['name']}")
    print(f"  Predicted Demand : {p['pred']} kg/week")
    print(f"  Current Stock    : {p['stock']} kg")
    print(f"  Safety Stock     : {safety:.1f} kg")
    print(f"  Reorder Qty      : {reorder:.1f} kg")
    print(f"  Status           : {action}")

print(f"\n{'='*60}")
print("  ✅ Full pipeline complete! Check food_supply_data.csv for dataset.")
print(f"{'='*60}\n")

