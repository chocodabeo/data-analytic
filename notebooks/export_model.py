import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Tự động xác định đường dẫn gốc của dự án
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(BASE_DIR, "data", "cleaned_tiki_data_final.csv")
model_output_path = os.path.join(BASE_DIR, "tiki_sales_model.joblib")

# Đọc dữ liệu
df = pd.read_csv(data_path)

numeric_features = [
    "price",
    "original_price",
    "discount_rate",
    "discount_amount",
    "rating_imputed",
    "review_count",
    "favourite_count",
    "number_of_images",
    "has_no_review",
    "has_discount",
    "is_oem",
]
categorical_features = ["category_clean", "fulfillment_type"]

X = df[numeric_features + categorical_features]
y = df["log_quantity_sold"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit encoder & scaler
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_train_cat = ohe.fit_transform(X_train[categorical_features])

scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[numeric_features])

X_train_proc = np.hstack([X_train_num, X_train_cat])

# Huấn luyện mô hình tối ưu
rf_model = RandomForestRegressor(
    n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
)
rf_model.fit(X_train_proc, y_train)

# Đóng gói đối tượng
artifacts = {
    "model": rf_model,
    "scaler": scaler,
    "ohe": ohe,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
}

joblib.dump(artifacts, model_output_path)
print(f"✅ Đã xuất mô hình thành công: {model_output_path}")