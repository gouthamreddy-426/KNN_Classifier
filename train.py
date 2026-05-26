import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

# -----------------------------
# LOAD DATA
# -----------------------------

df = pd.read_csv("data/housing.csv")

# -----------------------------
# FEATURES & TARGET
# -----------------------------

X = df[['area', 'bedrooms', 'bathrooms']]

y = df['price']

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# FEATURE SCALING
# -----------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# -----------------------------
# MODEL
# -----------------------------

model = KNeighborsRegressor(
    n_neighbors=5,
    weights='distance',
    metric='euclidean'
)

# -----------------------------
# TRAIN MODEL
# -----------------------------

model.fit(X_train_scaled, y_train)

# -----------------------------
# SAVE MODEL
# -----------------------------

pickle.dump(
    model,
    open("models/knn_model.pkl", "wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl", "wb")
)

print("KNN Model Saved Successfully!")