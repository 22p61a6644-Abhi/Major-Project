import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

def create_sequences(data, seq_length=60):
    X, y = [], []
    for i in range(len(data) - seq_length):
        # Flatten the sequence for RandomForest
        X.append(data[i:i + seq_length, :].flatten())
        # Predict the next CPU utilization value
        y.append(data[i + seq_length, 0])
    return np.array(X), np.array(y)

def train_model():
    data_path = "synthetic_cpu_data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please run data_generator.py first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    
    print("Preprocessing data...")
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df.drop(columns=["timestamp"], inplace=True)
    
    # Normalize CPU utilization
    scaler = MinMaxScaler()
    df["cpu_utilization"] = scaler.fit_transform(df[["cpu_utilization"]])
    
    # One-hot encode temporal features
    df = pd.get_dummies(df, columns=["hour", "day_of_week"])
    
    data = df.astype(np.float32).values
    
    print("Creating sequences...")
    SEQ_LENGTH = 10 # Shorter sequence for Random Forest to keep features manageable
    X, y = create_sequences(data, SEQ_LENGTH)
    
    # Train/test split (80/20)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    print("Building and training lightweight Random Forest model...")
    # Use max_depth=10 and n_estimators=20 to keep it extremely fast and lightweight
    model = RandomForestRegressor(n_estimators=20, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    print(f"Model trained! R^2 Score on test set: {score:.4f}")
    
    # Save the model
    model_path = "lightweight_model.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}.")

if __name__ == "__main__":
    train_model()
