import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
import cv2

def evalute_regr(regr, X_train, X_val, y_train, y_val):
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_val = X_val.reshape(X_val.shape[0], -1)
    regr.fit(X_train, y_train)
    y_pred = regr.predict(X_val)
    val_mae = mean_absolute_error(y_val, y_pred)
    print(f"Validation MAE: {val_mae:.2f}")

def evaluate_null(X_train, X_val, y_train, y_val):
    print("Evaluating null...")
    regr = DummyRegressor(strategy="mean")
    evalute_regr(regr, X_train, X_val, y_train, y_val)

def evaluate_svr(X_train, X_val, y_train, y_val):
    print("Evaluating svr...")
    regr = SVR()
    evalute_regr(regr, X_train, X_val, y_train, y_val)

def load_data(n_obs, folder_path="images"):
    print(f"Loading data...{n_obs} samples")
    images = []
    labels = []
    for filename in os.listdir(folder_path)[:n_obs]:
        if filename.endswith(".png"):
            num_circles = int(filename.split("_")[3].split(".")[0])
            img = cv2.imread(os.path.join(folder_path, filename), cv2.IMREAD_GRAYSCALE)
            img = img / 255.0  # Normalize
            images.append(img)
            labels.append(num_circles)
    return np.array(images), np.array(labels)

def evaluate_cnn(X_train, X_val, y_train, y_val):
    print("Evaluating cnn...")
    X_train = X_train.reshape((-1, 128, 128, 1))
    X_val = X_val.reshape((-1, 128, 128, 1))
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(1)  # Output layer for regression
    ])
    model.compile(optimizer='adam', loss='mae', metrics=['mae'])
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_val, y_val)
    )
    y_pred = model.predict(X_val)
    val_mae = mean_absolute_error(y_val, y_pred)
    print(f"Validation MAE: {val_mae:.2f}")

if __name__ == "__main__":
    X, y = load_data(100)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    evaluate_cnn(X_train, X_val, y_train, y_val)
    evaluate_null(X_train, X_val, y_train, y_val)
    evaluate_svr(X_train, X_val, y_train, y_val)
