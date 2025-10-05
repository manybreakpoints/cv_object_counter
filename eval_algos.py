import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import matplotlib.pyplot as plt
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
    return val_mae

def evaluate_null(X_train, X_val, y_train, y_val):
    print("Evaluating null...")
    regr = DummyRegressor(strategy="mean")
    return evalute_regr(regr, X_train, X_val, y_train, y_val)

def evaluate_svr(X_train, X_val, y_train, y_val):
    print("Evaluating svr...")
    X_train = X_train[:, ::5, ::5]
    X_val = X_val[:, ::5, ::5]
    regr = SVR()
    return evalute_regr(regr, X_train, X_val, y_train, y_val)

def evaluate_rf(X_train, X_val, y_train, y_val):
    print("Evaluating rf...")
    X_train = X_train[:, ::5, ::5]
    X_val = X_val[:, ::5, ::5]
    regr = RandomForestRegressor()
    return evalute_regr(regr, X_train, X_val, y_train, y_val)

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
        layers.Input(shape=(128, 128, 1)),
        layers.Conv2D(32, (3, 3), activation='relu'),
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
    plt.plot(history.history['mae'], label='mae')
    plt.plot(history.history['val_mae'], label = 'val_mae')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend(loc='lower right')
    plt.savefig("plots/cnn_training")
    plt.close('all')

    y_pred = model.predict(X_val)
    val_mae = mean_absolute_error(y_val, y_pred)
    print(f"Validation MAE: {val_mae:.2f}")
    return val_mae


if __name__ == "__main__":
    X, y = load_data(20_000)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    algos = ['cnn', 'null', 'rf (ds.)', 'svr (ds.)']
    maes = [
        evaluate_cnn(X_train, X_val, y_train, y_val),
        evaluate_null(X_train, X_val, y_train, y_val),
        evaluate_rf(X_train, X_val, y_train, y_val),
        evaluate_svr(X_train, X_val, y_train, y_val),
    ]
    fig, ax = plt.subplots()
    ax.bar(algos, maes, label=algos)
    ax.set_ylabel('MAE')
    ax.set_title(f'Model MAE on Circle Count, train/eval {len(X_train)}/{len(X_val)}')
    plt.savefig("plots/algos_mae")
    plt.close('all')
