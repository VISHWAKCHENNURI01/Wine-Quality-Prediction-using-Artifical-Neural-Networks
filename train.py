import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Input, Dense, Dropout, BatchNormalization
from keras.regularizers import l1_l2
from keras.optimizers import Adam, RMSprop, SGD
from keras.callbacks import EarlyStopping
try:
    from imblearn.over_sampling import SMOTE
except Exception:
    # Fallback simple oversampler when imblearn is not installed.
    # This upsamples each class with replacement to match the majority class count.
    from sklearn.utils import resample
    import numpy as np

    class SMOTE:
        def __init__(self, *args, **kwargs):
            pass

        def fit_resample(self, X, y):
            X = np.array(X)
            y = np.array(y)
            classes, counts = np.unique(y, return_counts=True)
            max_count = counts.max()
            X_res_list = []
            y_res_list = []
            for cls in classes:
                X_c = X[y == cls]
                if len(X_c) == 0:
                    continue
                X_c_up = resample(X_c, replace=True, n_samples=max_count, random_state=21)
                y_c_up = np.full(max_count, cls)
                X_res_list.append(X_c_up)
                y_res_list.append(y_c_up)
            X_res = np.vstack(X_res_list)
            y_res = np.concatenate(y_res_list)
            return X_res, y_res
try:
    import optuna
    _HAS_OPTUNA = True
except Exception:
    _HAS_OPTUNA = False

# ---------------------------
# Load Data
# ---------------------------
df = pd.read_csv("wine_data.csv")
df.drop_duplicates(inplace=True)

X = df.drop("quality", axis=1)
y = df["quality"]

min_quality = y.min()
num_classes = len(y.unique())

# ---------------------------
# Split Data
# ---------------------------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=21, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=21, stratify=y_train_full
)

# ---------------------------
# Preprocessing
# ---------------------------
num_cols = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer(
    [("Scaling", MinMaxScaler(), num_cols)], remainder="drop"
)

X_train_t = preprocessor.fit_transform(X_train)
X_val_t = preprocessor.transform(X_val)
X_test_t = preprocessor.transform(X_test)

# ---------------------------
# SMOTE
# ---------------------------
smote = SMOTE()
X_train_res, y_train_res = smote.fit_resample(X_train_t, y_train)

y_train_res_encoded = to_categorical(y_train_res - min_quality, num_classes=num_classes)
y_val_encoded = to_categorical(y_val - min_quality, num_classes=num_classes)
y_test_encoded = to_categorical(y_test - min_quality, num_classes=num_classes)

# ---------------------------
# Optuna Hyperparameter Tuning
# ---------------------------
def objective(trial):
    lr_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    n_layers = trial.suggest_int("n_layers", 1, 4)
    optimizer_name = trial.suggest_categorical("optimizer", ["Adam", "RMSprop", "SGD"])
    activation = trial.suggest_categorical("activation", ["tanh", "relu"])
    batch_size1 = trial.suggest_categorical("batch_size", [32, 64, 128, 256, 512])

    model = Sequential()
    model.add(Input(shape=(X_train_res.shape[1],)))
    for i in range(n_layers):
        units = trial.suggest_int(f"units{i}", 8, 96)
        dropout = trial.suggest_float(f"dropout{i}", 0.0, 0.5)
        reg = trial.suggest_float(f"reg{i}", 1e-5, 1e-2, log=True)
        model.add(Dense(units, activation=activation, kernel_regularizer=l1_l2(l1=reg, l2=reg)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout))
    model.add(Dense(num_classes, activation="softmax"))

    opt_map = {
        "Adam": Adam(learning_rate=lr_rate),
        "RMSprop": RMSprop(learning_rate=lr_rate),
        "SGD": SGD(learning_rate=lr_rate),
    }
    model.compile(
        optimizer=opt_map[optimizer_name],
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    es = EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True)
    history = model.fit(
        X_train_res, y_train_res_encoded,
        epochs=30, batch_size=batch_size1,
        validation_data=(X_val_t, y_val_encoded),
        callbacks=[es], verbose=0,
    )
    return max(history.history["val_accuracy"])


if _HAS_OPTUNA:
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=21))
    study.optimize(objective, n_trials=50, show_progress_bar=True)
    best_params = study.best_params
    print("Best params:", best_params)
else:
    # Fallback hyperparameters when optuna is not available
    print("optuna not available — using default hyperparameters")
    best_params = {
        "learning_rate": 1e-3,
        "n_layers": 2,
        "optimizer": "Adam",
        "activation": "relu",
        "batch_size": 64,
        "units0": 64,
        "units1": 32,
        "dropout0": 0.2,
        "dropout1": 0.2,
        "reg0": 1e-4,
        "reg1": 1e-4,
    }

# ---------------------------
# Train Final Model
# ---------------------------
model_tuned_new = Sequential()
model_tuned_new.add(Input(shape=(X_train_res.shape[1],)))

for i in range(best_params["n_layers"]):
    model_tuned_new.add(
        Dense(
            best_params[f"units{i}"],
            activation=best_params["activation"],
            kernel_regularizer=l1_l2(l1=best_params[f"reg{i}"], l2=best_params[f"reg{i}"]),
        )
    )
    model_tuned_new.add(BatchNormalization())
    model_tuned_new.add(Dropout(best_params[f"dropout{i}"]))

model_tuned_new.add(Dense(num_classes, activation="softmax"))

opt_map_new = {
    "Adam": Adam(learning_rate=best_params["learning_rate"]),
    "RMSprop": RMSprop(learning_rate=best_params["learning_rate"]),
    "SGD": SGD(learning_rate=best_params["learning_rate"]),
}

model_tuned_new.compile(
    optimizer=opt_map_new[best_params["optimizer"]],
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

es_final = EarlyStopping(monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True)

model_tuned_new.fit(
    X_train_res, y_train_res_encoded,
    epochs=50,
    batch_size=best_params["batch_size"],
    validation_data=(X_val_t, y_val_encoded),
    callbacks=[es_final],
    verbose=2,
)

# ---------------------------
# Evaluate
# ---------------------------
y_pred_prob = model_tuned_new.predict(X_test_t)
y_pred_classes = np.argmax(y_pred_prob, axis=1) + min_quality
print(f"Final Accuracy: {accuracy_score(y_test.to_numpy(), y_pred_classes):.4f}")

# ---------------------------
# Save Artifacts
# ---------------------------
model_tuned_new.save("model.h5")
joblib.dump(preprocessor, "scaler.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")
joblib.dump(int(min_quality), "min_quality.pkl")

print("Saved: model.h5, scaler.pkl, feature_columns.pkl, min_quality.pkl")
