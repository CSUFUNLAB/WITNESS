"""Select a student on train-only teacher scores and train the diagnostic MLPs."""

import json
import pickle
import random

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, r2_score, recall_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from witness_data import PARTITIONS, TASKS, row_positions, task_labels

STUDENTS = ("random_forest", "extra_trees", "ridge", "knn", "mlp")


def make_student(name, seed, jobs):
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=300, random_state=seed, n_jobs=jobs)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=jobs)
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "knn":
        regressor = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance"))
        return MultiOutputRegressor(regressor, n_jobs=jobs)
    if name == "mlp":
        regressor = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=0.05,
            learning_rate_init=1e-4, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=30, max_iter=2000, random_state=seed,
        ))
        return MultiOutputRegressor(
            TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler()), n_jobs=jobs,
        )
    raise ValueError(f"Unknown student: {name}")


def predict_student(model, name, x):
    values = np.asarray(model.predict(x), dtype=float)
    return np.clip(values, 0, 1) if name == "mlp" else values


def teacher_partitions(training, scores):
    if not set(scores["ids"]) <= set(training["hashes"]):
        raise ValueError("Student teacher scores must belong to the outer training partition.")
    if "fit_ids" in scores and "validation_ids" in scores:
        fit_ids, validation_ids = scores["fit_ids"], scores["validation_ids"]
    else:
        indices = sorted(range(len(training["ids"])), key=lambda i: training["ids"][i])
        random.Random(42).shuffle(indices)
        n_validation = max(1, int(len(indices) * 0.25))
        available = set(scores["ids"])
        fit_ids = [training["hashes"][i] for i in indices[:-n_validation] if training["hashes"][i] in available]
        validation_ids = [training["hashes"][i] for i in indices[-n_validation:] if training["hashes"][i] in available]
    if set(fit_ids) & set(validation_ids) or len(fit_ids) < 5 or len(validation_ids) < 2:
        raise ValueError("Teacher data need at least five fit samples and two separate validation samples.")
    if set(fit_ids) | set(validation_ids) != set(scores["ids"]):
        raise ValueError("Teacher fit and validation groups must cover the supplied scores.")
    result = []
    for ids in (fit_ids, validation_ids):
        x_rows = row_positions(training["hashes"], ids)
        y_rows = row_positions(scores["ids"], ids)
        result.append((x_rows, scores["scores"][y_rows].reshape(len(ids), -1)))
    return result


def diagnostic_mlp(x, y, seed, epochs):
    model = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu", solver="adam", alpha=1e-4,
        learning_rate_init=1e-3, max_iter=1, warm_start=True, random_state=seed,
    ))
    scaler, mlp = model.named_steps["standardscaler"], model.named_steps["mlpclassifier"]
    x = scaler.fit_transform(x)
    classes = np.unique(y)
    mlp.partial_fit(x, y, classes=classes)
    for _ in range(1, epochs):
        mlp.partial_fit(x, y)
    return model


def run_distillation(data, modality, scores, output, students=STUDENTS, jobs=2, epochs=150):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty. Choose a fresh --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    inputs = {
        part: np.nan_to_num(block["observations"][modality].reshape(len(block["ids"]), -1).astype(float),
                            nan=0.0, posinf=0.0, neginf=0.0)
        for part, block in data.items()
    }
    (fit_rows, y_fit), (val_rows, y_val) = teacher_partitions(data["train"], scores)
    x_fit, x_val = inputs["train"][fit_rows], inputs["train"][val_rows]
    reports = []
    best = None
    with threadpool_limits(limits=jobs):
        for name in students:
            print(f"Student {name}: {len(x_fit)} fit, {len(x_val)} validation", flush=True)
            student = make_student(name, 42 + STUDENTS.index(name), jobs)
            student.fit(x_fit, y_fit)
            predictions = predict_student(student, name, x_val)
            mae = float(mean_absolute_error(y_val, predictions))
            r2 = float(r2_score(y_val, predictions))
            reports.append({"name": name, "validation_mae": mae, "validation_r2": r2})
            ranking = (mae, -r2)
            if best is None or ranking < best[0]:
                best = ranking, name, student
        _, selected, student = best
        with (output / "student.pkl").open("xb") as stream:
            pickle.dump({"model": student, "name": selected}, stream)
        state_features = {part: predict_student(student, selected, inputs[part]) for part in PARTITIONS}
        results = {}
        for offset, task in enumerate(TASKS):
            rows = {p: task_labels(task, data[p]["types"], data[p]["nodes"]) for p in PARTITIONS}
            train_rows, y_train = rows["train"]
            test_rows, y_test = rows["test"]
            model = diagnostic_mlp(state_features["train"][train_rows], y_train, 42 + offset, epochs)
            predictions = model.predict(state_features["test"][test_rows])
            average = "binary" if task == "fault_diagnosis" else "macro"
            options = {"average": average, "zero_division": 0}
            results[task] = {
                "train_samples": len(train_rows), "test_samples": len(test_rows),
                "precision": float(precision_score(y_test, predictions, **options)),
                "recall": float(recall_score(y_test, predictions, **options)),
                "f1": float(f1_score(y_test, predictions, **options)),
            }
            with (output / f"{task}.pkl").open("xb") as stream:
                pickle.dump(model, stream)
    result = {"modality": modality, "selected_student": selected, "student_selection": reports,
              "tasks": results}
    with (output / "results.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result
