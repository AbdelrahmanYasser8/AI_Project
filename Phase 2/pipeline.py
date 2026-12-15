"""Student Dropout and Academic Success Prediction: the complete pipeline in one file.

    python pipeline.py                  (data in "original files/Data" or next to this file)
    python pipeline.py --data "folder"

It prepares the data (Phase 1), selects features for the Decision Tree with a Genetic Algorithm, tunes and
compares a Decision Tree, KNN and MLP (Phase 2), and predicts the Kaggle students. It writes the predictions
to submission.csv, next to this file.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
SEED = 42
CLASSES = ["Dropout", "Enrolled", "Graduate"]
GROUPS = ["train", "validation", "test"]

# ---------------------------------------------------------------------------
# Phase 1: preprocessing
# ---------------------------------------------------------------------------
CODES = ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
         "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
YES_NO = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
          "Tuition fees up to date", "Gender", "Scholarship holder", "International"]
COUNTS = [f"Curricular units {sem} sem ({name})" for sem in ["1st", "2nd"]
          for name in ["credited", "enrolled", "evaluations", "approved", "without evaluations"]]
SEM_GRADES = ["Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)"]
ENTRY_GRADES = ["Previous qualification (grade)", "Admission grade"]
NUMBERS = (ENTRY_GRADES + ["Age at enrollment", "Application order"] + COUNTS + SEM_GRADES
           + ["Unemployment rate", "Inflation rate", "GDP"])
NEW = ["1st sem approval rate", "2nd sem approval rate", "Grade change 1st to 2nd sem", "Total units approved",
       "Fees paid x approval rate", "Fees unpaid x approval rate", "Scholarship x approval rate",
       "Debtor x approval rate"]
TO_SCALE = NUMBERS + NEW
RARE = 10

VALID_RANGE = {"Age at enrollment": (15, 80), "Application order": (0, 9), "Marital status": (1, 6),
               **{c: (0, 200) for c in ENTRY_GRADES}, **{c: (0, 20) for c in SEM_GRADES},
               **{c: (0, 99) for c in COUNTS}, **{c: (0, 1) for c in YES_NO}}


def load(folder):
    train, test = pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv")
    train.columns, test.columns = train.columns.str.strip(), test.columns.str.strip()
    return train, test


def remove_garbage(df):
    """Empty every impossible value. fill_missing() fills the gaps."""
    df = df.copy()
    for col, (low, high) in VALID_RANGE.items():
        df[col] = df[col].mask((df[col] < low) | (df[col] > high))
    return df


def fill_missing(df, learned):
    df = df.copy()
    for sem in ["1st", "2nd"]:
        grade = f"Curricular units {sem} sem (grade)"
        passed_nothing = df[f"Curricular units {sem} sem (approved)"] == 0
        df.loc[passed_nothing & df[grade].isna(), grade] = 0
    df[NUMBERS] = df[NUMBERS].fillna(learned["medians"])
    df[CODES + YES_NO] = df[CODES + YES_NO].fillna(learned["most_frequent"])
    return df


def approval_rate(passed, taken):
    """passed / taken, between 0 and 1. A student who took no subjects gets 0, not a division by zero.
    The upper limit is for rows whose enrolled count was filled with a median below their approved count."""
    return (passed / taken.where(taken > 0)).fillna(0).clip(0, 1)


def add_features(df):
    df = df.copy()
    taken_1, taken_2 = df["Curricular units 1st sem (enrolled)"], df["Curricular units 2nd sem (enrolled)"]
    passed_1, passed_2 = df["Curricular units 1st sem (approved)"], df["Curricular units 2nd sem (approved)"]
    total_rate = approval_rate(passed_1 + passed_2, taken_1 + taken_2)

    df["1st sem approval rate"] = approval_rate(passed_1, taken_1)
    df["2nd sem approval rate"] = approval_rate(passed_2, taken_2)
    df["Grade change 1st to 2nd sem"] = df[SEM_GRADES[1]] - df[SEM_GRADES[0]]
    df["Total units approved"] = passed_1 + passed_2

    # A yes/no column times the approval rate: the rate counts only for the students with a yes.
    df["Fees paid x approval rate"] = df["Tuition fees up to date"] * total_rate
    df["Fees unpaid x approval rate"] = (1 - df["Tuition fees up to date"]) * total_rate
    df["Scholarship x approval rate"] = df["Scholarship holder"] * total_rate
    df["Debtor x approval rate"] = df["Debtor"] * total_rate
    return df


def prepare_groups(parts):
    """Clean, add features, encode and scale. Every rule is learned from parts["train"] only.

    Returns two versions of the same students:
      label    code columns as one number each (label encoding), for the Decision Tree and the Genetic Algorithm
      one-hot  code columns as 0/1 columns (one-hot encoding), for KNN and the MLP
    """
    clean = {name: remove_garbage(df[CODES + YES_NO + NUMBERS]) for name, df in parts.items()}

    base = clean["train"]
    learned = {"medians": base[NUMBERS].median(), "most_frequent": base[CODES + YES_NO].mode().iloc[0]}
    clean = {name: add_features(fill_missing(df, learned)) for name, df in clean.items()}

    # Codes that are rare or unknown in the train group share one column in the one-hot version.
    codes = {name: df[CODES].astype(int) for name, df in clean.items()}
    label_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(codes["train"])
    onehot_encoder = OneHotEncoder(min_frequency=RARE, handle_unknown="infrequent_if_exist",
                                   sparse_output=False).fit(codes["train"])
    number_scaler = StandardScaler().fit(clean["train"][TO_SCALE])
    code_scaler = StandardScaler().fit(label_encoder.transform(codes["train"]))

    X = {"label": {}, "one-hot": {}}
    for name, df in clean.items():
        numbers = pd.DataFrame(number_scaler.transform(df[TO_SCALE]), columns=TO_SCALE)
        labels = pd.DataFrame(code_scaler.transform(label_encoder.transform(codes[name])), columns=CODES)
        onehot = pd.DataFrame(onehot_encoder.transform(codes[name]),
                              columns=onehot_encoder.get_feature_names_out()).astype(int)
        yes_no = df[YES_NO].astype(int).reset_index(drop=True)
        # 6 decimals, as in the files the notebook reads, so both give the same results.
        X["label"][name] = pd.concat([numbers, labels, yes_no], axis=1).round(6)
        X["one-hot"][name] = pd.concat([numbers, yes_no, onehot], axis=1).round(6)
    assert not any(df.isna().any().any() for version in X.values() for df in version.values())
    return X


def prepare(train, test):
    """Split 70/15/15, then prepare every group with rules learned from the train group."""
    first, rest = train_test_split(train, train_size=0.70, stratify=train["Target"], random_state=SEED)
    second, third = train_test_split(rest, test_size=0.50, stratify=rest["Target"], random_state=SEED)
    parts = {"train": first, "validation": second, "test": third, "kaggle": test}
    X = prepare_groups(parts)
    labels = LabelEncoder().fit(CLASSES)
    y = {name: pd.Series(labels.transform(parts[name]["Target"])) for name in GROUPS}
    return X, y


# ---------------------------------------------------------------------------
# Phase 2: feature selection
# ---------------------------------------------------------------------------
POPULATION, GENERATIONS, PARENT_PICKS, ELITE = 100, 30, 3, 2


def select_features(X, y):
    """Genetic Algorithm. Fitness = Decision Tree accuracy on the validation group; ties go to fewer features."""
    features = np.array(X["train"].columns)
    size = len(features)
    rng = np.random.default_rng(SEED)
    known = {}

    def fitness(genes):
        key = genes.tobytes()
        if key not in known:
            if not genes.any():
                known[key] = (0.0, 0)
            else:
                tree = DecisionTreeClassifier(max_depth=5, random_state=SEED)
                tree.fit(X["train"].loc[:, genes], y["train"])
                known[key] = (tree.score(X["validation"].loc[:, genes], y["validation"]), -int(genes.sum()))
        return known[key]

    def pick_parent(ranked):
        return ranked[rng.choice(POPULATION, PARENT_PICKS, replace=False).min()]

    def make_child(mother, father):
        child = np.where(rng.random(size) < 0.5, mother, father)
        mutate = rng.random(size) < 1 / size
        return child ^ mutate

    population = [rng.random(size) < 0.5 for _ in range(POPULATION)]
    for generation in range(GENERATIONS + 1):
        ranked = sorted(population, key=fitness, reverse=True)
        if generation < GENERATIONS:
            children = [make_child(pick_parent(ranked), pick_parent(ranked)) for _ in range(POPULATION - ELITE)]
            population = ranked[:ELITE] + children
    return list(features[ranked[0]]), fitness(ranked[0])[0]


# ---------------------------------------------------------------------------
# Phase 2: tuning
# ---------------------------------------------------------------------------
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def searches():
    return {
        "Decision Tree": GridSearchCV(
            DecisionTreeClassifier(random_state=SEED),
            {"criterion": ["gini", "entropy"],
             "max_depth": [3, 4, 5, 6, 7, 8, 10, None],
             "min_samples_leaf": [1, 5, 10, 20, 40]},
            cv=FOLDS, n_jobs=-1),
        "KNN": GridSearchCV(
            KNeighborsClassifier(),
            {"n_neighbors": list(range(1, 62, 4)),
             "weights": ["uniform", "distance"],
             "metric": ["euclidean", "manhattan"]},
            cv=FOLDS, n_jobs=-1),
        "MLP": RandomizedSearchCV(
            MLPClassifier(max_iter=3000, random_state=SEED),
            {"hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32)],
             "activation": ["relu", "tanh"],
             "alpha": [0.1, 0.3, 1, 2, 3],
             "learning_rate_init": [0.001, 0.003, 0.01]},
            n_iter=30, cv=FOLDS, n_jobs=-1, random_state=SEED),
    }


def tune(X, y):
    models, results = {}, {}
    for name, search in searches().items():
        default = cross_val_score(search.estimator, X[name]["train"], y["train"], cv=FOLDS).mean()
        search.fit(X[name]["train"], y["train"])
        models[name] = search.best_estimator_
        results[name] = {"default": default, "tuned": search.best_score_, "best": search.best_params_}
    return models, results


# ---------------------------------------------------------------------------
# Phase 2: evaluation and Kaggle
# ---------------------------------------------------------------------------
def evaluate(models, results, X, y):
    for name, model in models.items():
        results[name]["validation"] = model.score(X[name]["validation"], y["validation"])
        results[name]["test"] = model.score(X[name]["test"], y["test"])


def predict_kaggle(models, results, X, y, ids):
    """The model with the best cross-validation accuracy, trained again on all labelled students."""
    chosen = max(results, key=lambda name: results[name]["tuned"])
    data = X[chosen]
    model = clone(models[chosen]).fit(pd.concat([data[g] for g in GROUPS]), pd.concat([y[g] for g in GROUPS]))
    table = pd.DataFrame({"id": ids, "Target": np.array(CLASSES)[model.predict(data["kaggle"])]})
    assert len(table) == len(data["kaggle"]) and table["id"].is_unique and table["Target"].isin(CLASSES).all()
    return chosen, table


def main():
    parser = argparse.ArgumentParser(description="Complete pipeline")
    default = HERE if (HERE / "train.csv").exists() else HERE.parent / "original files" / "Data"
    parser.add_argument("--data", type=Path, default=default, help="folder with train.csv and test.csv")
    train, test = load(parser.parse_args().data)

    print("1. Preparing the data")
    X, y = prepare(train, test)
    for group in GROUPS:
        print(f"   {group:<11}{len(y[group]):>5} students")

    print("2. Selecting features for the Decision Tree with a Genetic Algorithm")
    selected, accuracy = select_features(X["label"], y)
    print(f"   {len(selected)} of {X['label']['train'].shape[1]} chosen, validation accuracy {accuracy:.1%}: "
          f"{', '.join(selected)}")
    chosen_features = {name: table[selected] for name, table in X["label"].items()}
    X = {"Decision Tree": chosen_features, "KNN": X["one-hot"], "MLP": X["one-hot"]}
    print(f"   KNN and MLP use all {X['KNN']['train'].shape[1]} columns of the one-hot version")

    print("3. Training and tuning the models")
    models, results = tune(X, y)
    for name, r in results.items():
        print(f"   {name:<14}{r['default']:.1%} -> {r['tuned']:.1%}   {r['best']}")

    print("4. Accuracy of the tuned models")
    evaluate(models, results, X, y)
    for name, r in results.items():
        print(f"   {name:<14}validation {r['validation']:.1%}   test {r['test']:.1%}")
    winner = max(results, key=lambda name: results[name]["test"])
    print(f"   Best on the test group: {winner}")

    print("5. Predicting the Kaggle students")
    chosen, submission = predict_kaggle(models, results, X, y, test["id"])
    submission.to_csv(HERE / "submission.csv", index=False)
    print(f"   {chosen}, {len(submission)} predictions saved to submission.csv")


if __name__ == "__main__":
    main()
