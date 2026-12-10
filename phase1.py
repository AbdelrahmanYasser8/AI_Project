"""
Phase 1 - Student Dropout and Academic Success Prediction
Part 1: Exploratory Data Analysis (EDA) and sanity checks.
Part 2: Preprocessing: split, clean, add features, encode and scale.

    py phase1.py                    # print both reports and save everything to outputs/
    py phase1.py --data "path/to/Data"

Part 1 only inspects the data. Part 2 (preprocess) splits train.csv into 70% train,
15% validation and 15% test, learns every cleaning rule from the 70% part only, and
applies the same rules to the other parts and to test.csv. It saves two versions of the
prepared data: the label version (*_ready.csv) for the Decision Tree and the Genetic
Algorithm, and the one-hot version (*_onehot.csv) for KNN and the MLP. Both return plain numbers
and tables, so the same results feed this console report and the Student Analysis app
(app/). The choices behind every step are listed in app/DECISIONS.md.
"""

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "original files" / "Data"
OUT = HERE / "outputs"

# ---------------------------------------------------------------------------
# Preprocessing choices. Change a value here and run again. Reasons: app/DECISIONS.md.
# ---------------------------------------------------------------------------
RANDOM_STATE = 42           # same split every run; Phase 2 reuses it            (D10)
OUTLIERS = "keep"           # "keep" or "cap" (at the IQR limits)                (O2)
ENCODING = "label"          # version the report and the app describe: "label" or "onehot". Both are saved (O3)
RARE_CODE_COUNT = 10        # one-hot: codes seen fewer times in the train part share one "other" (O3)
SCALING = "standard"        # "standard" or "minmax"                             (O4)
ADD_FEATURES = True         # 17 features made from the semester results and the fees (O5)

TARGET = "Target"
CLASSES = ["Graduate", "Dropout", "Enrolled"]
CLASS_MEANING = {
    "Graduate": "Completed the degree",
    "Dropout": "Left without completing",
    "Enrolled": "Still studying after the normal duration",
}

# ---------------------------------------------------------------------------
# Column groups, from the column dictionary in the project description.
# ---------------------------------------------------------------------------
NOMINAL = [
    "Marital status", "Application mode", "Course", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
BINARY = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder",
    "International",
]
SEMESTER_MEASURES = ["credited", "enrolled", "evaluations", "approved",
                     "grade", "without evaluations"]
SEM_COLS = {s: [f"Curricular units {s} sem ({m})" for m in SEMESTER_MEASURES]
            for s in ("1st", "2nd")}
COUNT_COLS = [c for s in SEM_COLS.values() for c in s if "(grade)" not in c]
SEM_GRADE_COLS = [f"Curricular units {s} sem (grade)" for s in ("1st", "2nd")]
MACRO = ["Unemployment rate", "Inflation rate", "GDP"]
CONTINUOUS = (["Previous qualification (grade)", "Admission grade",
               "Age at enrollment", "Application order"]
              + COUNT_COLS + SEM_GRADE_COLS + MACRO)


def group_of(col):
    if col in NOMINAL:
        return "code"
    if col in BINARY:
        return "binary"
    return "number"


# ---------------------------------------------------------------------------
# Valid ranges used to find garbage (impossible) values. Reasons: app/DECISIONS.md D1.
# Values inside these ranges but far from the rest are outliers, not garbage.
# ---------------------------------------------------------------------------
VALID_RANGES = {
    "Previous qualification (grade)": (0, 200),
    "Admission grade": (0, 200),
    "Age at enrollment": (15, 80),
    "Application order": (0, 9),
    "Marital status": (1, 6),
    **{c: (0, 20) for c in SEM_GRADE_COLS},
    **{c: (0, 99) for c in COUNT_COLS},
    **{c: (0, 1) for c in BINARY},
}

# Some impossible grades are a real grade with the decimal point moved (1441 instead of 144.1).
# A grade above its valid maximum is divided by 10 when the result lies between the pass mark and
# the top of the scale: 9.5-20, or 95-200 for the entrance grades. The limits are fixed, so nothing
# is learned from any row. Reasons: app/DECISIONS.md D2.
REPAIR_LIMITS = {
    "Previous qualification (grade)": (95, 200),
    "Admission grade": (95, 200),
    **{c: (9.5, 20) for c in SEM_GRADE_COLS},
}


# ---------------------------------------------------------------------------
# Loading and helpers
# ---------------------------------------------------------------------------
def load(data_dir=DEFAULT_DATA):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    raw_names = list(train.columns)
    # One header ends in a hidden tab ("Daytime/evening attendance\t").
    train.columns = train.columns.str.strip()
    test.columns = test.columns.str.strip()
    fixed = [n for n in raw_names if n != n.strip()]
    return train, test, fixed


def garbage_mask(df):
    """True where a value is outside its valid range (nulls are not garbage)."""
    mask = pd.DataFrame(False, index=df.index, columns=list(VALID_RANGES))
    for col, (lo, hi) in VALID_RANGES.items():
        mask[col] = (df[col] < lo) | (df[col] > hi)
    return mask


def repair_mask(df):
    """True where a garbage grade is a plausible grade times 10."""
    mask = pd.DataFrame(False, index=df.index, columns=list(VALID_RANGES))
    for col, (lo, hi) in REPAIR_LIMITS.items():
        mask[col] = (df[col] > VALID_RANGES[col][1]) & (df[col] / 10).between(lo, hi)
    return mask


def valid_only(df):
    """Copy of df with the x10 grades repaired and all other garbage set to NaN."""
    out = df.copy()
    fix = repair_mask(df)
    for col in REPAIR_LIMITS:
        out[col] = out[col].where(~fix[col], out[col] / 10)
    mask = garbage_mask(out)
    for col in VALID_RANGES:
        out.loc[mask[col], col] = np.nan
    return out


def features(df):
    return [c for c in df.columns if c not in ("id", TARGET)]


# ---------------------------------------------------------------------------
# Checks. Each returns a dict of plain values and DataFrames.
# ---------------------------------------------------------------------------
def check_overview(train, test, fixed):
    float_codes = [c for c in NOMINAL + BINARY if train[c].dtype == float]
    return {
        "train_rows": len(train), "train_cols": train.shape[1],
        "test_rows": len(test), "test_cols": test.shape[1],
        "n_features": len(features(train)),
        "only_in_train": sorted(set(train.columns) - set(test.columns)),
        "fixed_names": fixed,
        "groups": {"code": len(NOMINAL), "binary": len(BINARY), "number": len(CONTINUOUS)},
        "float_codes": float_codes,
    }


def fill_plan(col):
    if col == "Unemployment rate":
        return "Exact, from period"
    if col in SEM_GRADE_COLS:
        return "0 or median"
    if col in NOMINAL or col in BINARY:
        return "Most frequent"
    return "Median"


def check_missing(train, test):
    feats = features(test)
    table = pd.DataFrame({
        "column": feats,
        "group": [group_of(c) for c in feats],
        "train_nulls": train[feats].isna().sum().values,
        "train_pct": (train[feats].isna().mean() * 100).round(2).values,
        "test_nulls": test[feats].isna().sum().values,
        "test_pct": (test[feats].isna().mean() * 100).round(2).values,
    })
    table = table[(table.train_nulls > 0) | (table.test_nulls > 0)].copy()
    table["plan"] = table["column"].map(fill_plan)
    table = table.sort_values("train_nulls", ascending=False).reset_index(drop=True)

    any_null = train[feats].isna().any(axis=1)
    return {
        "table": table,
        "n_columns": len(table), "n_features": len(feats),
        "target_nulls": int(train[TARGET].isna().sum()),
        "rows_with_null": int(any_null.sum()),
        "rows_with_null_pct": round(any_null.mean() * 100, 1),
        "max_per_row": int(train[feats].isna().sum(axis=1).max()),
        "test_rows_with_null": int(test[feats].isna().any(axis=1).sum()),
        "by_class": (any_null.groupby(train[TARGET]).mean() * 100).round(1)
                    .reindex(CLASSES).to_dict(),
    }


def check_duplicates(train, test):
    feats = features(test)
    overlap = pd.merge(train[feats].dropna(), test[feats].dropna(), how="inner")
    return {
        "dup_ids": int(train["id"].duplicated().sum()),
        "dup_rows": int(train.drop(columns="id").duplicated().sum()),
        "dup_features": int(train[feats].duplicated().sum()),
        "train_test_overlap": len(overlap),
        "shared_ids": len(set(train["id"]) & set(test["id"])),
    }


def check_garbage(train, test):
    rows = []
    fix_a, fix_b = repair_mask(train), repair_mask(test)
    for col, (lo, hi) in VALID_RANGES.items():
        a, b = train[col], test[col]
        bad_a = a[(a < lo) | (a > hi)]
        bad_b = b[(b < lo) | (b > hi)]
        if len(bad_a) or len(bad_b):
            worst = sorted(bad_a.unique(), key=lambda v: -abs(v - (lo + hi) / 2))[:3]
            rows.append({
                "column": col, "lo": lo, "hi": hi,
                "train_below": int((bad_a < lo).sum()), "train_above": int((bad_a > hi).sum()),
                "train_total": len(bad_a), "test_total": len(bad_b),
                "train_x10": int(fix_a[col].sum()), "test_x10": int(fix_b[col].sum()),
                "worst": [float(v) for v in worst],
            })
    table = pd.DataFrame(rows).sort_values("train_total", ascending=False).reset_index(drop=True)
    bad_train = garbage_mask(train).any(axis=1)
    bad_test = garbage_mask(test).any(axis=1)
    return {
        "table": table,
        "train_rows": int(bad_train.sum()), "train_pct": round(bad_train.mean() * 100, 1),
        "test_rows": int(bad_test.sum()), "test_pct": round(bad_test.mean() * 100, 1),
        "n_columns": len(table),
        "total": int(table.train_total.sum() + table.test_total.sum()),
        "repaired": int(table.train_x10.sum() + table.test_x10.sum()),
    }


def check_consistency(train):
    ok = valid_only(train)
    rows = []
    for s in ("1st", "2nd"):
        p = f"Curricular units {s} sem"
        enrolled, approved = ok[f"{p} (enrolled)"], ok[f"{p} (approved)"]
        grade, evals = ok[f"{p} (grade)"], ok[f"{p} (evaluations)"]
        rows += [
            (f"{s} sem: approved > enrolled", int((approved > enrolled).sum())),
            (f"{s} sem: grade > 0 with 0 approved", int(((grade > 0) & (approved == 0)).sum())),
            (f"{s} sem: grade 0 with units approved", int(((grade == 0) & (approved > 0)).sum())),
            (f"{s} sem: approved with 0 evaluations", int(((approved > 0) & (evals == 0)).sum())),
        ]
    pt = ok["Nacionality"] == 1
    rows.append(("Portuguese but International = 1", int((pt & (ok["International"] == 1)).sum())))
    rows.append(("Foreign but International = 0", int((~pt & (ok["International"] == 0)).sum())))
    zero_enrolled = {s: int((ok[f"Curricular units {s} sem (enrolled)"] == 0).sum())
                     for s in ("1st", "2nd")}
    return {"rows": rows, "problems": sum(n for _, n in rows), "zero_enrolled": zero_enrolled}


OUTLIER_COLS = (["Previous qualification (grade)", "Admission grade", "Age at enrollment"]
                + COUNT_COLS + SEM_GRADE_COLS)


def outlier_note(col):
    if "(grade)" in col and "Curricular" in col:
        return "Real 0 grades"
    if "credited" in col or "without evaluations" in col:
        return "Usually 0"
    if col == "Age at enrollment":
        return "Mature students"
    if "Curricular" in col:
        return "Unusual load"
    return "High/low grades"


def check_outliers(train):
    clean = valid_only(train)
    rows = []
    for col in OUTLIER_COLS:
        s = clean[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((s < lo) | (s > hi)).sum())
        rows.append({"column": col, "q1": float(q1), "q3": float(q3),
                     "low_fence": round(float(lo), 2), "high_fence": round(float(hi), 2),
                     "outliers": n, "pct": round(n / len(s) * 100, 1),
                     "min": float(s.min()), "max": float(s.max()), "note": outlier_note(col)})
    table = pd.DataFrame(rows).sort_values("pct", ascending=False).reset_index(drop=True)
    return {
        "table": table,
        "zero_grade_pct": {c: round((clean[c] == 0).mean() * 100, 1) for c in SEM_GRADE_COLS},
        "older_than_34": int((clean["Age at enrollment"] > 34).sum()),
        "max_units": int(clean[[c for c in COUNT_COLS if "enrolled" in c]].max().max()),
    }


def check_classes(train):
    counts = train[TARGET].value_counts().reindex(CLASSES)
    share = (counts / counts.sum() * 100).round(1)
    table = pd.DataFrame({"class": CLASSES, "count": counts.values, "pct": share.values,
                          "meaning": [CLASS_MEANING[c] for c in CLASSES]})
    return {"table": table, "ratio": round(counts.max() / counts.min(), 2),
            "majority": counts.idxmax(), "baseline_acc": float(share.max()),
            "minority": counts.idxmin()}


def strength(f):
    return "STRONG" if f >= 300 else "MEDIUM" if f >= 50 else "WEAK"


def check_features(train):
    clean = valid_only(train)
    rows = []
    for col in CONTINUOUS + BINARY:
        sub = clean[[col, TARGET]].dropna()
        f, p = f_classif(sub[[col]], sub[TARGET])
        rows.append({"feature": col, "group": group_of(col), "f_score": round(float(f[0]), 1),
                     "p_value": float(p[0]), "strength": strength(float(f[0]))})
    ranking = pd.DataFrame(rows).sort_values("f_score", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))

    binary_share = {}
    for col in BINARY:
        tab = pd.crosstab(clean[col], clean[TARGET], normalize="index")[CLASSES] * 100
        binary_share[col] = {int(k): v.round(1).to_dict() for k, v in tab.iterrows()}

    corr = clean[CONTINUOUS].corr()
    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
             .stack().sort_values(key=abs, ascending=False))
    key = ["Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
           "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
           "Admission grade", "Age at enrollment"]
    return {
        "ranking": ranking,
        "class_means": clean.groupby(TARGET)[key].mean().reindex(CLASSES).round(2).T,
        "binary_share": binary_share,
        "top_pairs": [(a, b, round(float(v), 3)) for (a, b), v in pairs.head(10).items()],
    }


def check_train_test(train, test):
    a, b = valid_only(train), valid_only(test)
    rows = []
    for col in CONTINUOUS + BINARY:
        sd = a[col].std()
        shift = (b[col].mean() - a[col].mean()) / sd if sd else 0.0
        rows.append({"column": col, "kind": "number", "train": round(float(a[col].mean()), 3),
                     "test": round(float(b[col].mean()), 3), "shift_sd": round(float(shift), 3),
                     "new_codes": []})
    for col in NOMINAL:
        new = sorted(set(test[col].dropna()) - set(train[col].dropna()))
        rows.append({"column": col, "kind": "code", "train": int(train[col].nunique()),
                     "test": int(test[col].nunique()), "shift_sd": None,
                     "new_codes": [int(v) for v in new],
                     "new_rows": int(test[col].isin(new).sum())})
    table = pd.DataFrame(rows)

    both = pd.concat([train[MACRO], test[MACRO]]).dropna()
    combos = both.drop_duplicates().sort_values("GDP").reset_index(drop=True)
    exact = bool((both.groupby(["Inflation rate", "GDP"])["Unemployment rate"].nunique() == 1).all())
    num = table[table.kind == "number"]
    return {
        "table": table,
        "max_shift": float(num.shift_sd.abs().max()),
        "max_shift_col": num.loc[num.shift_sd.abs().idxmax(), "column"],
        "new_code_cols": int((table.kind.eq("code") & table.new_codes.map(len).gt(0)).sum()),
        "new_code_count": int(table.new_codes.map(len).sum()),
        "macro_combos": combos, "unemployment_exact": exact,
        "macro_unseen": {c: sorted(set(test[c].dropna()) - set(train[c].dropna())) for c in MACRO},
    }


def analyze(train, test, fixed):
    return {
        "overview": check_overview(train, test, fixed),
        "missing": check_missing(train, test),
        "duplicates": check_duplicates(train, test),
        "garbage": check_garbage(train, test),
        "consistency": check_consistency(train),
        "outliers": check_outliers(train),
        "classes": check_classes(train),
        "features": check_features(train),
        "train_test": check_train_test(train, test),
    }


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
SPLITS = ["train", "validation", "test"]        # the 70/15/15 parts of train.csv
KAGGLE = "test.csv"                             # the unlabelled competition file
# New features. The numbers are scaled like every other number; the flags are 0/1 and stay 0/1.
# Names, formulas and order are the same as in Phase 2/pipeline.py.
NEW_FEATURES = ["1st sem approval rate", "2nd sem approval rate", "Grade change 1st to 2nd sem",
                "Total units approved", "Total approval rate", "Units failed", "Mean grade", "Grade points",
                "Fees paid x approval rate", "Fees unpaid x approval rate", "Scholarship x approval rate",
                "Debtor x approval rate"]
FLAGS = ["Passed all 2nd sem units", "Passed no 2nd sem units", "Passed no units", "No units enrolled",
         "Fees paid and no debt"]
VERSIONS = ["label", "onehot"]
PERIOD = ["Inflation rate", "GDP"]


def split_data(train):
    """70/15/15 split with the same class shares in every part."""
    part, rest = train_test_split(train, train_size=0.70, stratify=train[TARGET],
                                  random_state=RANDOM_STATE)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest[TARGET],
                                 random_state=RANDOM_STATE)
    return {"train": part, "validation": val, "test": test}


def share(part, whole):
    """part / whole, between 0 and 1. A whole of 0 means nothing was passed: 0, not a division by
    zero. The upper limit is for rows whose enrolled count was filled with a median below their
    approved count."""
    return (part / whole.where(whole > 0)).fillna(0).clip(0, 1)


def add_features(df):
    out = df.copy()
    approved, enrolled = {}, {}
    for s in ("1st", "2nd"):
        p = f"Curricular units {s} sem"
        enrolled[s], approved[s] = df[f"{p} (enrolled)"], df[f"{p} (approved)"]
        out[f"{s} sem approval rate"] = share(approved[s], enrolled[s])
    all_approved, all_enrolled = approved["1st"] + approved["2nd"], enrolled["1st"] + enrolled["2nd"]
    grade_1, grade_2 = df[SEM_GRADE_COLS[0]], df[SEM_GRADE_COLS[1]]
    out["Grade change 1st to 2nd sem"] = grade_2 - grade_1
    out["Total units approved"] = all_approved
    out["Total approval rate"] = share(all_approved, all_enrolled)
    out["Units failed"] = (all_enrolled - all_approved).clip(lower=0)
    out["Mean grade"] = (grade_1 + grade_2) / 2
    out["Grade points"] = grade_1 * approved["1st"] + grade_2 * approved["2nd"]

    # A yes/no column times the approval rate: the rate counts only for the students with a yes.
    fees, debtor, scholarship = df["Tuition fees up to date"], df["Debtor"], df["Scholarship holder"]
    out["Fees paid x approval rate"] = fees * out["Total approval rate"]
    out["Fees unpaid x approval rate"] = (1 - fees) * out["Total approval rate"]
    out["Scholarship x approval rate"] = scholarship * out["Total approval rate"]
    out["Debtor x approval rate"] = debtor * out["Total approval rate"]

    out["Passed all 2nd sem units"] = ((approved["2nd"] >= enrolled["2nd"]) & (enrolled["2nd"] > 0)).astype(int)
    out["Passed no 2nd sem units"] = (approved["2nd"] == 0).astype(int)
    out["Passed no units"] = (all_approved == 0).astype(int)
    out["No units enrolled"] = (all_enrolled == 0).astype(int)
    out["Fees paid and no debt"] = ((fees == 1) & (debtor == 0)).astype(int)
    return out


class Preprocessor:
    """Learns every rule in fit() and only applies them in transform().

    clean()     -> readable table: gaps filled, features added, outliers treated
    transform() -> the same rows encoded and scaled, ready for the models

    There are two versions of the encoded rows. Numbers and yes/no columns are the same in both:
      label    each code column becomes one number (0, 1, 2 ...), then is scaled
      onehot   each code gets its own yes/no column; codes seen fewer than RARE_CODE_COUNT times
               in the train part, and codes never seen there, share one "other" column
    """

    def fit(self, df):
        self.fit_index = df.index
        x = valid_only(df[NOMINAL + BINARY + CONTINUOUS])
        self.medians = SimpleImputer(strategy="median").fit(x[CONTINUOUS])
        self.modes = SimpleImputer(strategy="most_frequent").fit(x[NOMINAL + BINARY])
        known = x[MACRO].dropna().drop_duplicates(PERIOD)
        self.unemployment = known.set_index(PERIOD)["Unemployment rate"]

        self.numbers = CONTINUOUS + (NEW_FEATURES if ADD_FEATURES else [])
        self.yes_no = BINARY + (FLAGS if ADD_FEATURES else [])
        self.caps = {}
        filled = self._fill(x)[0]
        if OUTLIERS == "cap":
            for col in [c for c in OUTLIER_COLS + ["Total units approved"] if c in filled]:
                q1, q3 = filled[col].quantile([0.25, 0.75])
                if q3 == q1:
                    continue        # almost always 0: capping would erase the whole column
                # 0 is a real value in the semester columns, so they have no lower limit.
                semester = "Curricular" in col or col in NEW_FEATURES
                low = -np.inf if semester else q1 - 1.5 * (q3 - q1)
                self.caps[col] = (low, q3 + 1.5 * (q3 - q1))
        ready = self._cap(filled)[0]

        codes = ready[NOMINAL].astype(int)
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(codes)
        counts = {c: codes[c].value_counts() for c in NOMINAL}
        self.kept = {c: sorted(counts[c][counts[c] >= RARE_CODE_COUNT].index) for c in NOMINAL}
        scaler = StandardScaler if SCALING == "standard" else MinMaxScaler
        self.scaler = scaler().fit(ready[self.numbers])
        self.code_scaler = scaler().fit(self._labels(ready))
        return self

    def _fill(self, x):
        """Fill every gap. Returns the filled table and how many gaps each method filled."""
        x = x.copy()
        gaps = x.isna()
        # Exact fills first: these values follow from other columns, so nothing is guessed.
        col = "Unemployment rate"
        period = pd.Series(self.unemployment.reindex(pd.MultiIndex.from_frame(x[PERIOD])).values,
                           index=x.index)
        x[col] = x[col].fillna(period)
        for s, grade in zip(("1st", "2nd"), SEM_GRADE_COLS):
            none_passed = x[f"Curricular units {s} sem (approved)"] == 0
            x.loc[x[grade].isna() & none_passed, grade] = 0.0
        left = x.isna()
        x[CONTINUOUS] = self.medians.transform(x[CONTINUOUS])
        x[NOMINAL + BINARY] = self.modes.transform(x[NOMINAL + BINARY])
        exact = gaps & ~left
        counts = {"period": int(exact[col].sum()),
                  "zero_grade": int(exact[SEM_GRADE_COLS].sum().sum()),
                  "median": int(left[CONTINUOUS].sum().sum()),
                  "mode": int(left[NOMINAL + BINARY].sum().sum())}
        return (add_features(x) if ADD_FEATURES else x), counts

    def _cap(self, x):
        x = x.copy()
        capped = 0
        for col, (low, high) in self.caps.items():
            capped += int(((x[col] < low) | (x[col] > high)).sum())
            x[col] = x[col].clip(low, high)
        return x, capped

    def clean(self, df):
        raw = df[NOMINAL + BINARY + CONTINUOUS]
        x, filled = self._fill(valid_only(raw))
        x, capped = self._cap(x)
        garbage, repaired = int(garbage_mask(raw).sum().sum()), int(repair_mask(raw).sum().sum())
        stats = {"rows": len(df), "empty": int(raw.isna().sum().sum()), "garbage": garbage,
                 "repaired": repaired, "emptied": garbage - repaired, **filled,
                 "filled": sum(filled.values()), "capped": capped}
        return x, stats

    def _labels(self, x):
        """Label encoding: every code becomes its position in the sorted train codes; unknown = -1."""
        return pd.DataFrame(self.encoder.transform(x[NOMINAL].astype(int)), columns=NOMINAL, index=x.index)

    def _one_hot(self, x):
        """One-hot encoding: one 0/1 column per kept code, and one "other" column per code column."""
        columns = {}
        for col in NOMINAL:
            codes = x[col].astype(int)
            for code in self.kept[col]:
                columns[f"{col} = {code}"] = (codes == code).astype(int)
            columns[f"{col} = other"] = (~codes.isin(self.kept[col])).astype(int)
        return pd.DataFrame(columns, index=x.index)

    def encode(self, clean, version=None):
        """Column order, as in Phase 2/pipeline.py:
        label: numbers, codes, yes/no.  onehot: numbers, yes/no, code columns."""
        numbers = pd.DataFrame(self.scaler.transform(clean[self.numbers]), columns=self.numbers,
                               index=clean.index)
        yes_no = clean[self.yes_no].astype(int)
        if (version or ENCODING) == "onehot":
            return pd.concat([numbers, yes_no, self._one_hot(clean)], axis=1)
        labels = self._labels(clean)
        codes = pd.DataFrame(self.code_scaler.transform(labels), columns=NOMINAL, index=clean.index)
        return pd.concat([numbers, codes, yes_no], axis=1)

    def transform(self, df, version=None):
        return self.encode(self.clean(df)[0], version)

    def rare_codes(self):
        """Train codes that share the "other" column in the one-hot version, per column."""
        return {c: len(known) - len(self.kept[c]) for c, known in zip(NOMINAL, self.encoder.categories_)}


def preprocess(train, test):
    """Split, clean, encode and scale. Returns the model-ready data and the numbers to report."""
    parts = split_data(train)
    prep = Preprocessor().fit(parts["train"])
    raw = {**parts, KAGGLE: test}
    clean, stats, versions = {}, {}, {v: {} for v in VERSIONS}
    for name, df in raw.items():
        clean[name], stats[name] = prep.clean(df)
        for v in VERSIONS:
            versions[v][name] = prep.encode(clean[name], v)
    X = versions[ENCODING]

    labels = LabelEncoder().fit(parts["train"][TARGET])
    y = {name: pd.Series(labels.transform(parts[name][TARGET]), index=parts[name].index, name=TARGET)
         for name in SPLITS}
    weights = compute_class_weight("balanced", classes=np.arange(len(labels.classes_)), y=y["train"])
    unseen = {name: int(sum((~clean[name][c].isin(clean["train"][c])).sum() for c in NOMINAL))
              for name in raw}
    out = {
        "raw": raw, "clean": clean, "X": X, "versions": versions, "y": y, "prep": prep, "stats": stats,
        "labels": {c: i for i, c in enumerate(labels.classes_)},
        "class_weights": dict(zip(labels.classes_, weights.round(3).tolist())),
        "class_share": pd.DataFrame({n: parts[n][TARGET].value_counts(normalize=True) * 100
                                     for n in SPLITS}).reindex(CLASSES),
        "n_before": len(features(train)), "n_after": X["train"].shape[1],
        "n_scaled": len(prep.numbers) + (len(NOMINAL) if ENCODING == "label" else 0),
        "n_code_columns": X["train"].shape[1] - len(prep.numbers) - len(prep.yes_no),
        "n_columns": {v: versions[v]["train"].shape[1] for v in VERSIONS},
        "n_onehot_columns": versions["onehot"]["train"].shape[1] - len(prep.numbers) - len(prep.yes_no),
        "rare": prep.rare_codes(), "unseen": unseen,
        "totals": {k: sum(s[k] for s in stats.values()) for k in stats["train"]},
    }
    out["checks"] = verify(out, train, test)
    return out


def fill_table(d):
    """Columns that were fixed (all four files together) and the value that filled their gaps."""
    raw = pd.concat(d["raw"].values(), ignore_index=True)
    bad, x10 = garbage_mask(raw).sum(), repair_mask(raw).sum()
    value = {**dict(zip(CONTINUOUS, d["prep"].medians.statistics_)),
             **dict(zip(NOMINAL + BINARY, d["prep"].modes.statistics_))}
    rows = []
    for col in NOMINAL + BINARY + CONTINUOUS:
        empty, garbage = int(raw[col].isna().sum()), int(bad.get(col, 0))
        if empty + garbage == 0:
            continue
        v = f"{round(float(value[col]), 1):g}"
        how = {"Exact, from period": "Exact, from period", "0 or median": f"0 or median {v}",
               "Median": f"Median {v}", "Most frequent": f"Most common: {v}"}[fill_plan(col)]
        repaired = int(x10.get(col, 0))
        rows.append({"column": col, "empty": empty, "garbage": garbage, "fixed": empty + garbage,
                     "repaired": repaired, "filled": empty + garbage - repaired, "filled_with": how})
    return pd.DataFrame(rows).sort_values("fixed", ascending=False).reset_index(drop=True)


def verify(d, train, test):
    """Stop with an error if the prepared data breaks a rule. Returns the checks that passed."""
    clean, prep = d["clean"], d["prep"]
    label, onehot = d["versions"]["label"], d["versions"]["onehot"]
    tables = [x for v in VERSIONS for x in d["versions"][v].values()]
    done = []

    def check(ok, name):
        assert ok, f"Preprocessing check failed: {name}"
        done.append(name)

    index = [set(d["raw"][s].index) for s in SPLITS]
    check(sum(map(len, index)) == len(train) and set.union(*index) == set(train.index),
          "every train.csv row is in exactly one split")
    check(all(np.isfinite(x.to_numpy(dtype=float)).all() for x in tables)
          and not any(c.isna().any().any() for c in clean.values()), "no empty values left")
    check(not any(garbage_mask(c).any().any() for c in clean.values()), "no value outside its valid range")
    for n, c in clean.items():
        raw, fix = d["raw"][n], repair_mask(d["raw"][n])
        for g in REPAIR_LIMITS:
            m, (low, high) = fix[g], prep.caps.get(g, (-np.inf, np.inf))
            assert np.allclose(c.loc[m, g], (raw.loc[m, g] / 10).clip(low, high)), f"{n}: {g} not repaired"
    check(all(s["empty"] + s["garbage"] == s["repaired"] + s["filled"] for s in d["stats"].values()),
          "grades ten times too big divided by 10, every other gap filled")
    check(not any(((c[g] > 0) & (c[a] == 0)).any() for c in clean.values() for g, a in
                  zip(SEM_GRADE_COLS, [f"Curricular units {s} sem (approved)" for s in ("1st", "2nd")])),
          "no grade above 0 with 0 units approved")
    check(all(((d["raw"][n][g] == 0) <= (c[g] == 0)).all() for n, c in clean.items() for g in SEM_GRADE_COLS),
          "real 0 grades unchanged")
    check(all(list(x.columns) == list(X["train"].columns) and X["train"].columns.is_unique
              and not {"id", TARGET} & set(X["train"].columns) for X in d["versions"].values() for x in X.values()),
          "same columns in every split, without id and Target")
    check(all(len(X[n]) == len(d["raw"][n]) and X[n].index.equals(d["raw"][n].index)
              for X in d["versions"].values() for n in X) and len(label[KAGGLE]) == len(test) == 885,
          "no row lost or moved (test.csv still has 885)")

    if ADD_FEATURES:
        rates = [c for c in NEW_FEATURES if "approval rate" in c]
        check(all(c[rates].stack().between(0, 1).all() and (c["Units failed"] >= 0).all()
                  and c[FLAGS].isin([0, 1]).all().all() for c in clean.values()),
              "approval rates between 0 and 1, flags 0 or 1")
        check(all((c["Passed no units"] <= c["Passed no 2nd sem units"]).all()
                  and (c["No units enrolled"] <= 1 - c["Passed all 2nd sem units"]).all()
                  and (c["Fees paid x approval rate"] + c["Fees unpaid x approval rate"]
                       - c["Total approval rate"]).abs().max() < 1e-9 for c in clean.values()),
              "new features agree with each other")

    # The two versions hold the same students: only the 9 code columns differ.
    same, own = prep.numbers + prep.yes_no, [c for c in onehot["train"].columns if " = " in c]
    check(all(onehot[n][same].equals(label[n][same]) for n in label)
          and len(same) + len(NOMINAL) == label["train"].shape[1]
          and len(same) + len(own) == onehot["train"].shape[1],
          "numbers and yes/no columns are the same in the label and the one-hot version")
    check(all(x[own].isin([0, 1]).all().all()
              and all((x[[c for c in own if c.startswith(col + " = ")]].sum(axis=1) == 1).all() for col in NOMINAL)
              for x in onehot.values()),
          "one-hot: every student has exactly one 1 for each code column")
    counts = {col: clean["train"][col].astype(int).value_counts() for col in NOMINAL}
    check(all(f"{col} = other" in own and all((f"{col} = {k}" in own) == (v >= RARE_CODE_COUNT)
                                               for k, v in counts[col].items()) for col in NOMINAL)
          and all(onehot["train"][c].sum() >= RARE_CODE_COUNT for c in own if not c.endswith("= other")),
          f"one-hot: codes seen fewer than {RARE_CODE_COUNT} times in the train part share the 'other' column")

    # Learned from the training split only: the fitted rows are exactly that split, and a row
    # transformed on its own gives the same result, so nothing is learned while transforming.
    check(set(prep.fit_index) == index[0] and not index[0] & (index[1] | index[2])
          and np.all(prep.scaler.n_samples_seen_ == len(label["train"]))
          and np.all(prep.code_scaler.n_samples_seen_ == len(label["train"])),
          "rules learned from the training split only")
    check(all(np.allclose(prep.transform(d["raw"][n].iloc[[0]], v), X[n].iloc[[0]])
              for v, X in d["versions"].items() for n in X),
          "a student gets the same result alone or in a group")
    return done


FILES = {"train": "train_ready.csv", "validation": "validation_ready.csv", "test": "test_ready.csv",
         KAGGLE: "kaggle_ready.csv"}
ONEHOT_FILES = {name: file.replace("_ready", "_onehot") for name, file in FILES.items()}
VERSION_FILES = {"label": FILES, "onehot": ONEHOT_FILES}


def save_splits(d, folder=OUT):
    """Model-ready tables, in both versions. Target is the last column (a number); the Kaggle files
    have none and keep the row order of test.csv, so its ids can be put back for the submission."""
    for version, files in VERSION_FILES.items():
        for name, file in files.items():
            table = d["versions"][version][name]
            if name in d["y"]:
                table = table.assign(**{TARGET: d["y"][name]})
            table.round(6).to_csv(folder / file, index=False)
    d["checks"].append(verify_files(d, folder))


def verify_files(d, folder=OUT):
    """Read the eight saved files again and compare them with the prepared data."""
    for version, files in VERSION_FILES.items():
        for name, file in files.items():
            saved, X = pd.read_csv(folder / file), d["versions"][version][name]
            columns = list(X.columns) + ([TARGET] if name in d["y"] else [])
            assert list(saved.columns) == columns, f"{file}: wrong columns"
            assert len(saved) == len(X) and not saved.isna().any().any(), f"{file}: wrong rows"
            assert np.allclose(saved[X.columns], X, atol=1e-6), f"{file}: wrong values"
            if name in d["y"]:
                assert (saved[TARGET].to_numpy() == d["y"][name].to_numpy()).all(), f"{file}: wrong Target"
    return (f"the {sum(map(len, VERSION_FILES.values()))} saved files hold the same columns, rows and values "
            f"(Target last)")


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
class Tee:
    """Print to the console and to a file at the same time."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def print_report(r):
    o = r["overview"]
    section("1. OVERVIEW")
    print(f"train.csv: {o['train_rows']} rows x {o['train_cols']} columns")
    print(f"test.csv : {o['test_rows']} rows x {o['test_cols']} columns")
    print(f"Features (without id and Target): {o['n_features']}  "
          f"(codes {o['groups']['code']}, binary {o['groups']['binary']}, "
          f"numbers {o['groups']['number']})")
    print(f"Header names with hidden tabs/spaces (stripped): {o['fixed_names']}")
    print(f"Code columns stored as float because of nulls: {o['float_codes']}")

    m = r["missing"]
    section("2. MISSING VALUES")
    print(m["table"].drop(columns="group").to_string(index=False))
    print(f"\nColumns with nulls: {m['n_columns']} of {m['n_features']}; Target nulls: {m['target_nulls']}")
    print(f"Train rows with a null: {m['rows_with_null']} ({m['rows_with_null_pct']}%), "
          f"most in one row: {m['max_per_row']}  -> fill, don't drop")
    print(f"Rows with a null, by class (%): {m['by_class']}")

    d = r["duplicates"]
    section("3. DUPLICATES")
    for k, v in d.items():
        print(f"  {k}: {v}")

    g = r["garbage"]
    section("4. GARBAGE VALUES (outside the valid range)")
    print(g["table"].to_string(index=False))
    print(f"\nTrain rows with a garbage value: {g['train_rows']} ({g['train_pct']}%); "
          f"test rows: {g['test_rows']} ({g['test_pct']}%)")
    print(f"  -> {g['repaired']} of the {g['total']} values (train + test) are a real grade x 10 and are divided by 10;"
          f"\n     the other {g['total'] - g['repaired']} become nulls and are filled (app/DECISIONS.md D2)")

    c = r["consistency"]
    section("5. CONSISTENCY CHECKS")
    for name, n in c["rows"]:
        print(f"  {name:<42} {n}")
    print(f"  Students with 0 units enrolled: {c['zero_enrolled']}")

    t = r["outliers"]
    section("6. OUTLIERS (inside the valid range, IQR rule)")
    print(t["table"].to_string(index=False))
    print(f"\n0 grades: {t['zero_grade_pct']} (real, app/DECISIONS.md D5)")

    k = r["classes"]
    section("7. TARGET AND CLASS IMBALANCE")
    print(k["table"].to_string(index=False))
    print(f"\nLargest / smallest class: {k['ratio']}; always '{k['majority']}' = {k['baseline_acc']}%")

    f = r["features"]
    section("8. FEATURES vs TARGET (ANOVA F-score)")
    print(f["ranking"].drop(columns="p_value").to_string(index=False))
    print("\nMean of key features per class:")
    print(f["class_means"].to_string())
    print("\nMost correlated pairs:")
    for a, b, v in f["top_pairs"]:
        print(f"  {v:+.3f}  {a}  <->  {b}")

    tt = r["train_test"]
    section("9. TRAIN vs TEST")
    print(tt["table"].drop(columns=["new_rows"], errors="ignore").to_string(index=False))
    print(f"\nLargest mean shift: {tt['max_shift']:.3f} SD ({tt['max_shift_col']})")
    print(f"Unemployment rate is exact from (Inflation, GDP): {tt['unemployment_exact']}")
    print(tt["macro_combos"].to_string(index=False))


def print_preprocessing(d):
    t = d["totals"]
    section("1. SPLIT (from train.csv, fixed random_state)")
    share = d["class_share"].round(1)
    for n in SPLITS:
        print(f"  {n:<11}{len(d['X'][n]):>5} rows   " +
              "  ".join(f"{c} {share.loc[c, n]}%" for c in CLASSES))
    print(f"  {KAGGLE:<11}{len(d['X'][KAGGLE]):>5} rows   no labels (Kaggle)")

    section("2. VALUES CLEANED")
    names = {"rows": "Rows", "empty": "Empty values found", "garbage": "Impossible values found",
             "repaired": "Repaired: grade / 10", "emptied": "Other impossible -> empty",
             "period": "Filled: unemployment, exact", "zero_grade": "Filled: grade 0, none passed",
             "median": "Filled: median", "mode": "Filled: most frequent",
             "filled": "Filled in total", "capped": "Outliers capped"}
    table = pd.DataFrame(d["stats"]).loc[list(names)].rename(index=names)
    table["all"] = table.sum(axis=1)
    print(table.to_string())
    print(f"\nEmpty or impossible before: {t['empty'] + t['garbage']}   after: 0")
    print(f"Outliers: {OUTLIERS}\n")
    print(fill_table(d).to_string(index=False))

    section("3. COLUMNS")
    print(f"  Features in the file      {d['n_before']}")
    prep = d["prep"]
    new_numbers, flags = len(prep.numbers) - len(CONTINUOUS), len(prep.yes_no) - len(BINARY)
    print(f"  New features              {new_numbers + flags} ({new_numbers} numbers, {flags} yes/no flags)")
    print(f"  Number columns            {len(prep.numbers)}")
    print(f"  Binary columns (0/1)      {len(prep.yes_no)}")
    print(f"  Code columns ({ENCODING})      {len(NOMINAL)} -> {d['n_code_columns']}")
    print(f"  Columns scaled ({SCALING}) {d['n_scaled']}")
    print(f"  Ready for the models      {d['n_after']}")
    print("\n  Two versions are saved. Numbers and yes/no columns are the same in both.")
    print(f"  Label version   (*_ready.csv)   {d['n_columns']['label']} features: each code column is one number. "
          "For the Decision Tree and the Genetic Algorithm.")
    print(f"  One-hot version (*_onehot.csv)  {d['n_columns']['onehot']} columns: each code gets its own yes/no column "
          f"({len(NOMINAL)} -> {d['n_onehot_columns']}). For KNN and the MLP.")
    print(f"  Train codes seen fewer than {RARE_CODE_COUNT} times, sharing one 'other' column: {d['rare']}")
    print(f"  Values with a code never seen in training (label: -1, one-hot: 'other'): {d['unseen']}")

    section("4. TARGET")
    print(f"  Labels: {d['labels']}")
    print(f"  Class weights for Phase 2 (nothing resampled): {d['class_weights']}")

    section("5. CHECKS")
    for name in d["checks"]:
        print(f"  PASS  {name}")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: EDA and preprocessing")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="folder with train.csv and test.csv")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 50)
    train, test, fixed = load(args.data)
    with contextlib.closing(Tee(OUT / "eda_report.txt")) as tee, contextlib.redirect_stdout(tee):
        print_report(analyze(train, test, fixed))
    print("\n\n" + "#" * 78 + "\nPREPROCESSING\n" + "#" * 78)
    data = preprocess(train, test)
    save_splits(data)
    with contextlib.closing(Tee(OUT / "preprocessing_report.txt")) as tee, contextlib.redirect_stdout(tee):
        print_preprocessing(data)
    print(f"\nReports and ready data saved to {OUT}")


if __name__ == "__main__":
    main()
