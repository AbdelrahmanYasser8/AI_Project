"""The app's eight Phase 1 screens, built from the results of phase1.py.

Each screen has a title, one sentence, one or more views (what the main area shows), the tables
behind its "Details" button and the questions behind its "Why?" button. A view is a list of blocks:

  status   one bar split into dropped out / still enrolled / graduated
  parts    one bar split into named parts
  list     rows with a name, a note and a short result
  bars     one horizontal bar per row
  columns  a column picker with the values before and after cleaning
"""
import re

import numpy as np
import pandas as pd

import phase1 as P

ORDER = ["Dropout", "Enrolled", "Graduate"]
KIND = {"number": "Number", "code": "Code", "binary": "Yes or no"}

# Plain names for the charts. The Details tables use the names in the files.
PLAIN = {
    "Previous qualification (grade)": "Previous school grade", "Age at enrollment": "Age",
    "Tuition fees up to date": "Fees paid", "Scholarship holder": "Scholarship", "Debtor": "In debt",
    "Nacionality": "Nationality", "Daytime/evening attendance": "Day or evening classes",
    "Displaced": "Lives away from home", "International": "International student",
}
MEASURE = {"credited": "credited subjects", "enrolled": "subjects taken", "evaluations": "exams",
           "approved": "subjects passed", "grade": "grade", "without evaluations": "subjects without exams"}
WORDS = {"Gender": ["Female", "Male"], "Daytime/evening attendance": ["Evening", "Day"]}


def plain(col):
    m = re.match(r"Curricular units (\d)\w\w sem \((.+)\)", col)
    return f"Semester {m[1]} {MEASURE[m[2]]}" if m else PLAIN.get(col, col)


def words(col):
    """What 0 and 1 mean in a yes/no column."""
    return WORDS.get(col, ["No", "Yes"])


def n(v):
    return f"{v:,.0f}"


def val(v):
    return f"{round(float(v), 2) + 0.0:g}".replace("-", "−")      # + 0.0 turns -0 into 0


def span(lo, hi):
    return f"{val(lo)}\u00a0to\u00a0{val(hi)}"          # no line break inside


def share(pct):
    """A share in words when it is close to a simple one."""
    for p, word in ((50, "Half of the"), (33.3, "One in three"), (25, "One in four")):
        if abs(pct - p) < 1.5:
            return word
    return f"{pct:.0f}% of the"


def table(name, cols, rows):
    """A Details tab. A column name that starts with # holds numbers."""
    return {"name": name, "cols": [{"name": c.lstrip("#"), "num": c[0] == "#"} for c in cols],
            "rows": [[str(x) for x in r] for r in rows]}


def status(name, target):
    c = target.value_counts().reindex(ORDER, fill_value=0)
    return {"type": "status", "name": name, "note": f"{n(c.sum())} students", "counts": c.tolist()}


def parts(name, note, segs):
    return {"type": "parts", "name": name, "note": note, "segs": [{"name": a, "n": b} for a, b in segs if b]}


def row(name, note, value):
    return {"name": name, "note": note, "value": value}


def view(blocks, name=None, title=None, text=None):
    """title and text replace the screen's own while this view is open."""
    return {"name": name, "title": title, "text": text, "blocks": blocks}


def read_why():
    """Questions and answers per screen, from the discussion section of DECISIONS.md."""
    text = (P.HERE / "app" / "DECISIONS.md").read_text(encoding="utf-8")
    text = text.split("## Questions we might get in the discussion", 1)[-1].split("\n---", 1)[0]
    out = {}
    for block in text.split("\n### ")[1:]:
        head, _, body = block.partition("\n")
        out[head.strip()] = [{"q": q, "a": a} for q, a in re.findall(r'^- \*\*(.+?)\*\*\s*"(.+)"', body, re.M)]
    return out


# --------------------------------------------------------------- screens ----
def students(S):
    R, train, test = S["R"], S["train"], S["test"]
    o, k = R["overview"], R["classes"]
    t = k["table"].set_index("class")
    g = o["groups"]
    both = pd.concat([S["valid"], S["valid_test"]])

    def holds(c):
        if c in P.BINARY:
            return "{} (0) or {} (1)".format(*words(c))
        return f"{both[c].nunique()} codes" if c in P.NOMINAL else span(both[c].min(), both[c].max())

    return {
        "title": f"{share(t.pct['Graduate'])} students graduated",
        "text": f"{t.pct['Dropout']:.0f}% dropped out and {t.pct['Enrolled']:.0f}% are still enrolled. "
                f"The largest group is {k['ratio']:.1f} times the smallest.",
        "views": [view([
            {**status("Final status in train.csv", train[P.TARGET]), "big": True},
            parts("What we know about each student", f"{o['n_features']} columns",
                  [("Numbers", g["number"]), ("Codes", g["code"]), ("Yes or no", g["binary"])]),
            parts("The two files", f"{n(len(train) + len(test))} students",
                  [("train.csv", len(train)), ("test.csv", len(test))]),
        ])],
        "details": [
            table("Columns", ["Column", "Type", "Real values"],
                  [(c, KIND[P.group_of(c)], holds(c)) for c in P.features(train)]),
            table("Final status", ["Status", "Meaning", "#Students", "#Share"],
                  [(c, P.CLASS_MEANING[c], n(t.loc[c, "count"]), f"{t.pct[c]}%") for c in ORDER]),
            table("Files", ["File", "#Students", "#Columns", "Final status"],
                  [("train.csv", n(o["train_rows"]), o["train_cols"], "Included"),
                   ("test.csv", n(o["test_rows"]), o["test_cols"], "Hidden, we predict it")]),
        ],
    }


def missing(S):
    m = S["R"]["missing"]
    t = m["table"]
    return {
        "title": f"{share(m['rows_with_null_pct'])} students had a missing value",
        "text": f"That is {n(m['rows_with_null'])} students in train.csv. Deleting them would lose too much data, "
                "so we filled the gaps.",
        "views": [view([{
            "type": "bars", "name": "Empty values in train.csv", "note": f"{m['n_columns']} of {m['n_features']} columns",
            "rows": [{"name": plain(r.column), "label": f"{r.train_nulls} ({r.train_pct:.1f}%)",
                      "segs": [["p1", r.train_nulls]]} for r in t.itertuples()]}])],
        "details": [table("Every column with gaps", ["Column", "#train.csv", "#%", "#test.csv", "#%", "Filled with"],
                          [(r.column, r.train_nulls, f"{r.train_pct:.1f}", r.test_nulls, f"{r.test_pct:.1f}", r.plan)
                           for r in t.itertuples()])],
    }


def impossible(S):
    g = S["R"]["garbage"]
    t = g["table"].assign(total=lambda d: d.train_total + d.test_total, x10=lambda d: d.train_x10 + d.test_x10)
    t = t.sort_values(["x10", "total"], ascending=False)
    fixed = []
    for file, df in (("train.csv", S["train"]), ("test.csv", S["test"])):
        mask = P.repair_mask(df)
        fixed += [(c, file, df.at[i, "id"], df.at[i, c]) for c in P.REPAIR_LIMITS for i in df.index[mask[c]]]
    fixed.sort(key=lambda r: (r[0], -r[3]))
    both = pd.concat([S["train"], S["test"]])

    def examples(c, lo, hi):
        bad = sorted(both[c][(both[c] < lo) | (both[c] > hi)])
        return ", ".join(dict.fromkeys(val(v) for v in (bad[0], bad[len(bad) // 2], bad[-1])))

    text = f"The {g['total'] - g['repaired']} that we can't correct were emptied and filled."
    if fixed:
        big = max((r[3] for r in fixed if r[3] % 10), default=fixed[0][3])      # 1441 rather than 1540
        text = (f"{g['repaired']} were grades ten times too big, like {big:g} instead of {big / 10:g}, "
                f"so we divided them by 10. The other {g['total'] - g['repaired']} were emptied and filled.")
    return {
        "title": f"{g['total']} values could not be true", "text": text,
        "views": [view([{
            "type": "bars", "name": "Impossible values in both files", "note": f"{g['n_columns']} columns",
            "key": [["p1", "Divided by 10"], ["p3", "Emptied and filled"]],
            "rows": [{"name": plain(r.column), "note": f"Should be {r.lo:g} to {r.hi:g}", "label": str(r.total),
                      "segs": [["p1", r.x10], ["p3", r.total - r.x10]]} for r in t.itertuples()]}])],
        "details": [
            table("Every affected column",
                  ["Column", "Valid", "#train.csv", "#test.csv", "#Divided by 10", "#Emptied", "Examples"],
                  [(r.column, span(r.lo, r.hi), r.train_total, r.test_total, r.x10, r.total - r.x10,
                    examples(r.column, r.lo, r.hi)) for r in t.itertuples()]),
            table("Repaired grades", ["Column", "File", "#Student id", "#In the file", "#Now"],
                  [(c, f, i, f"{v:g}", f"{v / 10:g}") for c, f, i, v in fixed]),
        ],
    }


RULES = {
    "approved > enrolled": "passed more subjects than taken",
    "grade > 0 with 0 approved": "has a grade but passed nothing",
    "grade 0 with units approved": "passed subjects but has grade 0",
    "approved with 0 evaluations": "passed subjects without any exam",
    "Portuguese but International = 1": "Portuguese, but marked international",
    "Foreign but International = 0": "Foreign, but not marked international",
}


def rule(name):
    sem, _, rest = name.partition(" sem: ")
    return f"Semester {sem[0]}: {RULES.get(rest, rest)}" if rest else RULES.get(name, name)


def other_checks(S):
    R = S["R"]
    d, c, o, tt = R["duplicates"], R["consistency"], R["outliers"], R["train_test"]
    t = tt["table"]
    codes, nums = t[t.kind == "code"], t[t.kind == "number"]
    repeated = d["dup_rows"] + d["train_test_overlap"]
    found = repeated + c["problems"]
    kept, alike = P.OUTLIERS == "keep", tt["max_shift"] < 0.1

    def count(v):
        return n(v) if v else "None"

    return {
        "title": "The other checks found no errors" if found == 0 else f"The other checks found {found} problems",
        "text": "Some students are unusual, but they are real, so we kept them." if kept else
                "Some students are unusual but real. We moved their values to the normal limits.",
        "views": [view([{"type": "list", "rows": [
            row("Repeated students", "Compared on every column except id", count(repeated)),
            row("Contradictions", f"{len(c['rows'])} rules, like passing more subjects than taken", count(c["problems"])),
            row("Unusual students", f"For example, {o['older_than_34']} were older than 34", "Kept" if kept else "Limited"),
            row("train.csv and test.csv", "Every average is close in both files" if alike else "Some averages differ",
                "Alike" if alike else "Different"),
            row("Codes only in test.csv", f"Rare ones, used {n(codes.new_rows.sum())} times", count(tt["new_code_count"])),
            row("Hidden tab in a column name", "Removed when the files are read",
                "Fixed" if R["overview"]["fixed_names"] else "None"),
        ]}])],
        "details": [
            table("Contradictions", ["Check", "#Found"], [(rule(a), b) for a, b in c["rows"]]
                  + [("Same student twice in train.csv", d["dup_rows"]),
                     ("Same student in both files", d["train_test_overlap"])]),
            table("Unusual values", ["Column", "Normal limits", "#Outside", "#%", "#Highest", "Reason"],
                  [(r.column, span(r.low_fence, r.high_fence), n(r.outliers), r.pct, val(r.max), r.note)
                   for r in o["table"].itertuples()]),
            table("Averages", ["Column", "#train.csv", "#test.csv", "#Difference (in standard deviations)"],
                  [(r.column, val(r.train), val(r.test), val(r.shift_sd)) for r in
                   nums.sort_values("shift_sd", key=abs, ascending=False).itertuples()]),
            table("Codes", ["Column", "#Codes in train.csv", "#Codes in test.csv", "Only in test.csv"],
                  [(r.column, n(r.train), n(r.test), ", ".join(map(str, r.new_codes)) or "None")
                   for r in codes.itertuples()]),
        ],
    }


def what_matters(S):
    v, f = S["valid"], S["R"]["features"]
    r, target = f["ranking"], v[P.TARGET]
    top = r.head(10)
    units = pd.cut(v["Curricular units 2nd sem (approved)"], [-1, 0, 2, 4, 6, 99], labels=False)

    def pct(mask, c):
        return f"{(target[mask] == c).mean() * 100:.0f}%"

    def two_bars(name, col, labels, first, outcome, title, text):
        """One bar per answer of a yes/no column; the text quotes the outcome's share in each."""
        groups = [(labels[0], v[col] == first), (labels[1], v[col] == 1 - first)]
        return view([status(a, target[m]) for a, m in groups], name, title,
                    text.format(*(pct(m, outcome) for _, m in groups)))

    return {
        "title": "Semester results matter most", "text": "",
        "views": [
            view([status(name, target[units == i]) for i, name in
                  enumerate(["Passed none", "Passed 1 or 2", "Passed 3 or 4", "Passed 5 or 6", "Passed 7 or more"])],
                 "Semester 2", "Students who pass nothing in semester 2 usually drop out",
                 f"{pct(units == 0, 'Dropout')} of them left without a degree. Of those who passed 5 or 6 subjects, "
                 f"it was {pct(units == 3, 'Dropout')}."),
            two_bars("Fees", "Tuition fees up to date", ["Not paid", "Paid"], 0, "Dropout",
                     "When fees aren't paid, most students drop out",
                     "{} of students with unpaid fees left without a degree. With fees paid, it was {}."),
            two_bars("Scholarship", "Scholarship holder", ["Scholarship", "No scholarship"], 1, "Graduate",
                     "Most students with a scholarship graduate",
                     "{} of them graduated. Without a scholarship, it was {}."),
            two_bars("Debt", "Debtor", ["In debt", "Not in debt"], 1, "Dropout", "Most students in debt drop out",
                     "{} of them left without a degree. Without debt, it was {}."),
            view([{"type": "bars", "name": "Score of each column", "note": f"Top {len(top)} of {len(r)}",
                   "rows": [{"name": plain(x.feature), "label": n(x.f_score), "segs": [["p1", x.f_score]]}
                            for x in top.itertuples()]}],
                 "Ranking", "Semester results matter most",
                 "A column scores high when its values differ a lot between students who drop out, stay and graduate."),
        ],
        "details": [
            table("Every column ranked", ["#Rank", "Column", "#F-score", "Strength"],
                  [(x.rank, x.feature, f"{x.f_score:,.1f}", x.strength.capitalize()) for x in r.itertuples()]),
            table("Averages", ["Column", *(f"#{c}" for c in ORDER)],
                  [(c, *(f"{x[k]:.2f}" for k in ORDER)) for c, x in f["class_means"].iterrows()]),
            table("Yes or no columns", ["Column", "Answer", *(f"#{c}" for c in ORDER)],
                  [(c, words(c)[k], *(f"{x[s]:.0f}%" for s in ORDER))
                   for c, by in f["binary_share"].items() for k, x in by.items()]),
            table("Linked columns", ["Column", "Moves together with", "#Correlation"],
                  [(a, b, f"{c:.2f}") for a, b, c in f["top_pairs"]]),
        ],
    }


def before_after(D, col):
    """Students per value (or range of values): kept as they were, and fixed (filled or divided by 10)."""
    raw = pd.concat([d[col] for d in D["raw"].values()], ignore_index=True)
    after = pd.concat([d[col] for d in D["clean"].values()], ignore_index=True)
    lo, hi = P.VALID_RANGES.get(col, (-np.inf, np.inf))
    good = raw.between(lo, hi)
    if col in P.NOMINAL or after.nunique() <= 12:
        # separate values: the most common ones, then everything else in one bar
        keys = list(after.value_counts().index[:12])
        rest = after.nunique() > len(keys)
        keys = keys if rest else sorted(keys)
        at = after.map({k: i for i, k in enumerate(keys)}).fillna(len(keys)).astype(int)
        names = [words(col)[int(k)] if col in P.BINARY else val(k) for k in keys] + ["Rest"] * rest
        ticks = [[(i + .5) / len(names), name] for i, name in enumerate(names)]
    else:
        a, b = after.min(), after.max()
        whole = bool((after[good] == after[good].round()).all()) and b - a <= 70
        edges = np.arange(a, b + 2) - .5 if whole else np.linspace(a, b, 41)
        at = pd.Series(np.clip(np.searchsorted(edges, after, side="right") - 1, 0, len(edges) - 2))
        names = [val(e + .5) if whole else f"{val(e)} to {val(f)}" for e, f in zip(edges, edges[1:])]
        step = next(s for s in (1, 2, 5, 10, 20, 50, 100) if (b - a) / s <= 10)
        ticks = [[(t - edges[0]) / (edges[-1] - edges[0]), val(t)]
                 for t in np.arange(np.ceil(a / step), np.floor(b / step) + 1) * step]

    def count(mask):
        return at[mask].value_counts().reindex(range(len(names)), fill_value=0).tolist()

    return {"name": plain(col), "names": names, "ticks": ticks, "kept": count(good), "fixed": count(~good),
            "empty": int(raw.isna().sum()), "bad": int((raw.notna() & ~good).sum())}


def cleaning(S):
    D = S["D"]
    t, fixed = D["totals"], P.fill_table(D)
    cols = list(fixed.column) + [c for c in P.features(S["train"]) if c not in set(fixed.column)]
    how = [("Most common value", "For codes and yes or no columns", t["mode"]),
           ("Middle value", "The median, for numbers such as age", t["median"]),
           ("Grade 0", "For students who passed no subjects", t["zero_grade"]),
           ("Known unemployment rate", "Looked up from inflation and GDP", t["period"]),
           ("Divided by 10", "For grades ten times too big", t["repaired"])]
    return {
        "title": "Every gap now has a sensible value",
        "text": f"In both files together, we filled {n(t['filled'])} empty or impossible values and repaired "
                f"{t['repaired']} grades.",
        "views": [
            view([{"type": "bars", "name": "Values fixed in each way", "note": f"{n(t['filled'] + t['repaired'])} values",
                   "rows": [{"name": a, "note": b, "label": n(c), "segs": [["p1", c]]} for a, b, c in how]}],
                 "How we fixed them"),
            view([{"type": "columns", "columns": [before_after(D, c) for c in cols]}], "Before and after"),
        ],
        "details": [
            table("Every fixed column", ["Column", "#Empty", "#Impossible", "#Divided by 10", "#Filled", "Filled with"],
                  [(r.column, r.empty, r.garbage, r.repaired, r.filled, r.filled_with) for r in fixed.itertuples()]),
            table("By file", ["Values", "#Train part", "#Validation part", "#Test part", "#test.csv", "#All"],
                  [(name, *(n(s[k]) for s in D["stats"].values()), n(t[k])) for name, k in
                   [("Empty", "empty"), ("Impossible", "garbage"), ("Divided by 10", "repaired"),
                    ("Filled: most common value", "mode"), ("Filled: middle value", "median"),
                    ("Filled: grade 0", "zero_grade"), ("Filled: known unemployment rate", "period"),
                    ("Filled in total", "filled")]]),
        ],
    }


HOW_NEW = {"1st sem approval rate": "Semester 1 subjects passed ÷ subjects taken",
           "2nd sem approval rate": "Semester 2 subjects passed ÷ subjects taken",
           "Grade change 1st to 2nd sem": "Semester 2 grade − semester 1 grade",
           "Total units approved": "Subjects passed in both semesters together",
           "Total approval rate": "Subjects passed ÷ subjects taken, both semesters together",
           "Units failed": "Subjects taken − subjects passed, both semesters together",
           "Mean grade": "Average of the two semester grades",
           "Grade points": "Grade × subjects passed, added over the two semesters",
           "Fees paid x approval rate": "Total approval rate if the fees are paid, else 0",
           "Fees unpaid x approval rate": "Total approval rate if the fees are not paid, else 0",
           "Scholarship x approval rate": "Total approval rate if the student has a scholarship, else 0",
           "Debtor x approval rate": "Total approval rate if the student is in debt, else 0",
           "Passed all 2nd sem units": "1 if the student took subjects in semester 2 and passed them all",
           "Passed no 2nd sem units": "1 if the student passed nothing in semester 2",
           "Passed no units": "1 if the student passed nothing in both semesters",
           "No units enrolled": "1 if the student took no subjects in both semesters",
           "Fees paid and no debt": "1 if the fees are paid and the student has no debt"}


def preparing(S):
    D = S["D"]
    prep, X, clean = D["prep"], D["X"]["train"], D["clean"]["train"]
    new = [f for f in P.NEW_FEATURES + P.FLAGS if f in prep.numbers + prep.yes_no]
    onehot, kept = D["versions"]["onehot"]["train"], prep.kept
    label = P.ENCODING == "label"
    codes = dict(zip(P.NOMINAL, prep.encoder.categories_))
    i = clean.index[0]                               # one student from the train part, as the example
    course, age = int(clean.at[i, "Course"]), clean.at[i, "Age at enrollment"]
    before, after = D["n_before"], D["n_after"]

    def done(c):
        if c in new:
            return "New", "Added, kept as 0 and 1" if c in P.FLAGS else "Added, then scaled"
        if c in P.BINARY:
            return "Yes or no", "Kept as 0 and 1"
        if c in prep.numbers:
            return "Number", "Scaled"
        return "Code", "Renumbered, then scaled" if label else "0 or 1 for one code"

    rows = [row("New features", "Made from the semester results and the fees", f"{len(new)} added")] if new else []
    renumbered = row("Codes renumbered", "Label encoding for the Decision Tree, for example one student's course", f"{course} → {list(codes['Course']).index(course)}")
    split_up = row("Codes split up", "One-hot encoding for KNN and the MLP, a yes/no column for each code",
                   f"{len(P.NOMINAL)} → {D['n_onehot_columns']}")
    rows += [renumbered, split_up] if label else [split_up, renumbered]
    rows += [row("Numbers put on one scale", f"{type(prep.scaler).__name__}, for example the same student's age",
                 f"{val(age)} → {val(X.at[i, 'Age at enrollment'])}"),
             row("Final status as a number", ", ".join(D["labels"]), ", ".join(map(str, D["labels"].values())))]
    return {
        "title": f"{before} columns became {after} features" if before != after else f"{after} features are ready",
        "text": "Models only read numbers, and a column with big numbers can drown out the others. "
                "So we put them on one scale, and we save the codes in two versions.",
        "views": [view([
            parts("Ready for the models", f"{after} features",
                  [("Numbers", len(P.CONTINUOUS)), ("Codes", D["n_code_columns"]),
                   ("Yes or no", len(P.BINARY)), ("New", len(new))]),
            {"type": "list", "rows": rows}])],
        "details": ([table("New features", ["Feature", "How it is calculated"], [(f, HOW_NEW[f]) for f in new])] if new else []) + [
            table("All features", ["Feature", "Type", "What we did"], [(c, *done(c)) for c in X.columns]),
            table("Code numbers", ["Column", "#Code in the file", "#New number"],
                  [(c, int(k), j) for c, ks in codes.items() for j, k in enumerate(ks)]),
            table("One-hot version", ["Column", "#Codes", "#Own yes/no column", "#Rare codes sharing \"other\"",
                                      "#Columns"],
                  [(c, len(k), len(kept[c]), D["rare"][c], len(kept[c]) + 1) for c, k in codes.items()]
                  + [("All 9 code columns", sum(map(len, codes.values())), sum(map(len, kept.values())),
                      sum(D["rare"].values()), D["n_onehot_columns"]),
                     ("Numbers and yes/no columns, the same as in the label version", "", "", "",
                      onehot.shape[1] - D["n_onehot_columns"]),
                     ("One-hot version in total", "", "", "", onehot.shape[1])]),
            table("Scaling", ["Feature", "#Average before", "#Spread before", "#Average after", "#Spread after"],
                  [(c, val(clean[c].mean()), val(clean[c].std(ddof=0)), val(X[c].mean()), val(X[c].std(ddof=0)))
                   for c in prep.numbers]),
        ],
    }


def ready(S):
    D = S["D"]
    total, sh = sum(len(D["y"][s]) for s in P.SPLITS), D["class_share"]
    use = {"train": "The models learn from it", "validation": "Compare models and settings", "test": "The final score"}
    return {
        "title": "The data is ready for the models",
        "text": "We split train.csv into three parts and learned every rule from the first part only. "
                f"All {len(D['checks'])} final checks passed.",
        "views": [view([status(f"{s.capitalize()}, {len(D['y'][s]) / total * 100:.0f}%", D["raw"][s][P.TARGET])
                        for s in P.SPLITS])],
        "details": [
            table("Final checks", ["Check", "Result"], [(c[0].upper() + c[1:], "Passed") for c in D["checks"]]),
            table("The three parts", ["Part", "Used for", "#Students", *(f"#{c}" for c in ORDER)],
                  [(s.capitalize(), use[s], n(len(D["y"][s])), *(f"{sh.loc[c, s]:.1f}%" for c in ORDER)) for s in P.SPLITS]),
            table("Class weights", ["Final status", "#Number", "#Weight for Phase 2"],
                  [(c, i, D["class_weights"][c]) for c, i in D["labels"].items()]),
            table("Files", ["File in outputs", "Holds", "Codes as", "#Rows", "#Features"],
                  [(f, "test.csv, prepared the same way" if s == P.KAGGLE else f"The {s} part",
                    "Numbers (label)" if v == "label" else "Yes/no columns (one-hot)",
                    n(len(D["versions"][v][s])), D["versions"][v][s].shape[1])
                   for v, files in P.VERSION_FILES.items() for s, f in files.items()]),
        ],
    }


# The names match the headings in the discussion section of DECISIONS.md.
SCREENS = {"Students": students, "Missing": missing, "Impossible": impossible, "Other checks": other_checks,
           "What matters": what_matters, "Cleaning": cleaning, "Preparing": preparing, "Ready": ready}


def build(S):
    why = read_why()
    return [{"nav": name, "phase": 1, "why": why.get(name, []), **make(S)} for name, make in SCREENS.items()]
