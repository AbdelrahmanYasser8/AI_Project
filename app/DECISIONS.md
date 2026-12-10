# Judgment calls: Academic Success Prediction

**New to the project? Read `DISCUSSION.md` in the main project folder first.** It explains everything in simple words. This file is the detailed technical record.

This file lists every choice the project description leaves open: what was picked and why.
Each entry has a status:
- **Decided:** in use in the code now.
- **Decided (Claude's default, team can change):** in use now, but the team hasn't confirmed it.
- **Open:** the team still has to choose.

Add a line whenever a new choice is made, so the report and the discussion can quote it.

Code references point to `phase1.py`. Entries starting with M (M1 and up) are Phase 2 choices; they are added with Phase 2.

**Changed on 2026-12-09:** O3 (encoding), O5 (new features) and P4, after measuring the models' accuracy for Phase 2.

---

## Phase 1: Data exploration (EDA)

### D1. Valid ranges used to detect garbage values (Decided, 2026-12-06)
The column dictionary says to "use the valid ranges" but gives no number for most columns. These limits were chosen (`VALID_RANGES`):

| Column(s) | Valid range | Why |
|---|---|---|
| Previous qualification (grade), Admission grade | 0 – 200 | Portuguese entrance grades use a 0–200 scale. The real values in the data sit between 95 and 190 |
| Curricular units 1st/2nd sem (grade) | 0 – 20 | Portuguese university grades use 0–20. **0 is real** (see D5) |
| Age at enrollment | 15 – 80 | A student can't enroll at 3, 5 or 999. Real ages run 17–79 |
| Unit counts (credited, enrolled, evaluations, approved, without evaluations) | 0 – 99 | Counts can't be negative. Real values stop around 50, then jump to 100+ (123, 158, 198), which isn't a possible number of subjects in one semester |
| Application order | 0 – 9 | Rank of the applicant's choice, from 0 (first) to 9 (last) |
| Marital status | 1 – 6 | The six codes in the dictionary |
| Binary columns | 0 or 1 | By definition |

**Side effect to be aware of:** with the 15–80 age cutoff, the train ages 82, 83, 84 and 85 count as garbage, along with the clearly impossible ones (5, 8, 999). If the team prefers a different cutoff, change one line in `VALID_RANGES`.

Result: 321 values are outside these ranges, in 9 columns. They sit in 234 rows of train.csv (6.6%) and 73 rows of test.csv.

### D2. Grades that are ten times too big are repaired; other garbage is treated as missing (Decided by the user, 2026-12-06)
**The pattern:** 77 of the 321 garbage values are a normal grade with the decimal point moved one place, such as 1441 instead of 144.1 or 116.67 instead of 11.667. They are divided by 10.

| Column | Garbage | Divided by 10 | Set to empty |
|---|---|---|---|
| Admission grade | 53 | 20 | 33 |
| Previous qualification (grade) | 53 | 16 | 37 |
| Curricular units 1st sem (grade) | 53 | 22 | 31 |
| Curricular units 2nd sem (grade) | 53 | 19 | 34 |
| Age and the unit counts | 109 | 0 | 109 |
| **Total (train.csv + test.csv)** | **321** | **77** | **244** |

**The rule** (`REPAIR_LIMITS`): the grade is above its valid maximum, and a tenth of it lies between the pass mark and the top of the scale. That is 95 to 200 for entrance grades and 9.5 to 20 for semester grades. These limits come from the grading scale, not from the data, so nothing is learned from the validation or test rows.

**Why we trust it:**
- There is a clear gap between the two kinds of garbage. The repaired entrance grades start at 950, and the next largest bad value is 447.9. The repaired semester grades start at 100, and the next largest is 59.66. Moving the limits a little would change nothing.
- After dividing, 69 of the 77 are exactly a grade that another student has.
- Every student with a repaired semester grade passed at least one unit that semester, which fits a passing grade.

**The other 244 values** follow no pattern: negative numbers, entrance grades from 205 to 448, semester grades from 21 to 60, impossible unit counts, and ages such as 5 or 999. A tenth of 205 is 20.5, which isn't a normal entrance grade. Their true value can't be recovered, so they are set to empty (NaN) and filled like the other missing values (see P2).

This replaces an earlier version of this entry, which said that no garbage value could be repaired.

### D3. Fill missing values; don't drop rows (Decided, 2026-12-06)
- 14 columns have nulls, each at 2–4%.
- 34.6% of train rows have at least one null, with at most 3 in a single row.
- Dropping those rows would throw away a third of the data, so every gap gets filled.

### D4. Hidden tab in a column name gets stripped (Decided, 2026-12-06)
The header `Daytime/evening attendance\t` ends in a tab. All column names are stripped of spaces and tabs on load, in both train and test.

### D5. A semester grade of 0 is a real value (Decided, 2026-12-06)
The project description says so, and the data agrees: in every row, grade = 0 exactly when 0 units were approved. About 16–18% of students have a 0 grade, and most of them are Dropouts. These values stay as they are. They are not treated as missing or as outliers to remove.

### D6. Extreme values inside the valid range are real students (Decided, 2026-12-06; they are kept, see O2)
- Ages up to 79: mature students.
- Up to 50 units in a semester.
- Non-zero credited units.

The IQR rule flags all of these, but none is impossible, so they are reported as outliers, not garbage.

### D7. Codes that appear only in test.csv aren't garbage (Decided, 2026-12-06)
Some codes appear in test.csv but never in train:
- Application mode: 27
- Nacionality: 62, 108
- Mother's and Father's qualification: 18
- Mother's occupation: 125, 131
- Father's occupation: 101, 124, 131

They are plausible codes that are simply rare. The encoder has to cope with unseen codes (see P4) instead of treating them as errors.

### D8. Duplicates are checked without the `id` column (Decided, 2026-12-06)
`id` is a random unique number, so two identical students would still have different ids. Duplicates are looked for on all the other columns. Found: 0 duplicates in train, and 0 rows shared between train and test.

### D9. Feature importance in the EDA uses the ANOVA F-score (Decided, 2026-12-06)
Each numeric and binary feature is scored on how differently it behaves across the three classes, using valid values only. Nominal code columns are left out of this ranking, because their numbers are labels, not quantities. This is for exploration and for the report's assumptions only. The official feature selection is the Genetic Algorithm in Phase 2.

Main assumption for the report: **the 1st and 2nd semester units approved and grades affect the final status most**, followed by tuition fees up to date, scholarship, debtor, gender and age.

---

## Phase 1: Preprocessing (built 2026-12-06)

The choices marked "team can change" are constants at the top of `phase1.py`. Change one, run `py phase1.py` again, and every file and number updates.

### D10. The 70/15/15 split is made before anything is learned (Decided, 2026-12-06)
train.csv is split into 2,477 train, 531 validation and 531 test rows. Each part keeps the same class shares (stratified), and `RANDOM_STATE = 42` gives the same split on every run. Phase 2 reuses this split.

"Test" here means our own labelled 15%. The Kaggle file is always called test.csv.

### P1. Fill Unemployment rate from the period (Decided, 2026-12-06)
Every (Inflation rate, GDP) pair in the data maps to exactly one Unemployment rate, giving 10 periods. A missing Unemployment rate is therefore filled exactly from its row's Inflation and GDP instead of being guessed. Filled this way: 80 values.

### P2. How other gaps are filled (Decided, 2026-12-06)
- Numeric columns: **median**. The median isn't pulled by outliers. 892 values.
- Code and binary columns: **most frequent value**. 960 values.
- All fill values are learned from the training split only, then applied the same way to validation, test and test.csv.

### P3. Fit every transformer on the training split only (Decided, 2026-12-06; required by the project)
This applies to fill values, encoders and scalers, so that no information from the validation or test data leaks into training. `verify()` stops the script if this is broken.

### P4. Encoders must cope with unknown and rare codes (Decided, 2026-12-06; one-hot part added 2026-12-09)
This follows from D7. A code never seen in the train group must not stop the code. This happens for 12 values in test.csv, 6 in the validation group and 5 in the test group.

- **Label version** (Decision Tree and Genetic Algorithm): an unknown code becomes -1, meaning "unknown".
- **One-hot version** (KNN and MLP, see O3): each code column gets one extra 0/1 column called "other". It is 1 for a code never seen in the train group, and also for a **rare** code, one that fewer than 10 train students have (`RARE = 10`).

**Why rare codes share one column.** A column that is 1 for only two or three students teaches a model nothing. Of the 199 different codes in the train group, 109 are rare. The research tried limits of 1, 5, 20, 40 and 80 students and found no real difference, so 10 was kept as a simple middle value.

### P5. A missing semester grade is 0 when no unit was passed (Decided: Claude's default, team can change, 2026-12-06)
Added while building; it was not in the plan. By D5, a student with 0 approved units always has grade 0. The median would give these students a passing grade of about 12, which contradicts the rest of the row. So the gap gets 0 when approved = 0, and the median otherwise. Filled this way: 94 values. To undo it, remove the `none_passed` lines in `Preprocessor._fill` and the matching check in `verify()`.

---

## Choices that were open (defaults picked)

O1, O2, O4 and O5: **Decided (Claude's default, team can change), 2026-12-06.** O3: **Decided by the user, 2026-12-06.**

The accuracy figures dated 2026-12-06 come from a quick comparison: 5-fold cross-validation, run twice, on the training split only, with untuned models (KNN with 25 neighbours, a tree of depth 5, an MLP with 32 neurons) and label encoding. It was run again after the grades were repaired (D2): no figure moved by more than 0.2 points, and no choice changed. They vary by about 2 points between folds, so small differences mean nothing. They only helped pick defaults and are not results for the report. Figures dated 2026-12-09 come from the careful measurement described in M8.

| # | Question | Default | Why |
|---|---|---|---|
| O1 | Class imbalance (Graduate 49.9 / Dropout 32.1 / Enrolled 17.9) | Report it, change no rows, use no class weights | The score is plain accuracy, and resampling tends to trade accuracy for the small class. This was measured on 2026-12-09: more weight for Enrolled, or copies of Enrolled students, finds more of them but lowers accuracy (see M11) |
| O2 | Real outliers (D6) | `OUTLIERS = "keep"` | They are real students, and capping would change about 2,100 values for no gain (KNN 71.0 → 71.0, tree 75.6 → 75.7, MLP 74.4 → 74.4). `"cap"` is ready to use: it never touches a 0 grade, and it skips columns that are almost always 0, because capping would erase them |
| O3 | Encoding of the code columns | **Two versions since 2026-12-09:** label encoding for the Decision Tree and the Genetic Algorithm, one-hot encoding for KNN and MLP. (First decision, 2026-12-06: label encoding for everything) | One-hot raised the MLP from 76.0% to 77.3%. The tree does not change with it, and the project asks for label encoding. Full reasoning below |
| O4 | Scaling | `SCALING = "standard"` (number and code columns; 0/1 columns stay 0/1) | KNN and MLP need columns on a similar scale. No clear winner: MinMax is better for KNN (71.0 → 72.7) and worse for MLP (74.4 → 72.5), and the tree doesn't care. Standard was kept because a few extreme values squeeze the rest less. Checked again on 2026-12-09: MinMax, a robust scaler and ranks gave KNN no gain, and no scaling at all lost 2 to 4 points |
| O5 | New features | **17 new features since 2026-12-09** (first decision, 2026-12-06: 4). They are listed below | Semester results matter most (D9). The first 4 helped all three models in the quick comparison: KNN 68.5 → 71.0, tree 74.3 → 75.6, MLP 72.3 → 74.4. The 13 added later raised KNN from 73.0% to 76.6% in the careful measurement (M8). Full reasoning below |

### O3 in detail: label encoding for the tree, one-hot encoding for KNN and MLP (first decided by the user, 2026-12-06; changed 2026-12-09)

**The two ways to encode a code column** (a column such as Course, where the number is a name):
- **Label encoding:** the column stays one column, and its codes are renumbered 0, 1, 2 and so on.
- **One-hot encoding:** every code gets its own 0/1 column. For example, a column "Course = 12" is 1 for the students of that course and 0 for everyone else.

**The first decision (2026-12-06): label encoding for all three models.** The reasons then:
1. **Far fewer columns.** At that time it meant 40 columns, where one-hot would have given 112.
2. **An easier search for the Genetic Algorithm.** It keeps or drops a whole column such as Course, not single courses.
3. **It suits the Decision Tree,** the model the Genetic Algorithm is scored on. A tree splits a column at cut points, and can split it several times to separate codes, so the false order matters less.
4. **The project description asks for it:** "Label encoding (the Target and the categorical code columns)".
5. **Easier to explain.** Every original column is still one column in the results.

**The downside we knew about:** the codes are names, not quantities, so the numbers give them an order that isn't real. KNN (distances) and MLP (weights) can be misled by it.

The quick comparison of 2026-12-06 already pointed that way. But its gaps were smaller than the variation between folds (about 2 points), so we could not trust them:

| Model | Label | One-hot |
|---|---|---|
| Decision Tree | 75.6% | 75.1% |
| KNN | 71.0% | 72.0% |
| MLP | 74.4% | 75.6% |

**What changed on 2026-12-09.** The preparation now makes two versions of the same students (`prepare_groups`):

| Version | Code columns | Columns | Used by |
|---|---|---|---|
| Label | One number each, then scaled | 53 | The Genetic Algorithm and the Decision Tree |
| One-hot | One 0/1 column per code | 143 | KNN and MLP |

**Why it changed.** We measured it carefully, with 30 checks (see M8):
- One-hot raised the **MLP** from 76.0% to 77.3%. That is bigger than luck. With label encoding the MLP is told that course 12 is "bigger" than course 3, which is false.
- For the **Decision Tree**, one-hot changed nothing. A tree already separates codes by splitting. So reasons 2 to 5 above still hold for the tree and the Genetic Algorithm, and they keep label encoding.
- **KNN** uses the one-hot version too. Two students in different courses are then simply "different". With label encoding they would look close or far apart only because of their course numbers.

**How the 143 columns are made up:** 31 scaled numbers (19 original and 12 new), 13 yes/no columns (8 original and 5 new flags), and 99 one-hot columns. The 99 are 90 codes that at least 10 train students have, plus one "other" column for each of the 9 code columns (see P4).

**The downside we accept now:** there are two versions of the data to explain, and KNN and MLP work with 143 columns.

The short answers for the discussion are under "Preparing" below.

Target is label-encoded: Dropout 0, Enrolled 1, Graduate 2. The Kaggle submission needs the words, so the numbers must be turned back.

### O5 in detail: the 17 new features (first 4 decided 2026-12-06; 13 added 2026-12-09)

All of them are calculated from columns the student already has (`add_features`). Nothing comes from outside the data.

| New feature | What it is | Kind |
|---|---|---|
| 1st sem approval rate | Units passed ÷ units enrolled, 1st semester | Number (one of the first 4) |
| 2nd sem approval rate | The same for the 2nd semester | Number (one of the first 4) |
| Grade change 1st to 2nd sem | 2nd semester grade minus 1st semester grade | Number (one of the first 4) |
| Total units approved | Units passed in both semesters | Number (one of the first 4) |
| Total approval rate | Units passed ÷ units enrolled, both semesters together | Number |
| Units failed | Units enrolled minus units passed, both semesters | Number |
| Mean grade | The average of the two semester grades | Number |
| Grade points | Grade × units passed, added over both semesters | Number |
| Fees paid x approval rate | The total approval rate if fees are up to date, otherwise 0 | Number |
| Fees unpaid x approval rate | The total approval rate if fees are not up to date, otherwise 0 | Number |
| Scholarship x approval rate | The total approval rate if the student has a scholarship, otherwise 0 | Number |
| Debtor x approval rate | The total approval rate if the student owes money, otherwise 0 | Number |
| Passed all 2nd sem units | 1 if every 2nd-semester unit was passed (and at least one was taken) | 0/1 flag |
| Passed no 2nd sem units | 1 if no 2nd-semester unit was passed | 0/1 flag |
| Passed no units | 1 if no unit was passed in either semester | 0/1 flag |
| No units enrolled | 1 if the student enrolled in no units at all | 0/1 flag |
| Fees paid and no debt | 1 if fees are up to date and the student owes nothing | 0/1 flag |

The 12 numbers are scaled like the other numbers. The 5 flags stay 0 or 1. A student with 0 units enrolled gets approval rate 0.

**Why more features.** KNN only measures distances between students. It cannot work out "passed 5 of 6" by itself, so we hand it the ratio. The same goes for "paid the fees and passes most units": the "x approval rate" features put two columns together, so the model does not have to.

**What was measured (M8, on 3,008 students):**

| Features given to KNN | Accuracy |
|---|---|
| No new features | 70.0% |
| The first 4 | 73.0% |
| Plus the ratios, grades and flags | 75.8% |
| Plus the four "x approval rate" features | 76.6% |

For the Decision Tree the new features changed nothing in accuracy. But the Genetic Algorithm now picks several of them (see M2).

The research also tested one more feature, passes per evaluation. The pipeline does not use it.

### Still open

| # | Question | Options |
|---|---|---|
| O6 | The age cutoff in D1 | keep 15–80 (in use now) · widen it so that ages 82–85 count as real |

---

## Questions we might get in the discussion

Short answers to say out loud. The code in brackets points to the full entry above.

The app reads this section: each heading is a screen, and its "Why?" button shows the questions under it. Keep the format `- **Question?** "Answer" (code)`, and press F9 in the app after a change.

### Students

- **What is the difference between the two files?** "train.csv has each student's final status, so the models can learn from it. test.csv doesn't. We predict it, and Kaggle scores the result."
- **Is it a problem that the groups are uneven?** "It can be. The largest group is 2.8 times the smallest, so a model can ignore the small one and still look good. We kept every student. In Phase 2 we tried giving the small group more weight, but it lowered the accuracy, so we did not use it." (O1, M11)
- **Why are some numbers called codes?** "A course number is a name, not an amount. Course 9238 isn't bigger than course 33, so codes need different treatment from real numbers." (O3)

### Missing

- **Why not delete rows with missing values?** "34.6% of the rows have at least one gap, so we would lose a third of the data." (D3)
- **Why not delete the columns with gaps?** "Each one is only 2 to 4% empty. We would lose useful information, such as grades and tuition fees, to fix a small problem." (D3)

### Impossible

- **How did you decide a value is impossible?** "We set a valid range for each column, from the column dictionary and the real scale. Semester grades go from 0 to 20, entrance grades from 0 to 200, and age from 15 to 80. Anything outside is impossible." (D1)
- **Why did you divide some grades by 10?** "They are normal grades with the decimal point moved, such as 1441 instead of 144.1. We only did it when the result is a passing grade on that scale. 69 of the 77 then match another student's grade exactly." (D2)
- **Why not correct the other values too?** "They follow no pattern, so we can't know the true value. We treated them as missing." (D2)
- **Why is 80 the age limit?** "It's our judgment. Only 7 values in train.csv and 1 in test.csv fall between 81 and 85, so the exact limit hardly matters." (D1, O6)

### Other checks

- **Why did you keep the unusual students?** "They are possible, such as older students, so they aren't errors. We tried pulling them in to the normal limits and accuracy didn't improve." (D6, O2)
- **Why is a grade of 0 not an error?** "A student gets 0 exactly when they passed no subjects that semester. That is true in every row." (D5)
- **How did you look for repeated students?** "We compared every column except id. The id is different for everyone, so it would hide a repeat." (D8)
- **What about codes that only appear in test.csv?** "They are real but rare. The code does not fail on them. In the label version an unseen code becomes -1, which means unknown. In the one-hot version it goes into a column called other." (D7, P4)

### What matters

- **How did you rank the columns?** "With the ANOVA F-score. It is high when the three groups have very different averages compared with the spread inside each group." (D9)
- **Why are the code columns not ranked?** "Their numbers are names, so an average of them means nothing." (D9)
- **Do unpaid fees cause students to drop out?** "We can't say that. The data shows the two go together, not that one causes the other."
- **Is this your feature selection?** "No, it is only to understand the data. The Genetic Algorithm selects the features in Phase 2." (D9)

### Cleaning

- **Why the middle value and not the average?** "Extreme values pull the average, but hardly move the middle value, the median." (P2)
- **Why the most common value for codes?** "Codes are names. The average of two course codes means nothing." (P2)
- **Why is unemployment filled differently?** "Each inflation and GDP pair matches exactly one unemployment rate, so we can look up the real value instead of guessing." (P1)
- **Why fill some semester grades with 0?** "A student who passed no subjects always has grade 0 in this data. The median would give them about 12, which contradicts the row." (P5)

### Preparing

- **What new features did you add, and why?** "17 features calculated from the semester results and the money columns. Examples are the share of units passed, the units failed, the mean grade, and the approval rate combined with fees paid. Our analysis showed these matter most, and a model like KNN cannot work out a ratio by itself." (O5)
- **Did the new features really help?** "Yes, mostly KNN. In our careful measurement it went from 70.0% with no new features to 73.0% with the first 4, and to 76.6% with all of them. The Decision Tree did not change." (O5, M8)
- **What is the difference between label and one-hot encoding?** "Label encoding keeps a code column as one column and renumbers its codes 0, 1, 2. One-hot encoding gives every code its own column with 0 or 1." (O3)
- **Why do you have two versions of the data?** "Different models need different things. The Decision Tree and the Genetic Algorithm use the label version, with 53 features, as the project asks. KNN and MLP use the one-hot version, with 143 columns, because label encoding gives the codes a false order that misleads them." (O3)
- **Why not one-hot for everything?** "For the tree it changed nothing, because a tree already separates codes by splitting. Label encoding also keeps the Genetic Algorithm's search small: 53 features, and it keeps or drops a whole column such as Course." (O3)
- **You first chose label encoding only. Why did you change?** "Our first quick test could not show a clear difference. Later we measured more carefully, with 30 checks, and one-hot raised the MLP from 76.0% to 77.3%. So on 2026-12-09 we added the one-hot version for KNN and MLP." (O3, M8)
- **What is the other column?** "Codes that fewer than 10 train students have, and codes never seen in the train group, share one column called other. A column that is 1 for two or three students teaches a model nothing." (P4)
- **Why did you scale, and why StandardScaler?** "KNN uses distances and MLP uses weights, so a column with big numbers would dominate. StandardScaler gives each column mean 0 and standard deviation 1. We tried other scalers and they were not better. With no scaling, KNN lost 2 to 4 points." (O4)

### Ready

- **Why split before cleaning?** "So nothing is learned from the validation or test students. Otherwise the accuracy could look better than it really is. That is called data leakage." (D10, P3)
- **Why three parts?** "The models learn from the train part. We compare settings on the validation part. The test part is only for the final score." (D10)
- **What does stratified mean?** "Each part keeps the same share of Graduate, Dropout and Enrolled." (D10)
- **What did you do about the uneven groups?** "We kept the rows as they are, because the score is accuracy. The split is stratified. In Phase 2 we measured class weights and copying Enrolled students: they find more Enrolled students but lower the accuracy." (O1, M11)
- **What does the preparation hand to Phase 2?** "Two versions of each group. The label version has 53 features and is for the Decision Tree and the Genetic Algorithm. The one-hot version has 143 columns and is for KNN and MLP. The students and the split are the same in both." (O3)

---

## Files made by `phase1.py` (in `outputs/`)
- `train_ready.csv`, `validation_ready.csv`, `test_ready.csv`: the three parts in the **label version** (53 features), encoded and scaled, with Target as a number in the last column. For the Genetic Algorithm and the Decision Tree.
- `kaggle_ready.csv`: test.csv prepared the same way. It has no id, but the rows are in the same order as test.csv.
- `train_onehot.csv`, `validation_onehot.csv`, `test_onehot.csv`, `kaggle_onehot.csv` (new, 2026-12-09): the same students in the same order, in the **one-hot version** (143 columns). For KNN and MLP.
- `eda_report.txt`, `preprocessing_report.txt`: the printed reports.

---

## Setup choices
- The professor prefers to see the project in **Google Colab** alongside the app (2026-12-08). `Academic_Success_Prediction.ipynb` contains its own code and does not import `phase1.py`. It follows the same choices and gives exactly the same ready files. If a choice changes in one, change it in the other too.
- Phase 1 is written as a **.py script**, at the user's choice (2026-12-06).
- Python 3.14 (already installed), run with `py`. The `python` command on this PC only opens the Microsoft Store.
- Packages: pandas, numpy, scikit-learn, scipy, matplotlib, seaborn.
