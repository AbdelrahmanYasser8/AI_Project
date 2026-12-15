# Judgment calls: Academic Success Prediction

**New to the project? Read `DISCUSSION.md` first.** It explains everything in simple words. This file is the detailed technical record.

This file lists every choice the project description leaves open: what was picked and why.
Each entry has a status:
- **Decided:** in use in the code now.
- **Decided (Claude's default, team can change):** in use now, but the team hasn't confirmed it.
- **Open:** the team still has to choose.

Add a line whenever a new choice is made, so the report and the discussion can quote it.

Code references in the Phase 1 entries point to `phase1.py`. The Phase 2 entries (M1 and up) point to `Phase 2/pipeline.py`.

**Changed on 2026-12-15 (approved by the user), to make the preparation simpler to explain:** D2, P1, P2, P4, O3, O5 and the results in M2 to M7 and M10. M8, M9 and M11 are the research of 2026-12-09. Their figures were measured with the data of that day (17 new features), so they are kept as dated history. Figures marked "2026-12-15" are the average of 8 repeated 5-fold cross-validations on the train group, with the tuned settings.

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

### D2. All garbage values are treated as missing (Decided by the user, 2026-12-15)
All 321 garbage values are set to empty (NaN) and filled like the other missing values (see P2 and P5). Their true value can't be known.

| Column | Garbage values (train.csv + test.csv) |
|---|---|
| Admission grade | 53 |
| Previous qualification (grade) | 53 |
| Curricular units 1st sem (grade) | 53 |
| Curricular units 2nd sem (grade) | 53 |
| Age and the unit counts | 109 |
| **Total** | **321** |

This replaced the rule of 2026-12-06, which repaired the 77 grades that looked ten times too big. The repair changed no model by more than 0.1 points, and one rule for all garbage is simpler to explain.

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

### P1. An empty Unemployment rate gets the median, like every other number (Decided by the user, 2026-12-15)
There are 80 such gaps. This replaced the exact lookup of 2026-12-06 from the Inflation rate and GDP. The lookup changed no model by more than 0.1 points, and it was one more special rule to explain.

### P2. How gaps are filled (Decided, 2026-12-06; simplified 2026-12-15)
There are 2,103 gaps: 1,782 empty values and 321 garbage values.
- Semester grade of a student who passed nothing: **0** (see P5). 94 values.
- Other numeric columns: **median**. The median isn't pulled by outliers. 1,049 values.
- Code and binary columns: **most frequent value**. 960 values.
- All fill values are learned from the training split only, then applied the same way to validation, test and test.csv.

### P3. Fit every transformer on the training split only (Decided, 2026-12-06; required by the project)
This applies to fill values, encoders and scalers, so that no information from the validation or test data leaks into training. `verify()` stops the script if this is broken.

### P4. Encoders must cope with unknown and rare codes (Decided, 2026-12-06; one-hot part added 2026-12-09, built-in encoder since 2026-12-15)
This follows from D7. A code never seen in the train group must not stop the code. This happens for 12 values in test.csv, 6 in the validation group and 5 in the test group.

- **Label version** (Decision Tree and Genetic Algorithm): an unknown code becomes -1, meaning "unknown".
- **One-hot version** (KNN and MLP, see O3): sklearn's `OneHotEncoder` with `min_frequency=10` and `handle_unknown="infrequent_if_exist"`. Codes never seen in the train group, and **rare** codes, which fewer than 10 train students have, share one 0/1 column per code column, such as `Course_infrequent_sklearn`. The built-in encoder replaced our own function and gives identical results.

**Why rare codes share one column.** A column that is 1 for only two or three students teaches a model nothing. Of the 199 different codes in the train group, 109 are rare. The research of 2026-12-09 tried limits of 1, 5, 20, 40 and 80 students and found no real difference, so 10 was kept as a simple middle value.

### P5. A missing semester grade is 0 when no unit was passed (Decided: Claude's default, team can change, 2026-12-06)
Added while building; it was not in the plan. By D5, a student with 0 approved units always has grade 0. The median would give these students a passing grade of about 12, which contradicts the rest of the row. So the gap gets 0 when approved = 0, and the median otherwise. Filled this way: 94 values. To undo it, remove the `none_passed` lines in `Preprocessor._fill` and the matching check in `verify()`.

---

## Choices that were open (defaults picked)

O1, O2, O4 and O5: **Decided (Claude's default, team can change), 2026-12-06.** O3: **Decided by the user, 2026-12-06.**

The accuracy figures dated 2026-12-06 come from a quick comparison: 5-fold cross-validation, run twice, on the training split only, with untuned models (KNN with 25 neighbours, a tree of depth 5, an MLP with 32 neurons) and label encoding. They vary by about 2 points between folds, so small differences mean nothing. They only helped pick defaults and are not results for the report. Figures dated 2026-12-09 come from the careful measurement described in M8.

| # | Question | Default | Why |
|---|---|---|---|
| O1 | Class imbalance (Graduate 49.9 / Dropout 32.1 / Enrolled 17.9) | Report it, change no rows, use no class weights | The score is plain accuracy, and resampling tends to trade accuracy for the small class. This was measured on 2026-12-09: more weight for Enrolled, or copies of Enrolled students, finds more of them but lowers accuracy (see M11) |
| O2 | Real outliers (D6) | `OUTLIERS = "keep"` | They are real students, and capping would change about 2,100 values for no gain (KNN 71.0 → 71.0, tree 75.6 → 75.7, MLP 74.4 → 74.4). `"cap"` is ready to use: it never touches a 0 grade, and it skips columns that are almost always 0, because capping would erase them |
| O3 | Encoding of the code columns | **Two versions since 2026-12-09:** label encoding for the Decision Tree and the Genetic Algorithm, one-hot encoding for KNN and MLP. (First decision, 2026-12-06: label encoding for everything) | One-hot raises the MLP from 76.1% to 77.2% (2026-12-15). The tree gains nothing from it, and the project asks for label encoding. Full reasoning below |
| O4 | Scaling | `SCALING = "standard"` (number and code columns; 0/1 columns stay 0/1) | KNN and MLP need columns on a similar scale. No clear winner: MinMax is better for KNN (71.0 → 72.7) and worse for MLP (74.4 → 72.5), and the tree doesn't care. Standard was kept because a few extreme values squeeze the rest less. Checked again on 2026-12-09: MinMax, a robust scaler and ranks gave KNN no gain, and no scaling at all lost 2 to 4 points |
| O5 | New features | **8 new features since 2026-12-15** (4 on 2026-12-06, 17 on 2026-12-09). They are listed below | Semester results matter most (D9). The 8 features raise KNN from 70.2% to 75.0%. Full reasoning below |

### O3 in detail: label encoding for the tree, one-hot encoding for KNN and MLP (first decided by the user, 2026-12-06; changed 2026-12-09)

**The two ways to encode a code column** (a column such as Course, where the number is a name):
- **Label encoding:** the column stays one column, and its codes are renumbered 0, 1, 2 and so on.
- **One-hot encoding:** every code gets its own 0/1 column. For example, the column `Course_9500` is 1 for the students of course 9500 and 0 for everyone else.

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

**What changed on 2026-12-09.** Since then the preparation makes two versions of the same students (`prepare_groups`):

| Version | Code columns | Columns | Used by |
|---|---|---|---|
| Label | One number each, then scaled | 44 | The Genetic Algorithm and the Decision Tree |
| One-hot | One 0/1 column per code | 134 | KNN and MLP |

**Why it changed.** We measured it carefully. The figures here are from 2026-12-15. The research of 2026-12-09 found the same for the MLP and the tree (76.0% to 77.3%, and no change).
- One-hot raises the **MLP** from 76.1% to 77.2%. That is bigger than luck. With label encoding the MLP is told that course 12 is "bigger" than course 3, which is false.
- For the **Decision Tree**, one-hot gives no gain (73.8%, against 74.5% with all 44 label features). A tree already separates codes by splitting. So reasons 2 to 5 above still hold for the tree and the Genetic Algorithm, and they keep label encoding.
- **KNN** gains nothing from it (75.2% with label encoding, 75.0% with one-hot). It uses the one-hot version so that KNN and the MLP get the same data, and so that the codes have no false order.

**How the 134 columns are made up:** 27 scaled numbers (19 original and 8 new), 8 yes/no columns, and 99 one-hot columns. The 99 are 90 codes that at least 10 train students have, plus one shared column for each of the 9 code columns (see P4).

**The downside we accept:** there are two versions of the data to explain, and KNN and MLP work with 134 columns.

The short answers for the discussion are under "Preparing" below.

Target is label-encoded: Dropout 0, Enrolled 1, Graduate 2. The Kaggle submission needs the words, so the numbers must be turned back.

### O5 in detail: the 8 new features (first 4 decided 2026-12-06; the set of 8 decided by the user, 2026-12-15)

All of them are calculated from columns the student already has (`add_features`). Nothing comes from outside the data.

| New feature | What it is |
|---|---|
| 1st sem approval rate | Units passed ÷ units enrolled, 1st semester |
| 2nd sem approval rate | The same for the 2nd semester |
| Grade change 1st to 2nd sem | 2nd semester grade minus 1st semester grade |
| Total units approved | Units passed in both semesters |
| Fees paid x approval rate | The approval rate of both semesters together if fees are up to date, otherwise 0 |
| Fees unpaid x approval rate | The same rate if fees are not up to date, otherwise 0 |
| Scholarship x approval rate | The same rate if the student has a scholarship, otherwise 0 |
| Debtor x approval rate | The same rate if the student owes money, otherwise 0 |

All 8 are numbers and are scaled like the other numbers. A student with 0 units enrolled gets approval rate 0.

**Why these features.** KNN only measures distances between students. It cannot work out "passed 5 of 6" by itself, so we hand it the ratio. The same goes for "paid the fees and passes most units": the "x approval rate" features put two columns together, so the model does not have to.

**What was measured (2026-12-15):**

| Features given to the model | KNN | MLP |
|---|---|---|
| No new features | 70.2% | 76.9% |
| The first 4 | 73.1% | 77.2% |
| All 8 | 75.0% | 77.2% |

For the Decision Tree the gain is small: 73.7% without them, 74.5% with them. The Genetic Algorithm picks 3 of them (see M2).

**What it replaced:** the 17 features of 2026-12-09. The 8 cost KNN about 1 point and the MLP nothing, and they are much simpler to explain.

### Still open

| # | Question | Options |
|---|---|---|
| O6 | The age cutoff in D1 | keep 15–80 (in use now) · widen it so that ages 82–85 count as real |

---

## Questions we might get in the discussion

Short answers to say out loud. The code in brackets points to the full entry above.

Keep the format `- **Question?** "Answer" (code)`.

### Students

- **What is the difference between the two files?** "train.csv has each student's final status, so the models can learn from it. test.csv doesn't. We predict it, and Kaggle scores the result."
- **Is it a problem that the groups are uneven?** "It can be. The largest group is 2.8 times the smallest, so a model can ignore the small one and still look good. We kept every student. In Phase 2 we tried giving the small group more weight, but it lowered the accuracy, so we did not use it." (O1, M11)
- **Why are some numbers called codes?** "A course number is a name, not an amount. Course 9238 isn't bigger than course 33, so codes need different treatment from real numbers." (O3)

### Missing

- **Why not delete rows with missing values?** "34.6% of the rows have at least one gap, so we would lose a third of the data." (D3)
- **Why not delete the columns with gaps?** "Each one is only 2 to 4% empty. We would lose useful information, such as grades and tuition fees, to fix a small problem." (D3)

### Impossible

- **How did you decide a value is impossible?** "We set a valid range for each column, from the column dictionary and the real scale. Semester grades go from 0 to 20, entrance grades from 0 to 200, and age from 15 to 80. Anything outside is impossible." (D1)
- **Why not correct the impossible values?** "We can't know the true value, so we treated them all as missing. Some look like a normal grade with the decimal point moved. We tried repairing those, and no model changed by more than 0.1 points." (D2)
- **Why is 80 the age limit?** "It's our judgment. Only 7 values in train.csv and 1 in test.csv fall between 81 and 85, so the exact limit hardly matters." (D1, O6)

### Other checks

- **Why did you keep the unusual students?** "They are possible, such as older students, so they aren't errors. We tried pulling them in to the normal limits and accuracy didn't improve." (D6, O2)
- **Why is a grade of 0 not an error?** "A student gets 0 exactly when they passed no subjects that semester. That is true in every row." (D5)
- **How did you look for repeated students?** "We compared every column except id. The id is different for everyone, so it would hide a repeat." (D8)
- **What about codes that only appear in test.csv?** "They are real but rare. The code does not fail on them. In the label version an unseen code becomes -1, which means unknown. In the one-hot version it goes into the shared column for rare codes." (D7, P4)

### What matters

- **How did you rank the columns?** "With the ANOVA F-score. It is high when the three groups have very different averages compared with the spread inside each group." (D9)
- **Why are the code columns not ranked?** "Their numbers are names, so an average of them means nothing." (D9)
- **Do unpaid fees cause students to drop out?** "We can't say that. The data shows the two go together, not that one causes the other."
- **Is this your feature selection?** "No, it is only to understand the data. The Genetic Algorithm selects the features in Phase 2." (D9)

### Cleaning

- **Why the middle value and not the average?** "Extreme values pull the average, but hardly move the middle value, the median." (P2)
- **Why the most common value for codes?** "Codes are names. The average of two course codes means nothing." (P2)
- **Why fill some semester grades with 0?** "A student who passed no subjects always has grade 0 in this data. The median would give them about 12, which contradicts the row." (P5)

### Preparing

- **What new features did you add, and why?** "8 features calculated from the semester results and the money columns. Examples are the share of units passed in each semester, and the approval rate combined with fees paid. Our analysis showed these matter most, and a model like KNN cannot work out a ratio by itself." (O5)
- **Did the new features really help?** "Yes, mostly KNN. In our careful measurement it went from 70.2% with no new features to 75.0% with all 8. The MLP and the Decision Tree gained less than 1 point." (O5)
- **What is the difference between label and one-hot encoding?** "Label encoding keeps a code column as one column and renumbers its codes 0, 1, 2. One-hot encoding gives every code its own column with 0 or 1." (O3)
- **Why do you have two versions of the data?** "Different models need different things. The Decision Tree and the Genetic Algorithm use the label version, with 44 features, as the project asks. KNN and MLP use the one-hot version, with 134 columns, because label encoding gives the codes a false order. That misleads the MLP. KNN scores about the same either way, and it gets the same data as the MLP." (O3)
- **Why not one-hot for everything?** "The tree gains nothing from it, because a tree already separates codes by splitting. Label encoding also keeps the Genetic Algorithm's search small: 44 features, and it keeps or drops a whole column such as Course." (O3)
- **You first chose label encoding only. Why did you change?** "Our first quick test could not show a clear difference. Later we measured more carefully, and one-hot raised the MLP by about 1 point, from 76.1% to 77.2% with the data we use now. So on 2026-12-09 we added the one-hot version for KNN and MLP." (O3)
- **What is a column like Course_infrequent_sklearn?** "Codes that fewer than 10 train students have, and codes never seen in the train group, share one column. Infrequent means rare, and sklearn is the library that makes it. A column that is 1 for two or three students teaches a model nothing." (P4)
- **Why did you scale, and why StandardScaler?** "KNN uses distances and MLP uses weights, so a column with big numbers would dominate. StandardScaler gives each column mean 0 and standard deviation 1. We tried other scalers and they were not better. With no scaling, KNN lost 2 to 4 points." (O4)

### Ready

- **Why split before cleaning?** "So nothing is learned from the validation or test students. Otherwise the accuracy could look better than it really is. That is called data leakage." (D10, P3)
- **Why three parts?** "The models learn from the train part. We compare settings on the validation part. The test part is only for the final score." (D10)
- **What does stratified mean?** "Each part keeps the same share of Graduate, Dropout and Enrolled." (D10)
- **What did you do about the uneven groups?** "We kept the rows as they are, because the score is accuracy. The split is stratified. In Phase 2 we measured class weights and copying Enrolled students: they find more Enrolled students but lower the accuracy." (O1, M11)
- **What does the preparation hand to Phase 2?** "Two versions of each group. The label version has 44 features and is for the Decision Tree and the Genetic Algorithm. The one-hot version has 134 columns and is for KNN and MLP. The students and the split are the same in both." (O3)


### Groups

- **Why not test on the students the models learned from?** "They could simply remember the answers. A fair score needs students they have never seen." (M1)
- **Why is the test group only for the final check?** "If we kept checking it and changing things, we would slowly fit the models to it, and the score would look better than it really is." (M1)
- **What is data leakage?** "Information from the validation or test students reaching the model while it learns or is tuned. The score then looks better than it really is." (M1, P3)
- **Did you use the test group to choose anything?** "No. Every choice was made with cross-validation on the other 3,008 students. The test group was only the final check. We scored it again when we improved or simplified the preparation, but never chose anything because of its score." (M1, M8)
- **What does stratified mean?** "Each group keeps the same share of Graduate, Dropout and Enrolled. For example, about half of each group are graduates." (D10)

### Features

- **What is a Genetic Algorithm?** "A search that copies evolution. It starts with random sets of features, keeps the best, mixes them, makes small random changes, and repeats." (M2)
- **What is fitness?** "The score of a set. We train a Decision Tree on those features and measure its accuracy on the validation group." (M2)
- **What are crossover and mutation?** "Crossover makes a new set by taking each feature's yes or no from one of two good sets. Mutation randomly flips a few of them, so the search doesn't get stuck." (M2)
- **How many features did it choose?** "12 of the 44 in the label version. Three of the 12 are features we made ourselves: 2nd sem approval rate, Scholarship x approval rate and Debtor x approval rate." (M2)
- **Why did it leave out the semester grades?** "The features it kept already say almost the same thing: the 2nd sem approval rate and the units passed in the 1st semester. A feature that was left out isn't always useless." (M2)
- **Why do KNN and MLP not use the Genetic Algorithm's features?** "The project lets us share them but does not require it. We measured it: the tree's features cost the MLP about 2.5 points. KNN stays the same with them, so we give it the same data as the MLP." (M3)
- **Did the Genetic Algorithm help?** "Yes, a little. The tree went from 74.5% with all 44 features to 75.7% with the 12 chosen ones, though part of that can be luck. The tree is also simpler to read." (M2)
- **Is 79.8% the accuracy of the tree?** "No. It is the best score the Genetic Algorithm found on the 531 validation students. It tried about 3,000 sets on the same students and kept the luckiest, so that number is about 4 points too high. The tree's fair scores are 76.1% in cross-validation and 77.0% on the test group." (M2)

### Tuning

- **What is the difference between grid and random search?** "Grid search tries every combination. Random search tries some of them, picked at random. We used random search for the MLP because it is slower and has more settings." (M4)
- **What is cross-validation?** "We split the train group into 5 parts, learn from 4 and check on the 5th. We do it 5 times, so every part is checked once, and take the average." (M4)
- **Why not tune on the validation group?** "The Genetic Algorithm already used it to choose the tree's features. Cross-validation is also steadier than one check on 531 students." (M4)
- **What did tuning change?** "In cross-validation the Decision Tree went from 68.7% to 76.1%, KNN from 73.0% to 75.7%, and the MLP from 73.2% to 77.4%." (M6)

### Decision Tree

- **How does it decide?** "It asks one question after another, such as whether the student passed enough subjects, until it reaches an answer." (M5)
- **What is overfitting?** "Memorizing the students it learned from, including their odd cases, instead of learning the general pattern. A very deep tree does this." (M5)
- **What are Gini and entropy?** "Two ways to measure how mixed a group is. The tree picks the question that leaves the least mixed groups." (M5)
- **Which settings won?** "Entropy, at most 5 questions in a row, and at least 5 students behind every answer." (M5)
- **Which feature does the tree use most?** "2nd sem approval rate, a feature we made. It counts for 69.9% of how the tree separates students. Course is next with 10.0%." (M5)
- **Why not tune the tree more?** "We tried a much wider search with 300 random tries. It was worse, because with many settings the search starts to fit luck." (M11)

### KNN

- **What does K mean?** "The number of similar students it looks at. It predicts the most common result among them." (M5)
- **Why does KNN need scaling?** "It measures distances. Without scaling, a feature with big numbers would decide almost everything." (M5)
- **What is Manhattan distance?** "Add up the differences in every feature. Euclidean distance is the straight line between two students." (M5)
- **Which settings won?** "K = 13, Manhattan distance, and closer students count more in the vote." (M5)
- **Why does KNN use one-hot columns?** "With one-hot, two students in different courses are simply different. With label encoding they would look close or far apart only because of their course numbers, which are just names. The score is about the same either way." (O3)
- **Why does KNN use all 134 columns?** "The Genetic Algorithm's features were chosen for a tree. We measured KNN with them and it scored the same, 75.0%. So we give KNN the same data as the MLP, to keep the comparison simple." (M3)
- **Did you try making some columns count more in the distance?** "Yes. Counting the money columns double gave about half a point, and part of that is luck. We left it out to keep KNN simple to explain." (M11)

### MLP

- **What is an MLP?** "A small neural network. The features pass through layers of neurons, and each neuron multiplies its inputs by weights and adds them up." (M5)
- **How does it learn?** "It predicts, measures its error, and changes its weights a little to make the error smaller. It repeats this until the error stops falling." (M5)
- **What does alpha do?** "It punishes large weights. That keeps the network simpler, so it memorizes less." (M5)
- **Which settings won?** "Two hidden layers of 32 and 16 neurons, tanh, alpha 3 and learning rate 0.003." (M5)
- **Why does the MLP use one-hot columns?** "A course code is a name. Label encoding tells the network that course 12 is bigger than course 3, which is false. One-hot gives each course its own yes/no column. It raised the MLP from 76.1% to 77.2% in our measurement." (O3)
- **Why is alpha so large?** "With 134 columns the network can memorize easily. A strong alpha stops that. In our measurement the MLP got 71.4% with alpha 0.01 and 77.2% with alpha 3." (M4)

### Comparison

- **Which model is the best?** "The MLP. It has the best cross-validation accuracy, 77.4%, and the best test accuracy, 80.0%. The Decision Tree got 77.0% on the test group and KNN 76.3%." (M6)
- **Is the difference real or luck?** "The order is the same in cross-validation and on the test group, so the MLP is probably a little better. But the gaps are small: on the test group it got 16 more students right than the tree and 20 more than KNN, out of 531." (M6)
- **Your test accuracy is 80.0%. What do you expect on new students?** "About 77%. The test group has 531 students, so luck moves the score by about 2 points. Every model we tried scores higher on that group than in cross-validation, so it is a slightly easy group. Cross-validation, repeated with different shuffles, is the steadier number." (M10)
- **Why is the accuracy not higher?** "The Enrolled students are in between graduates and dropouts, and after two semesters the data cannot tell many of them apart. We checked with stronger models that we are not allowed to submit, and they stop at 77 to 78% too." (M9)
- **How do you know 77% is the limit and not your mistake?** "Four very different kinds of model all stop at the same place, and a mix of eight models gains less than one point." (M9)
- **What improved the accuracy most?** "Better preparation, not bigger models. One-hot encoding gave the MLP about 1 point, and the new features gave KNN almost 5." (O3, O5)
- **Why are enrolled students hard to predict?** "They are the smallest group, and they are in between: they pass fewer subjects than graduates and more than dropouts. On the test group the MLP found 36 of the 95, the tree 33 and KNN 27." (M6)
- **Why not make the models find more Enrolled students?** "We can, but each extra Enrolled student found costs more than one wrong Graduate or Dropout, and the score is accuracy." (M11)
- **Why not let the three models vote?** "We tried voting and stacking. They scored the same as the MLP alone, so they only add something extra to explain." (M11)
- **Is 80% good?** "Always answering Graduate gives 49.9%, so the models learned a lot. They still get about one in five students wrong." (M6)

### Kaggle

- **Which model made the Kaggle file, and why?** "The MLP. We decided before seeing the test results to pick the model with the best cross-validation accuracy. That is the MLP with 77.4%, ahead of the Decision Tree with 76.1% and KNN with 75.7%." (M7)
- **Why not just pick the winner on the test group?** "Then the test score would no longer be a fair check, because we would have used it to make a choice. This time both ways pick the MLP." (M7)
- **Why train it again on all students?** "The settings are already chosen, so it can now learn from every student whose result we know." (M7)
- **How do you know the file is correct?** "The code checks that it has 885 rows, that no id repeats, and that every prediction is Graduate, Dropout or Enrolled. Otherwise it stops." (M7)
- **What score do you expect on Kaggle?** "About 77%. The public leaderboard uses only part of the 885 students, so a few points more or less can happen by luck." (M10)
- **Would the Decision Tree have given different predictions?** "Yes, for 118 of the 885 students. The tree predicts more graduates, and fewer dropouts and enrolled students." (M7)

---

## Phase 2: Models (built 2026-12-08)

The code is in `Phase 2/pipeline.py`, and the notebook `Phase 2/Phase_2.ipynb` gives the same results. **After any change to Phase 1 or to the models, run `pipeline.py` again.**

### M1. Same split as Phase 1; the test group is only the final check (Decided, 2026-12-08)
The tree's features were chosen with the validation group and the settings with the train group. The test group was scored after both were final. The research of 2026-12-09 kept the same rule: it made every choice without the test group (see M8). The changes of 2026-12-15 were made for simplicity and checked with cross-validation. The test group was scored again after each change, but no choice was based on it.

### M2. The Genetic Algorithm (Decided, 2026-12-08; it searches 44 features since 2026-12-15)
Our own code (`select_features`), with 100 sets, 30 generations, parents picked as the best of 3 random sets, each gene from either parent, mutation chance 1 in 44 (about one flip per set), and the best 2 sets kept. Fitness is the validation accuracy of a Decision Tree of depth 5. Ties go to the set with fewer features. The design never changed. Only its input did: the label version now has 44 features.

**Result:** it tried 2,972 different sets. The best set went from 77.4% in the first generation to 79.8% from generation 14 on (424 of the 531 validation students). It chose **12 of 44** features:

- Original: Age at enrollment, Curricular units 1st sem (credited), Curricular units 1st sem (approved), Curricular units 2nd sem (evaluations), GDP, Course, Mother's occupation, Tuition fees up to date, Gender.
- New (O5): 2nd sem approval rate, Scholarship x approval rate, Debtor x approval rate.

**Its features are used by the Decision Tree only** (see M3).

**Its own score is too high by about 4 points.** 79.8% is not the tree's accuracy. The Genetic Algorithm tries about 3,000 feature sets on the same 531 validation students and keeps the one that scores best. Among so many tries, the winner is partly the luckiest one for exactly these students. The fair figures for the tree are 76.1% in cross-validation and 77.0% on the test group (M6), and 75.7% in the repeated cross-validation. This is still exactly what the project asks for. We just do not call 79.8% the tree's accuracy.

**Does it help?** Yes, a little: 74.5% with all 44 features, 75.7% with the 12 chosen ones (2026-12-15). Part of that can be luck, and in the research of 2026-12-09 it gave no gain. It also makes the tree simpler to read.

**How steady is it?** With three other random seeds the search also ended on 79.8%, with 13, 17 and 14 features. The exact features differ between runs, because several sets are equally good. Variants that were tried and gave no gain are listed in M11.

### M3. KNN and MLP use all 134 one-hot columns, not the Genetic Algorithm's features (Decided, 2026-12-09; measured again 2026-12-15)
This replaces the decision of 2026-12-08, when all three models shared the Genetic Algorithm's features. The project description allows sharing them but does not require it.

**Why.** The Genetic Algorithm scores a set with a Decision Tree, so it chooses what suits a tree. Measured on 2026-12-15:

| Model | With the tree's 12 features | With all 134 columns |
|---|---|---|
| MLP | 74.7% | 77.2% |
| KNN | 75.0% | 75.0% |

So the tree's features cost the MLP about 2.5 points. KNN does not lose with them. It gets all the columns so that KNN and the MLP are compared on the same data. (With the 17 features of 2026-12-09, KNN did lose, about 2 points.)

In the code: `X = {"Decision Tree": chosen_features, "KNN": X["one-hot"], "MLP": X["one-hot"]}`.

### M4. Tuning (Decided, 2026-12-08; MLP alpha choices changed 2026-12-09)
Grid search for the Decision Tree (80 combinations) and KNN (64), random search for the MLP (30 of 150). Each is scored with 5-fold stratified cross-validation on the train group. Each model is tuned on its own version of the data (M3).

| Model | Settings tried |
|---|---|
| Decision Tree | criterion: gini, entropy · max_depth: 3, 4, 5, 6, 7, 8, 10, no limit · min_samples_leaf: 1, 5, 10, 20, 40 |
| KNN | n_neighbors: 1, 5, 9 and so on up to 61 · weights: equal, by distance · metric: Euclidean, Manhattan |
| MLP | hidden layers: 16, 32, 64, 32 then 16, 64 then 32 · activation: relu, tanh · alpha: 0.1, 0.3, 1, 2, 3 · learning rate: 0.001, 0.003, 0.01 |

**The only change:** the MLP's alpha choices were 0.01, 0.1, 1, 3, 10 before. The research of 2026-12-09 showed that alpha near 1 works best, so the choices were centred there. Alpha punishes large weights. With 134 columns the network needs that, or it memorizes. For the network that wins now (M5), measured on 2026-12-15: 71.4% at alpha 0.01, 72.7% at 1, 76.4% at 2, 77.2% at 3, 76.5% at 5 and 73.5% at 10. So 3, the largest choice in the search, is also the best of these.

### M5. Best settings (Result, 2026-12-15)
- Decision Tree: entropy, depth 5, at least 5 students per answer. The tuned tree has 30 answers (end points)
- KNN: K = 13, Manhattan distance, closer students count more (distance-weighted votes)
- MLP: two hidden layers of 32 and 16 neurons, tanh, alpha 3, learning rate 0.003

What the tuned tree uses most: 2nd sem approval rate 69.9%, Course 10.0%, Curricular units 1st sem (approved) 6.6%, Tuition fees up to date 6.3%, Age at enrollment 2.7%, Curricular units 2nd sem (evaluations) 2.0%, GDP 1.5%. Three of its 12 features end up unused at depth 5.

### M6. Results (Result, 2026-12-15)

| Model | Default settings | Tuned | Validation | Test |
|---|---|---|---|---|
| Decision Tree | 68.7% | 76.1% | 77.4% | 77.0% |
| KNN | 73.0% | 75.7% | 74.2% | 76.3% |
| MLP | 73.2% | **77.4%** | 75.9% | **80.0%** |

The first two columns are cross-validation on the train group.

Students right on the test group, out of 531: MLP 425, Decision Tree 409, KNN 405. Always answering Graduate gives 49.9%.

What each model found on the test group:

| Real result | Students | Decision Tree | KNN | MLP |
|---|---|---|---|---|
| Graduate | 265 | 250 (94%) | 253 (95%) | 245 (92%) |
| Dropout | 171 | 126 (74%) | 125 (73%) | 144 (84%) |
| Enrolled | 95 | 33 (35%) | 27 (28%) | 36 (38%) |

The MLP alone was right for 34 students where the Decision Tree was wrong, and the Decision Tree alone for 18. All three models were wrong for the same 76 students.

Earlier results, as tuned cross-validation / test group:

| Date | Decision Tree | KNN | MLP | Kaggle model |
|---|---|---|---|---|
| 2026-12-08 (4 new features) | 76.4% / 77.0% | 74.1% / 77.0% | 76.1% / 80.4% | Decision Tree |
| 2026-12-09 (17 new features) | 75.3% / 77.8% | 76.3% / 78.7% | 77.7% / 80.0% | MLP |

### M7. The Kaggle model is picked by cross-validation: the MLP (Decided, 2026-12-08; result changed 2026-12-09, MLP again 2026-12-15)
The rule was written in `Phase 2/PLAN.md` before the test group was scored: the best tuned cross-validation accuracy. It now picks the **MLP** (77.4%, against 76.1% for the tree and 75.7% for KNN). Before the changes of 2026-12-09 it picked the Decision Tree by 0.3 points.

The MLP is trained again with the same settings on all 3,539 students, with the one-hot version. It predicts the 885 students of test.csv: 478 Graduate, 273 Dropout, 134 Enrolled. A Decision Tree trained the same way would differ for 118 of the 885 students (529 Graduate, 231 Dropout, 125 Enrolled).

### M8. How the accuracy was measured honestly in the research (Decided, 2026-12-09)
Accuracy changes with the students you happen to check on. With 531 students, luck alone moves it by about 2 points. So the research of 2026-12-09 fixed one way of measuring before it tried any idea:

1. **The test group was locked away.** Its 531 students were not used for anything until the very end.
2. **The other 3,008 students** (train and validation groups together) were used for every choice.
3. **Repeated cross-validation.** Split them into 5 parts, learn from 4, check on the 5th, in turn. Then shuffle and do it all again, 3 to 6 times. That gives 15 to 30 checks, and we take the average.
4. **No peeking inside a check.** Fill values, encoders, scalers, chosen features and tuned settings are all learned again inside each check, from the 4 learning parts only.
5. **Small differences are ignored.** Anything under half a point counts as luck. A promising idea had to win again with a different shuffle.

The research figures, measured this way:

| Model | Before the changes | After the changes |
|---|---|---|
| MLP | 74.8% | 77.3% |
| KNN | 73.3% | 76.5% (77.1% with the column weights we left out, see M11) |
| Decision Tree | 75.4% | 75.8% |

**These are dated figures,** measured with the 17 features of 2026-12-09. That day `pipeline.py` gave 77.7%, 76.3% and 75.3% in its single cross-validation on the 2,477 train students. Quote M6 for "our results".

**After the simplification of 2026-12-15** (8 repeated 5-fold cross-validations, tuned settings):

| Model | Train group (2,477) | All 3,539 students |
|---|---|---|
| MLP | 77.2% | 77.4% |
| Decision Tree | 75.7% | 76.1% |
| KNN | 75.0% | 75.7% |

So "about 77% on new students" still holds.

A separate reviewer checked the research for data leakage and found none.

### M9. The ceiling: models we may not submit stop at 77 to 78% (Result, 2026-12-09)
To know how high anyone can get on this data, the research measured models that the project does **not** allow us to hand in. They were only a measuring stick.

| Measuring stick | Accuracy |
|---|---|
| Logistic regression | 77.0% |
| Random forest | 77.1% |
| Gradient boosting | 77.2% |
| Extra trees | 77.6% |
| A mix of eight strong models | 78.1% |

Nothing reaches 80%. The limit comes from the data, not from our models. The reason is the Enrolled group: many of these students look exactly like graduates or like dropouts after two semesters, and no column tells them apart. Every model, strong or weak, finds only about 4 in 10 of them.

Our MLP, at about 77%, is already at the level of the strong models. Checked again on 2026-12-15 with all 3,539 students: random forest 77.8%, gradient boosting 77.8%, our MLP 77.4%.

### M10. Why the test group reads higher than cross-validation (Result, 2026-12-09; figures of `pipeline.py` updated 2026-12-15)
Every model scores 0.6 to 2.6 points higher on the test group than in cross-validation. In `pipeline.py`: MLP 77.4% and 80.0%, tree 76.1% and 77.0%, KNN 75.7% and 76.3%. With the models of 2026-12-09 the gap was 2 to 3 points for all three.

That is this particular group of 531 students being a little easier than average. The MLP was probably also a bit lucky on it. The research of 2026-12-09 checked that it is luck and not a mistake:
- No student in the test group is a copy, or a near copy, of a student the models learned from.
- It made 100 to 200 other random groups of 531 students out of the 3,008 and scored the same models on each. The averages were about 77% for the MLP and KNN and 75.7% for the tree, moving about 1.5 points up or down between groups. For the tree, 1 group in 15 was as easy as our test group.

**What we say:** 80.0% on the test group is a real result and we report it. On new students, such as Kaggle's, we expect **about 77%**. The public Kaggle leaderboard uses only about 442 students, so anything from 73% to 81% can happen by luck.

### M11. Tried and rejected (Decided, 2026-12-09)
All of these were measured as in M8, with the data of 2026-12-09. None gave a gain bigger than luck, so none is in the project.

| Idea | What happened | Why we left it out |
|---|---|---|
| **More weight for Enrolled** (class weights), or **copies of Enrolled students** in the training data (oversampling) | Finds more Enrolled students but costs accuracy: up to 46% found at no real cost, 50% found costs about 1 point, 63% found costs about 5 points | Kaggle scores accuracy only |
| **Voting** (averaging the three models' probabilities) and **stacking** (a small model that learns how to combine them) | 77.4%, the same as the MLP alone | Nothing gained, and one more thing to explain |
| **Wider tuning of the tree** (pruning with `ccp_alpha`, `min_samples_split`, `max_leaf_nodes`, `max_features`, 300 random tries) | 74.0 to 75.9%. The widest search was the worst | With many settings the search starts fitting luck |
| **Genetic Algorithm variants:** a bigger or smaller population, more mutation, a penalty per feature, a pruned or shallower tree as fitness, 5 runs keeping the features chosen most often, running it on one-hot columns | No gain | The simple design does as well |
| **A Genetic Algorithm scored by KNN** | 76.1% | Worse than giving KNN all columns |
| **KNN column weights:** counting the money columns double in the distance, and the parents' columns half | 76.5% → 77.1% | The gain is small and partly luck, because the weights were picked on the same checks. Without them KNN stays simple to explain |
| **Other KNN ideas:** other scalers, capping extreme values, PCA (squeezing the columns into fewer) | No change, and PCA hurts. Any K from 15 to 60 gives about the same accuracy | No gain |
| **Other MLP ideas:** bigger or smaller networks, other solvers, early stopping, averaging 5 to 8 MLPs | All within 0.3 points | No gain worth the extra explaining |
| **Other cleaning ideas:** other ways to fill gaps, age groups, logs of counts, comparing a student with the average of their course | No change | No gain |

---

## Files made by `phase1.py` (in `outputs/`)
- `train_ready.csv`, `validation_ready.csv`, `test_ready.csv`: the three parts in the **label version** (44 features), encoded and scaled, with Target as a number in the last column. For the Genetic Algorithm and the Decision Tree.
- `kaggle_ready.csv`: test.csv prepared the same way. It has no id, but the rows are in the same order as test.csv.
- `train_onehot.csv`, `validation_onehot.csv`, `test_onehot.csv`, `kaggle_onehot.csv` (since 2026-12-09): the same students in the same order, in the **one-hot version** (134 columns). For KNN and MLP.
- `eda_report.txt`, `preprocessing_report.txt`: the printed reports.

---

## Setup choices
- The professor prefers to see the project in **Google Colab** (2026-12-08). `Academic_Success_Prediction.ipynb` contains its own code and does not import `phase1.py`. It follows the same choices and gives exactly the same ready files. If a choice changes in one, change it in the other too.
- Phase 1 is written as a **.py script**, at the user's choice (2026-12-06).
- Python 3.14 (already installed), run with `py`. The `python` command on this PC only opens the Microsoft Store.
- Packages: pandas, numpy, scikit-learn and scipy (`requirements.txt`). The notebooks also use matplotlib, which Colab already has.
