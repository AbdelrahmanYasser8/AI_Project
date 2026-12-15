# How we tried to raise the accuracy (research of 2026-12-09)

This file explains, in simple words, what was tried to push the Phase 2 accuracy up, what worked, what did not, and what the honest numbers are. Use it when someone asks "why this accuracy?" or "what did you do to improve it?".

> **Note of 2026-12-15: every figure below this note is from before this date.** The preparation was then made simpler to explain:
> - 8 new features, where there were 17. The ratios, grades and flags beyond those 8 are gone.
> - All 321 garbage values are emptied and filled. Grades are no longer repaired, and the unemployment rate is no longer looked up.
> - One-hot encoding uses sklearn's `OneHotEncoder`. The "other" column is now called, for example, `Course_infrequent_sklearn`.
>
> The label version now has 44 features and the one-hot version 134 columns. The repair and the lookup had changed no model by more than 0.1 points. Going from 17 to 8 features cost KNN about 1 point and the MLP nothing.
>
> | Model | Cross-validation, tuned | Test group |
> |---|---|---|
> | MLP (used for Kaggle) | 77.4% | 80.0% |
> | Decision Tree | 76.1% | 77.0% |
> | KNN | 75.7% | 76.3% |
>
> We still expect about 77% on new students. The file `results.json` no longer exists.

**Status on 2026-12-09:** the changes were applied. `pipeline.py` was updated and run again, and `results.json` and `submission.csv` held the new results. The section "What changed in the project and why" lists what was applied.

**Two kinds of numbers in this file.** Keep them apart:
- **Research numbers:** an average over 30 checks on 3,008 students (explained in "Why we do not trust one number"). They answer "does this idea really help?" and "what should we expect on new students?".
- **Pipeline numbers:** what `pipeline.py` printed on 2026-12-09. Its cross-validation is 5 checks on the 2,477 train students, and its test score is one check on the 531 test students. These are "our results".

They differ by a few tenths, because the students and the number of checks differ. Both are correct.

## The short answer

- We wanted at least 80%.
- Measured fairly, the best any of the three required models can do on new students is **about 77%**. Before this research they were at 73 to 76%.
- Stronger models that the project does not allow (random forests, gradient boosting, a mix of eight models) stop at **77 to 78%** too. So the limit comes from the data, not from our models.
- On our own test group of 531 students, the final MLP in `pipeline.py` scores **80.0%**. That group happens to be a little easier than average, so 80.0% is a real result that we may report, but it is not what we should expect on Kaggle.
- What to expect on Kaggle: **about 77%**. The public leaderboard uses only about 442 students, so anything from 73% to 81% can happen by luck.
- A separate reviewer checked the work for data leakage and found none.

## What changed in the project and why

Applied on 2026-12-09. The structure of the project stayed the same. The preparation got better.

| Change | Why it improves accuracy | Measured effect (research numbers) |
|---|---|---|
| **17 new features, where there were 4.** Added: total approval rate, units failed, mean grade, grade points, four "x approval rate" features (fees paid, fees unpaid, scholarship, debtor), and five yes/no flags (passed all 2nd-semester units, passed none of them, passed no units at all, no units enrolled, fees paid and no debt) | KNN only measures distances. It cannot work out "passed 5 of 6" by itself, so we hand it the ratio. The "x approval rate" features put two columns together, so the model does not have to | KNN: 73.0% with the old 4 features → 76.6% with all 17 |
| **A second, one-hot version of the data for KNN and MLP.** Each code of the 9 code columns gets its own 0/1 column. Codes that fewer than 10 train students have, and codes never seen, share one "other" column. 143 columns in all | A course code is a name. Label encoding says course 12 is "bigger" than course 3, which is false and misleads KNN and MLP | MLP: 76.0% → 77.3% |
| **KNN and MLP use all 143 one-hot columns,** not the Genetic Algorithm's features | The Genetic Algorithm scores sets with a Decision Tree, so it chooses what suits a tree | MLP: 75.6% → 77.3%. KNN: 75.1% → 77.1% (both KNN figures measured with the column weights that were left out) |
| **The MLP's alpha choices are centred near 1** (0.1, 0.3, 1, 2, 3; they were 0.01, 0.1, 1, 3, 10) | Alpha punishes large weights. With 143 columns the network memorizes unless alpha is strong | MLP: 73.7% at alpha 0.01, 77.3% at alpha 1 |
| **The Kaggle model is now the MLP** | The rule did not change: the best cross-validation accuracy. The MLP now has it | Pipeline numbers: MLP 77.7%, KNN 76.3%, tree 75.3% |

**What did not change:** the cleaning, the split, the scaling, the Genetic Algorithm's design (it now searches 53 features and its choice is used by the Decision Tree only), and the tuning methods. The Decision Tree and the Genetic Algorithm keep label encoding, as the project asks.

**Measured, small, and left out:** counting some columns double in KNN's distance. See "What did not help".

**The final numbers, old and new** (pipeline numbers):

| | Old (2026-12-08) | New (2026-12-09) |
|---|---|---|
| Features in the label version | 40 | 53 |
| Columns for KNN and MLP | 11 (the Genetic Algorithm's choice) | 143 (the whole one-hot version) |
| Genetic Algorithm's choice | 11 of 40 | 15 of 53 |
| Genetic Algorithm's own validation score | 79.7% | 79.1% |
| Decision Tree: tuned cross-validation / test group | 76.4% / 77.0% | 75.3% / 77.8% |
| KNN: tuned cross-validation / test group | 74.1% / 77.0% | 76.3% / 78.7% |
| MLP: tuned cross-validation / test group | 76.1% / 80.4% | 77.7% / 80.0% |
| Kaggle model | Decision Tree | MLP |

How to read this table:
- **KNN and the MLP clearly improved** in cross-validation: KNN by 2.2 points and the MLP by 1.6.
- **The tree's cross-validation went down from 76.4% to 75.3%. The tree did not get worse.** Each of these two figures is a single run of 5 checks, with a different set of features chosen by the Genetic Algorithm, so a gap of one point between them can be luck. Measured with 30 checks, the tree was at 75.4% before and is at 75.8% after (research numbers). The tree's test score went up, from 77.0% to 77.8%.
- **The MLP's test score moved from 80.4% to 80.0%.** That is 2 students out of 531, which is luck. Its cross-validation, the steadier number, went up.

## Why we do not trust one number

Accuracy changes with the students you happen to check on. With 531 students, luck alone moves the score by about 2 points up or down. Our old results show it: the same MLP scored 76.1% in cross-validation and 80.4% on the test group.

So before trying any idea we fixed one way of measuring:

1. **Lock the test group away.** The 531 test students (15%) were not used for anything until the very end.
2. **Use the other 3,008 students** (train and validation groups together).
3. **Cross-validation, repeated.** Split them into 5 parts, learn from 4, check on the 5th, in turn. Then shuffle and do it all again, 3 to 6 times. That gives 15 to 30 checks, and we take the average.
4. **No peeking inside a check.** Everything that is learned from data (fill values, encoders, scalers, chosen features, tuned settings) is learned again inside each check, from the 4 learning parts only.
5. **Small differences are ignored.** Anything under half a point is luck. A promising idea had to win again with a different shuffle.

Every number below is this average unless it says "test group".

## Where we started

| Model | Old setup, measured fairly |
|---|---|
| Decision Tree | 75.4% |
| MLP | 74.8% |
| KNN | 73.3% |

All three found only about one in three Enrolled students.

## How high can anyone get?

Before improving our models we checked the ceiling with models we are **not** allowed to hand in. They were only used as a measuring stick.

| Measuring stick | Accuracy |
|---|---|
| Logistic regression | 77.0% |
| Gradient boosting | 77.2% |
| Random forest | 77.1% |
| Extra trees | 77.6% |
| A mix of eight strong models | 78.1% |

Nothing reaches 80%. The reason is the Enrolled group: these students are in between. Many look exactly like graduates or like dropouts after two semesters, and no column tells them apart. Every model, strong or weak, finds only about 4 in 10 of them.

## What helped

| Change | Who it helped | Gain |
|---|---|---|
| **One-hot encoding** of the code columns (Course, Application mode and so on) instead of label encoding | MLP | 76.0% → 77.3% |
| **More features made from the semester results**: overall approval rate, units failed, mean grade, grade points, flags for "passed everything" and "passed nothing", "fees paid and no debt" | KNN | 70.0% → 75.8% (the 4 features we already had gave 73.0%) |
| **Fees, scholarship and debtor combined with the approval rate** (for example "fees paid × approval rate") | KNN | 75.8% → 76.6% |
| **Manhattan distance** instead of Euclidean | KNN | about +1.3 |
| **Alpha near 1** for the MLP (it punishes large weights) | MLP | 73.7% at alpha 0.01, 77.3% at alpha 1 |
| **Giving KNN and MLP all the features**, not the Genetic Algorithm's choice | KNN, MLP | MLP 75.6% → 77.3%, KNN 75.1% → 77.1% |

Notes on this table:
- The project uses **17 new features** in all: the 4 we already had (approval rate per semester, grade change, total units approved) and the 13 in the two feature rows above. The research also tested one more, passes per evaluation. The pipeline does not use it.
- The KNN figures above 76.6% (the 77.1% in the last row) were measured with extra column weights in KNN's distance. Those weights were left out of the project. Without them KNN gets 76.5%. See "What did not help".

Why these work, in one line each:
- **One-hot:** a course code is a name. Label encoding tells the MLP that course 12 is "bigger" than course 3, which is false. One-hot gives each course its own yes/no column.
- **Ratios and flags:** KNN only measures distances. It cannot work out "passed 5 of 6" by itself, so we give it the ratio directly.
- **All features for KNN and MLP:** the Genetic Algorithm chooses features for the Decision Tree. What suits a tree does not suit the other two.

## Results after the changes

**Research numbers** (30 checks on 3,008 students):

| Model | Before | After | Enrolled students found |
|---|---|---|---|
| MLP | 74.8% | **77.3%** | 19% → 39% |
| KNN, as applied (no column weights) | 73.3% | **76.5%** | |
| KNN with the column weights we left out | 73.3% | 77.1% | 27% → 39% |
| Decision Tree | 75.4% | **75.8%** | 38% (no change) |
| The three voting together | – | 77.4% | 38% |

The research then checked its own best models on the locked test group, once, after everything above was decided. These models had slightly different settings from the final pipeline, and KNN had the column weights:

| Model | Test group (531 students), research models |
|---|---|
| MLP | 81.2% |
| KNN | 78.7% |
| Decision Tree | 78.3% |
| The three voting together | 80.0% |

**Pipeline numbers** (what `pipeline.py` gives after the changes were applied, and what we report):

| Model | Cross-validation, tuned (5 checks on the train group) | Validation group | Test group | Enrolled students found on the test group |
|---|---|---|---|---|
| MLP | **77.7%** | 76.1% | **80.0%** | 45 of 95 (47%) |
| KNN | 76.3% | 75.9% | 78.7% | 34 of 95 (36%) |
| Decision Tree | 75.3% | 76.3% | 77.8% | 27 of 95 (28%) |

Every model scores 2 to 4 points higher on the test group than in cross-validation, the old models too. That is this particular group being a little easier. It is why we say "about 77% on new students" and not "80%".

We checked that this is luck and not a mistake:
- No student in the test group is a copy, or a near copy, of a student the models learned from.
- We made 100 to 200 other random groups of 531 students out of the 3,008 and scored the same models on each. The averages were 77.1% (MLP), 77.2% (KNN) and 75.7% (tree), moving about 1.5 points up or down between groups. For the tree, 1 group in 15 was as easy as our test group. For the research MLP, only the single best group out of 100 matched its 81.2%. (The KNN in this check had the column weights.)

## What did not help

All of these were measured. None gave a gain bigger than luck.

**Genetic Algorithm**
- The Genetic Algorithm does not raise the tree's accuracy on new students: 75.6% without it, 75.2 to 75.6% with it.
- Its own score is too high by about 3.5 points. In the research that score was 79.7%. In the final pipeline it is 79.1%, against 75.3% for the tuned tree in cross-validation. It tries 3,000 feature sets on the same 531 validation students and keeps the luckiest one. This is still exactly what the project asks for; we just should not call 79.1% the tree's accuracy.
- Variants tried: a bigger or smaller population, more mutation, a penalty per feature, a pruned or shallower tree as the fitness model, running it 5 times and keeping the features chosen most often, running it on one-hot columns or on the new features. No gain.
- A Genetic Algorithm scored by KNN instead of the tree: 76.1%, worse than giving KNN everything.

**Decision Tree**
- Much wider tuning (pruning with `ccp_alpha`, `min_samples_split`, `max_leaf_nodes`, `max_features`, 300 random tries): 74.0 to 75.9%. The widest search was the worst, because with many settings it starts fitting luck.
- New features, one-hot, target encoding: no change. A tree already handles codes by splitting.

**KNN**
- **Tried, small, left out: column weights.** Counting the money columns (fees, debtor, scholarship) double in KNN's distance, and the parents' columns half, moved KNN from 76.5% to 77.1%. The gain is small and partly luck, because the weights were chosen by looking at the same checks. We left it out so that KNN stays simple to explain: every column counts the same.
- Other scalers (MinMax, robust, ranks), capping extreme values: no change. No scaling at all loses 2 to 4 points.
- Any K from 15 to 60 gives the same accuracy. Equal votes and distance-weighted votes too.
- PCA (squeezing the columns into fewer) hurts.

**MLP**
- Bigger or smaller networks, two layers, tanh, other solvers, early stopping: all within 0.3 points.
- Averaging 5 to 8 MLPs with different random starts: +0.3, not worth the extra explaining.

**Data cleaning**
- Other ways to fill gaps (average, filling from similar students, flags for "was missing"), age groups, logs of counts: no change.
- Comparing a student with the average of their course: no change.

**The Enrolled group**
- Giving Enrolled more weight, or copying Enrolled students in the training data, finds more of them but costs accuracy: up to 46% found at no real cost, 50% found costs about 1 point, 63% found costs about 5 points. Kaggle scores accuracy only, so we leave it.

**Combining the models**
- Voting (averaging the three models' probabilities) and stacking (a small model that learns how to combine them): 77.4%, the same as the MLP alone.

## What we recommended, and what was applied

The recommendation was: keep the structure of the project, improve the preparation. Not a restart. All five points were applied on 2026-12-09, with one difference in point 3.

1. **Preparation:** the new features were added (17 in all), and a second, one-hot version of the data is made for KNN and MLP. The Decision Tree and the Genetic Algorithm keep the label-encoded version, as the project asks.
2. **Genetic Algorithm:** unchanged. Its features are used by the Decision Tree only. We say clearly that 79.1% is what the Genetic Algorithm optimised, not the tree's final accuracy.
3. **KNN and MLP:** they use all 143 columns of the one-hot version, tuned by grid and random search as before. Only the MLP's alpha choices were centred on what worked. **The difference:** KNN's extra column weights were not applied, to keep KNN simple to explain.
4. **Kaggle:** the MLP predicts, as the best model in cross-validation.
5. **What we report:** for each model the cross-validation accuracy, the validation accuracy and the test accuracy, as before. The MLP's 80.0% on the test group reaches 80%. We add one honest sentence: on new students we expect about 77%.

## Questions we might get

- **Why is the accuracy not higher?** "The Enrolled students are in between graduates and dropouts, and after two semesters the data cannot tell many of them apart. We checked with stronger models that we are not allowed to submit, and they stop at 77 to 78% too."
- **How do you know 77% is the limit and not your mistake?** "Four very different kinds of model all stop at the same place, and a mix of eight models gains less than one point."
- **Your test accuracy is 80.0%. Why do you say 77%?** "The test group has 531 students, so luck moves the score by about 2 points. Every model we tried scores higher on that group than in cross-validation, so it is a slightly easy group. Cross-validation over 30 checks is the steadier number."
- **What improved the accuracy most?** "Better preparation, not bigger models. One-hot encoding gave the MLP 1.3 points, and ratio features gave KNN almost 4."
- **Why do KNN and MLP not use the Genetic Algorithm's features?** "The project lets us share them but does not require it. We measured it: the tree's features cost the MLP 1.7 points and KNN 2 points."
- **Did the Genetic Algorithm help?** "It gives the tree a much smaller set of features with the same accuracy, so the tree is simpler to read. It does not make it more accurate on new students."
- **Why did you not use the column weights for KNN, if they helped?** "The gain was about half a point, and part of it is luck. Without them, every column counts the same in KNN's distance, which is simpler to explain."
- **Why not make the models find more Enrolled students?** "We can, but each extra Enrolled student found costs more than one wrong Graduate or Dropout, and the score is accuracy."
- **Did you use the test group to choose anything?** "No. Every choice was made with cross-validation on the other 3,008 students. The test group was scored once at the end."

---

# Round 2 (research of 2026-12-09, second pass)

**Status:** research only. Nothing in the project was changed. This section records what a second, wider search found, so we can answer "did you try X?" in the discussion.

## The short answer of round 2

- We looked again for ways to reach 80%, in five new directions, with about 600 variants in all.
- **80% is not reachable as an honest expectation.** The single models stay where they were: MLP 77.5%, KNN 76.4%, Decision Tree 76.0%.
- The most that the three allowed model types can do together is **about 78.0%** (honest range 77.3 to 78.6%). That needs either 210 models averaged, or 10 MLPs plus 19 more features. Both are about half a point above the single MLP, which is at the edge of what we can measure.
- **Why 80% is out of reach:** about 45% of the students passed some, but not all, of their 2nd-semester units. In that group the three classes are almost equally common (30% Dropout, 31% Enrolled, 39% Graduate) and every model scores only 64 to 67%. Everyone else is already predicted at about 86%. To reach 80% overall, the middle group would need about 72%, and nothing we tried moved it by more than 1.5 points.
- One measuring mistake from round 1 was found and fixed (see "A trap in the MLP"). It does not change the project's results.

## How round 2 was measured

The same way as round 1: the 3,008 train and validation students, split into 5 parts, repeated 3 to 6 times, everything learned inside each check. The 531 test students were not used at all. Two things were stricter this time:

- Every idea that looked good had to win again on **new shuffles that had not been used to pick it**.
- A separate reviewer (the "critic") checked the two best ideas for leakage, measured them again on three more shuffles, and tried to prove the claims wrong.

Because about 600 variants were compared on the same students, the best one always looks a little better than it is. We count a gain only at 0.5 point or more on new shuffles.

## A trap in the MLP (found in round 2)

scikit-learn's MLP learns from the students in batches of 200. Its alpha penalty (the one that punishes large weights) is applied once per batch and divided by the number of students in that batch. When the number of students leaves a very small last batch, that batch gets a penalty far too strong.

- The research checks train on 2,406 students: 12 batches of 200 and a last batch of **6**. That last batch got a penalty 33 times too strong. The same MLP scored 75.1% this way and 77.4% with equal batches.
- So round 1's research numbers for the MLP were distorted. Its advice "alpha near 1" was measured with this distortion. Measured cleanly, **the best alpha is 2 to 3, which is exactly what the pipeline's own tuning chose** (alpha 2).
- **The project's results are not affected.** The pipeline trains on 1,981 or 1,982 students in cross-validation (last batch 181), 2,477 for the test group (last batch 77) and 3,539 for Kaggle (last batch 139). None of these is small. The reviewer confirmed this from scikit-learn's source code and by experiment.
- Worth knowing: an MLP trained on exactly the 3,008 train and validation students would have a last batch of 8 and would lose about 2 points. The project never does this.
- In round 2 every MLP was measured with equal batch sizes.

Corrected research numbers (30 checks, several shuffles):

| Model | Round 1 said | Measured cleanly in round 2 |
|---|---|---|
| MLP (the pipeline's settings: 64 tanh, alpha 2) | 77.3% (other settings) | **77.5%** |
| KNN (K = 17, Manhattan) | 76.5% | **76.4%** |
| Decision Tree (depth 5, 10 per leaf) | 75.8% | **76.0%** |
| Averaging 5 to 10 MLPs with different random starts | +0.3 to +0.6 | **+0.1 to +0.3 (luck)** |

## What was tried in round 2

| Direction | What was tried | Variants | Result |
|---|---|---|---|
| 1. Who is misclassified, and new features | 13 groups of new features (50 columns): the course's usual number of units and "on track", exam attempts per passed unit, 2nd-semester drop-off, credited units, the period (year) the student belongs to, distance from the typical graduate of the same course, course x approval rate, age x approval rate, and more | 19 feature sets x 3 models | Each group alone: luck (−0.4 to +0.3). The best set (19 columns) gives the MLP **+0.4**, measured 6 times on new shuffles. Under our 0.5 line. KNN gains nothing, the tree gets slightly worse |
| 2. Changing the shape of the problem | Two steps (Dropout or not, then Graduate or Enrolled), one-vs-rest, one-vs-one, ordered classes (Dropout < Enrolled < Graduate), a separate model per kind of student, KNN on the MLP's hidden layer, the tree decides the easy students and the MLP the rest, adjusted probabilities | about 160 | **Nothing.** The best look on the first shuffle (+0.65) became −0.2 and +0.1 on new shuffles |
| 3. Many copies of the allowed models | 10 to 300 trees on random samples of students ("bagging"), KNNs on random groups of columns, 5 to 20 MLPs averaged, weights chosen by the data, a model that learns to combine the others ("stacking") | about 147 | Bagged trees: 77.2% (one tree: 76.0%), still under the MLP. KNN copies: no gain. **10 MLPs + 100 trees + 100 KNNs averaged: 78.0 to 78.1%, +0.5 to +0.6**, confirmed on 5 shuffles |
| 4. Damaged data | Rebuilding damaged cells from the other columns, predicting missing values with a model, other garbage rules (sign errors, keeping ages 81 to 85), "missing" as its own category, removing students whose label disagrees with their neighbours | 42 x 3 models | **Nothing.** See "Why better cleaning cannot help" |
| 5. Settings and ideas from outside | MLP sizes from 8 to 256, solvers, batch sizes, early stopping, few training rounds; KNN on fewer columns; numeric columns cut into bins, rank transforms, noisy copies of students, blended students ("mixup"), softened labels | 149 | **Nothing.** Best +0.3 on new shuffles. Early stopping, mixup and softened labels make it worse |
| Reviewer's extra | 10 MLPs averaged, each using the 19 extra columns of direction 1 | 3 | **78.2%, +0.7.** The best result of the round with allowed models. The 19 columns were picked on these same students, so the true gain is likely smaller |

## Why 80% is out of reach (the evidence)

1. **The middle group.** 1,340 of the 3,008 students passed some but not all 2nd-semester units. Their classes are 30 / 31 / 39%. Accuracy there: MLP 66.0%, KNN 64.1%, tree 64.1%, the 210-model mix 67.2%. All other students: 85.6 to 86.8%.
2. **The easy half is already decided by simple rules.** For "passed no 2nd-semester unit" and "passed every 2nd-semester unit" (1,551 students) all three models do the same as "always say the most common class": 94% and 86%.
3. **Students who look the same have different outcomes.** 72% of students have a "twin" (same course, same units enrolled and passed in both semesters, same fees, debtor and scholarship). Among pairs of twins, 23.6% have different labels. No model can get both right.
4. **Every model fails on the same students.** One in ten students is predicted wrongly by six different kinds of model, in every repeat (155 Enrolled, 123 Dropout, 22 Graduate). The three allowed models agree on 80.5% of students; where they disagree, the best one is right only half of the time.
5. **The errors are about Enrolled.** 74% of the MLP's errors involve Enrolled: half are Enrolled students called Graduate or Dropout, a quarter are others called Enrolled.
6. **More data would help a little, not enough.** With 25 / 50 / 75 / 100% of the learning students the MLP scores 74.0 / 76.5 / 76.9 / 77.5%.
7. **Nothing is left in the columns.** A strong model given the MLP's answer plus every column, to find what the MLP missed, gains only 0.25 point.

## Why better cleaning cannot help

- 39% of students have at least one damaged cell (missing or garbage). The models are **not** less accurate on them: MLP 77.7% on damaged students, 77.1% on clean ones.
- The columns that decide the outcome were never damaged: units approved in both semesters have 0 missing and 0 garbage values.
- A simulation (damage clean students on purpose, fill them our way, compare) shows that perfect repair of every damaged cell would gain at most **0.1 point**.
- The garbage is not sign errors or misplaced decimals beyond the "10 times too big" grades we already repair. Negative grades are 2 to 9 in absolute value, below the pass mark of 9.5, so they are not real grades with a minus sign.
- There are no exact duplicate students.
- Removing students whose label disagrees with their neighbours costs 1 to 3 points: it removes mostly Enrolled students, who are real.

## The two results above the line, and what they would cost

| Option | Research accuracy | Honest gain | Cost |
|---|---|---|---|
| Today: one MLP | 77.5% | – | – |
| A. 10 MLPs + 100 trees + 100 KNNs, probabilities averaged | 78.0 to 78.1% | about +0.4 expected on new students (range 0 to +0.8) | 210 models. 100 trees on random samples is close to a "random forest", which the project does not list. It finds fewer Enrolled students (36 to 37%, was 39%). The notebook, pipeline, both reports and the decisions file all need a new section |
| B. 10 MLPs averaged, with 19 more features | 78.2% | about +0.4 to +0.7 (the features were picked on the same students, so likely the low end) | 19 more features to explain, of which several are learned from the train group (the course's usual load, the typical graduate of a course, the outcome share of the student's period). Still "an MLP", but ten of them |

What half a point means in practice: on Kaggle's 885 students it is about 4 students. On the public leaderboard (about 442 students) luck moves the score by about 2 points up or down, so **a half-point gain cannot be seen there**. A true 78% model can show anything from about 74.5% to 81.5% on a group of 531.

## Recommendation of round 2

**Keep the project as it is.** The three single models are at their limit, the reason is in the data, and we can now show that with numbers. Options A and B are real but small, cannot be seen on the leaderboard, and make the work harder to explain.

If the team still wants the extra half point for Kaggle only, option A can be added as a fourth result called "all three models combined", with the three single models still reported on their own. That is a choice for the team; it is not needed for the requirements.

One optional safety step, with no effect on today's numbers: give the MLP a fixed batch size that never leaves a tiny last batch, so that the trap above can never appear if the number of students changes.

## More questions we might get (round 2)

- **Did you try combining many models?** "Yes. 10 MLPs, 100 trees and 100 KNNs averaged reach about 78.0%, half a point above one MLP. We kept the single models because the gain is at the edge of what can be measured and it needs 210 models."
- **Did you try predicting in two steps, Dropout first and then Graduate or Enrolled?** "Yes, and ordered classes and a separate model per kind of student. All give the same accuracy as the plain MLP. The two-step version finds a few more Enrolled students (42%, was 38%) at the same accuracy."
- **Would better cleaning of the damaged values help?** "No. The models are just as accurate on damaged students as on clean ones, and the most important columns were never damaged. Perfect repair would gain at most 0.1 point."
- **Where do the errors come from?** "From students who passed some but not all of their 2nd-semester units. They are 45% of the students, the three outcomes are almost equally common among them, and every model gets about 65% there. The others are predicted at 86%."
- **How do you know no better model exists?** "Among students with the same course, the same units passed and the same fee status, about one pair in four has different outcomes. And one student in ten is predicted wrongly by six different kinds of model."
- **What was the MLP batch problem?** "scikit-learn applies the alpha penalty per batch. A last batch of only 6 students got a penalty 33 times too strong and cost 2 points in our research checks. The pipeline's own group sizes do not have this problem; we checked."

Research scripts and detailed tables of round 2: `Phase 2\research\round2` (round 1 is in `Phase 2\research\round1`; start with `Phase 2\research\README.md`) (`E2_`, `F2_`, `G2_`, `N2_`, `W2_` and the reviewer's `K2_results.md`).
