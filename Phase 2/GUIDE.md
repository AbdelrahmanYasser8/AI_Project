# Phase 2 study guide

This guide helps each of us understand and explain our part of Phase 2. You don't need to have followed the work.

**How to use it:**
1. Everyone reads Part 1, "The whole story in short".
2. Then read your own section in Part 2.
3. Open the Colab notebook `Phase_2.ipynb` next to the guide, and find the sections it points to. The notebook is the main thing we hand in and present.
4. Do the small exercise at the end of your section.
5. Explain your part to another member without notes.

| Member | Model | Other job | Section |
|---|---|---|---|
| Mohamad Muhannad | Decision Tree | Genetic Algorithm | 2 |
| Youssef Mohamed | Decision Tree | Data split | 3 |
| Abdelrahman Yasser | KNN | Tuning method | 4 |
| Aly Ayman Fathy | MLP | Final comparison | 5 |
| Basel Baligh | MLP | Kaggle predictions | 6 |

Mohamad and Youssef share the Decision Tree, so it is explained once, in section 2. Aly and Basel share the MLP, so it is explained once, in section 5. Both members still need to know all of their model.

Every number in this guide comes from running the notebook, from running the exercises in this guide, or from our own measurements. The Kaggle rules come from `PLAN.md`.

**"In our careful measurement"** means: we did the cross-validation (explained below) 8 times with the train group, shuffled differently each time, and took the average. "In our earlier research" points to `ACCURACY-RESEARCH.md`.

**The numbers changed on 2026-12-15,** because the preparation became simpler. If you learned the old ones, read your section again.

---

## 1. The whole story in short (everyone)

### What we predict

For each student, we predict how their studies ended: **Graduate**, **Dropout** or **Enrolled** (still studying after the normal time).

Phase 1 cleaned the data. Each student now has 44 facts about them, such as their age or how many subjects they passed. A fact like this is called a **feature**. 36 of them came with the data, and we calculated 8 more from them, such as the share of subjects passed.

Phase 2 trains **models**. A model is a program that learns a pattern from students whose result we know, and then predicts the result of new students.

### Words you need

- **Accuracy:** the share of students a model gets right. 80% means 8 out of 10.
- **The three groups:** Phase 1 split our 3,539 labelled students into three groups:
  - **Train** (2,477 students, 70%): the models learn from them.
  - **Validation** (531 students, 15%): the Genetic Algorithm uses them to choose the Decision Tree's features.
  - **Test** (531 students, 15%): used only at the end, for the fair final score.
- **Settings (hyper-parameters):** choices we make before a model learns, such as how deep a tree may grow. The model doesn't learn them by itself.
- **Tuning:** trying many combinations of settings and keeping the best one.
- **Cross-validation:** a fair way to score settings using only the train group. Split it into 5 parts, learn from 4 and check on the 5th. Do this 5 times, so every part is checked once, and take the average.
- **Overfitting:** when a model memorizes the students it learned from, odd cases included, instead of the general pattern. It then looks great on those students and does worse on new ones.
- **Code column:** a column where the number is a name, not an amount. Course is one: course 12 is not "more" than course 3. We have 9 code columns.
- **Label encoding:** a code column stays one column, and its codes are renumbered 0, 1, 2 and so on.
- **One-hot encoding:** every code gets its own column, holding 1 for "yes" and 0 for "no". For example, a student in course 9500 has 1 in the column `Course_9500` and 0 in the columns of all the other courses.

### Two versions of the data

Phase 1 prepares the same students in two ways. Only the code columns differ:

| Version | Code columns | Columns | Who uses it |
|---|---|---|---|
| **Label version** | Label encoding | 44 | The Genetic Algorithm and the Decision Tree |
| **One-hot version** | One-hot encoding | 134 | KNN and the MLP |

Why two? A Decision Tree handles label encoding well: it can cut a code column in several places to separate the codes. KNN and the MLP do sums with the numbers, so a false order such as "course 12 is bigger than course 3" can mislead them. One-hot removes that false order. It makes the MLP better. KNN scores about the same either way, and we give both the same data to keep things simple. The project also asks for label encoding, so the tree and the Genetic Algorithm keep it.

### The steps

1. **Load the split.** We reuse the same three groups as Phase 1.
2. **Choose the tree's features.** A **Genetic Algorithm** searched the label version for a good set of features. It kept **12 of the 44**. The Decision Tree uses these 12. KNN and the MLP use all 134 columns of the one-hot version. The 12 features were chosen for a tree, and we measured that they make the MLP worse.
3. **Tune.** For each model, we tried many combinations of settings and scored each one with cross-validation.
4. **Train three models:** a **Decision Tree**, **KNN** and an **MLP** (a small neural network).
5. **Compare.** We scored the three tuned models on the test group.
6. **Kaggle.** Kaggle is the competition website that scores our predictions. It gave us a separate file, `test.csv`, with 885 students whose results are hidden. We predicted them and saved `submission.csv`.

Don't mix up the two "tests": the **test group** is our own 531 students with known results, and `test.csv` is Kaggle's 885 students with hidden results.

### The results

| Model | Cross-validation, default settings | Cross-validation, tuned | Validation group | Test group |
|---|---|---|---|---|
| Decision Tree | 68.7% | 76.1% | 77.4% | 77.0% |
| KNN | 73.0% | 75.7% | 74.2% | 76.3% |
| MLP | 73.2% | **77.4%** | 75.9% | **80.0%** |

- Tuning helped every model.
- **The MLP is the best model.** It is first in cross-validation and first on the test group, where it got 425 of 531 students right. The Decision Tree is second and KNN third, both times.
- For comparison, always answering "Graduate" gets 49.9%. So the models learned a lot.
- All three models find graduates and dropouts much more easily than **enrolled** students.

### 80.0% on the test group, about 77% expected on new students

Everyone should be able to say this:

- Every model scores 0.6 to 2.6 points higher on our test group than in cross-validation. So this group of 531 students is a little easier than average. That is luck, not a mistake.
- 80.0% is a real result, and we report it. But on new students, such as Kaggle's, we expect **about 77%**.
- We also tried stronger models that the project does not allow us to hand in. They stop at 77 to 78% too. So the limit comes from the data: many Enrolled students look just like graduates or dropouts.
- **Kaggle confirmed it:** our `submission.csv` scored **77.65%** on the public leaderboard (344 of 443 students).

Section 5 explains this in more detail.

### Why Kaggle uses the MLP

Before we looked at the test group, we wrote down a rule: **the Kaggle model is the one with the best cross-validation accuracy.** That is the MLP, with 77.4% against the Decision Tree's 76.1% and KNN's 75.7%.

Why not just pick the test winner? If we choose a model *because* of its test score, that score is no longer a fair check. This time both ways pick the same model, the MLP.

### How we raised the accuracy

Everyone should know this, because "what did you do to improve it?" is a likely question. The full story is in `Accuracy_Improvement_Report.pdf`, which we hand in.

Our first working version (8 December) gave all three models the same 11 features chosen by the Genetic Algorithm, with label encoding only. Its best model was the Decision Tree, with 76.4% in cross-validation. We then changed **the preparation of the data, not the models**:

| What we changed | Why | Effect |
|---|---|---|
| 8 new features, such as the share of subjects passed | KNN only measures distances. It can't work out "passed 5 of 6" by itself | KNN 70.2% → 75.0% |
| A one-hot version of the data for KNN and the MLP | A course code is a name, not an amount | MLP 76.1% → 77.2% |
| KNN and the MLP use all 134 columns, not the tree's 12 | The Genetic Algorithm picks what suits a tree | MLP 74.7% → 77.2% |
| A strong alpha for the MLP (up to 3) | With 134 columns the network memorizes unless alpha punishes large weights | MLP 71.4% → 77.2% |
| Tuning every model | Default settings overfit, the tree most of all | Tree 68.7% → 76.1% |

Measured fairly, by repeating cross-validation 30 times, the **MLP went from 74.8% to 77.3%**, KNN from 73.3% to 76.5% and the tree from 75.4% to 75.8%. The MLP became our best model, so it took over the Kaggle predictions from the tree.

What did **not** help: wider tuning of the tree, other versions of the Genetic Algorithm, bigger networks, better repair of damaged values, and averaging many models. The last one gained about half a point in cross-validation, but every such file we uploaded to Kaggle scored the same as or lower than our single MLP.

### Where to look

`Phase 2/Phase_2.ipynb` has 8 sections, one per step. Colab is Google's free website for running notebooks. To run it, open the notebook in Colab, and in the *Files* panel on the left upload the files the notebook's first cell lists. They are the prepared files from the `outputs` folder of our project (the label version: `train_ready.csv`, `validation_ready.csv`, `test_ready.csv`, `kaggle_ready.csv`; the one-hot version: `train_onehot.csv`, `validation_onehot.csv`, `test_onehot.csv`, `kaggle_onehot.csv`) and `sample_submission.csv` (from Kaggle). Then choose *Runtime > Run all* in the top menu, which runs every cell from top to bottom. It takes a few minutes.

---

## 2. Mohamad Muhannad: Decision Tree and Genetic Algorithm

### Your model: the Decision Tree (also Youssef's)

**What it is.** A Decision Tree asks one yes/no question after another until it reaches an answer. For example: "Did the student pass more than a certain share of their 2nd-semester subjects?" If yes, it asks another question. If no, a different one. At the end of each path is an answer: Graduate, Dropout or Enrolled.

**How it learns.** At each step, it tries every feature and every cut point, and picks the question that separates the three groups best. "Best" means the groups after the question are as **pure** as possible, so that each one is mostly one result. Two ways to measure how mixed a group is:
- **Gini:** roughly, the chance of picking two students at random from the group and finding different results.
- **Entropy:** the same idea as Gini, with a slightly different formula.

**The settings we tuned (grid search, 80 combinations):**
- `criterion`: Gini or entropy.
- `max_depth`: how many questions it may ask in a row (3, 4, 5, 6, 7, 8, 10 or no limit).
- `min_samples_leaf`: the fewest students an answer may be based on (1, 5, 10, 20 or 40).

**The winner:** entropy, at most 5 questions in a row, at least 5 students per answer. The tuned tree has 30 answers (end points).

**Which data it uses.** The label version, and only the 12 features the Genetic Algorithm chose (see below).

**Our numbers:**
- Default settings (Gini, no depth limit, 1 student per answer): 68.7% in cross-validation.
- Tuned: 76.1% in cross-validation, 77.4% on validation, 77.0% on test.
- One feature does most of the work: **2nd sem approval rate** counts for 69.9% of how the tree separates students. It is a feature we made: the share of their 2nd-semester subjects the student passed. Next come Course (10.0%), subjects passed in the 1st semester (6.6%), tuition fees up to date (6.3%) and age (2.7%).
- The tuned tree does not use 3 of its 12 features at all: subjects credited in the 1st semester, mother's occupation and gender. With only 5 questions in a row, it has no room for them.

**Why depth matters (the overfitting chart).** The notebook trains a tree for every depth from 1 to 15.
This chart uses default settings except for the depth, so its numbers differ a little from the tuned tree's.
- At depth 5, it gets 77.9% of the students it learned from right, and 75.4% of new students in cross-validation.
- At depth 15, it gets 96.1% of the students it learned from right, but only 68.9% of new students.

A deeper tree learns the odd cases of its own students by heart. That is overfitting. A limited depth wins.

**What we tried that did not help.** In our earlier research, a much wider tuning of the tree (more settings, 300 random tries) was worse, not better. One-hot encoding does not help the tree either: 73.8%, against 74.5% with label encoding and the same 44 features.

### Your other job: the Genetic Algorithm

**The problem.** With 44 features, there are about 18 million million possible sets of features (2 to the power 44). We can't try them all. Some features don't help, and many say the same thing twice.

**The idea.** A Genetic Algorithm copies evolution. Each set of features is written as 44 yes/no values, one per feature: yes means "use it". Think of these as the set's genes.

1. **Population:** start with 100 random sets.
2. **Fitness:** score every set. We train a Decision Tree (depth 5) on those features, with the train group, and measure its accuracy on the validation group. When two sets score the same, the one with fewer features wins.
3. **Selection:** to pick a parent, take 3 sets at random and keep the best one.
4. **Crossover:** a child takes each feature's yes or no from one of its two parents, at random.
5. **Mutation:** each yes or no has a 1 in 44 chance to flip. This brings in new ideas, so the search doesn't get stuck.
6. **Elitism:** the best 2 sets always survive to the next generation unchanged.
7. Repeat for **30 generations**.

We wrote this ourselves, without a library, so that every step is visible.

**Our numbers:**
- It tried 2,972 different sets.
- The best set's validation accuracy went from 77.4% in the first generation to **79.8%** in the last one. It climbed in small steps: 78.5% from generation 4, 79.3% from generation 8, 79.8% from generation 14.
- It chose **12 of 44 features:**
  - 9 that came with the data: age at enrollment, subjects credited in the 1st semester, subjects passed in the 1st semester, evaluations in the 2nd semester, GDP, course, mother's occupation, tuition fees up to date and gender.
  - 3 that we made: 2nd sem approval rate, Scholarship x approval rate and Debtor x approval rate.

**Why 79.8% is not the tree's accuracy.** The Genetic Algorithm tried about 3,000 sets on the same 531 validation students and kept the one that scored best. Among so many tries, the winner is partly the luckiest one for exactly these students. So 79.8% is about 4 points too high. The tree's fair scores are 76.1% in cross-validation and 77.0% on the test group.

**Did the Genetic Algorithm help?** Yes, a little. In our careful measurement the tree got 74.5% with all 44 features and 75.7% with the 12 chosen ones. Part of that 1.2 points can be luck, so don't promise more than that. It also gives a smaller tree to explain: 12 features, not 44. And it is exactly what the project asks for.

**Who uses its features.** Only the Decision Tree. The Genetic Algorithm scores every set with a Decision Tree, so it finds what suits a tree. We measured what happens when the other two use the tree's 12 features: the MLP loses about 2.5 points, and KNN stays the same (75.0%). So the MLP needs all 134 columns of the one-hot version, and KNN gets the same data to keep things simple.

**Where to look:** notebook, section 2 (and section 4 for the tree).

### Questions you might get

- **What is a Genetic Algorithm?** "A search that copies evolution. It starts with random sets of features, keeps the best, mixes them, makes small random changes, and repeats."
- **What are fitness, crossover and mutation?** "Fitness is a set's score: the validation accuracy of a Decision Tree trained on those features. Crossover makes a new set by taking each feature's yes or no from one of two good sets. Mutation randomly flips a few of them, so the search doesn't get stuck."
- **Why did it leave out the semester grades?** "The features it kept already say almost the same thing: the share of subjects passed in the 2nd semester, and the subjects passed in the 1st. A feature that was left out isn't always useless."
- **Is 79.8% the accuracy of your tree?** "No. It is the best score the Genetic Algorithm found on the 531 validation students. It tried about 3,000 sets on the same students and kept the luckiest, so that number is about 4 points too high. The tree's fair scores are 76.1% in cross-validation and 77.0% on the test group."
- **Did the Genetic Algorithm help?** "Yes, a little. The tree went from 74.5% with all 44 features to 75.7% with the 12 chosen ones, though part of that can be luck. The tree is also simpler to read."
- **Why do KNN and MLP not use the Genetic Algorithm's features?** "The project lets us share them but does not require it. We measured it: the tree's features cost the MLP about 2.5 points. KNN stays the same with them, so we give it the same data as the MLP."
- **What is overfitting, and how did you avoid it?** "Memorizing the students it learned from instead of the general pattern. A tree with no limits got 68.7% in cross-validation. Limiting it to 5 questions in a row and at least 5 students per answer, with entropy, raised that to 76.1%."
- **What are Gini and entropy?** "Two ways to measure how mixed a group is. The tree picks the question that leaves the least mixed groups. Entropy won for us."

### Exercise: fewer generations

1. In Colab, run the whole notebook once (*Runtime > Run all*).
2. In section 2, change the first line of the code cell from
   `POPULATION, GENERATIONS, PARENT_PICKS, ELITE = 100, 30, 3, 2`
   to
   `POPULATION, GENERATIONS, PARENT_PICKS, ELITE = 100, 5, 3, 2`
3. Choose *Runtime > Run all* again. Running only that cell is not enough, because the later sections already hold the 12 chosen features.
4. Look at section 2's output and chart.

**What to expect:** with only 5 generations, it tries 589 sets, not 2,972. It ends on 19 features, with a best validation accuracy of 78.5%, not 79.8%. The search stopped before it could drop the features it doesn't need. More generations give a smaller set and a slightly higher score.

Remember that the gap between 78.5% and 79.8% is only 7 students out of 531. The clear difference is the number of features: 19 against 12.

5. **Change it back to 30 and Run all again**, so the rest of the notebook shows our real results.

---

## 3. Youssef Mohamed: Decision Tree and data split

### Your model: the Decision Tree (also Mohamad's)

Read "Your model: the Decision Tree" in section 2. You need all of it: how the tree asks questions, Gini and entropy, the three settings we tuned, the winner (entropy, 5 questions, 5 students per answer), which data the tree uses, and the overfitting chart.

### Your other job: the data split

**What it is.** Phase 1 split the 3,539 students of `train.csv` into three groups. Phase 2 reuses exactly the same split. It is **stratified**, which means each group has the same mix of results:

| Group | Students | Dropout | Enrolled | Graduate | What it is for |
|---|---|---|---|---|---|
| Train | 2,477 | 796 | 444 | 1,237 | The models learn from it, and we choose their settings with it |
| Validation | 531 | 170 | 96 | 265 | The Genetic Algorithm uses it to choose the tree's features |
| Test | 531 | 171 | 95 | 265 | The final score |

**Two versions, one split.** Phase 1 saves each group twice: a label version (44 features, for the Decision Tree and the Genetic Algorithm) and a one-hot version (134 columns, for KNN and the MLP). The students in each group are exactly the same in both versions. Only the way the code columns are written differs.

**Why three groups and not one.** It's like an exam. If you study with the exam questions, your mark doesn't show what you really know. A model tested on students it learned from can simply remember their answers. So:
- The **train** group is for learning.
- The **validation** group is for one choice: which features the Decision Tree uses.
- The **test** group is the exam. We only look at it after every choice is final.

**Why the test group is only for the final check.** If we kept checking it and changing things, we would slowly fit our choices to these 531 students. Their score would then look better than it really is.

**Data leakage** is when information from the validation or test students reaches the model while it learns or is tuned. The score then looks better than it really is. We avoided it in three ways:
- Phase 1 split the data **before** cleaning, and learned every fill value, every scaling and the list of one-hot columns from the train group only.
- In Phase 2, the tree's features were chosen with the validation group, and the settings with cross-validation inside the train group. The test group was scored after both were final.
- When we looked for ways to raise the accuracy (see `ACCURACY-RESEARCH.md`), the test group stayed locked away. Every idea was judged on the other 3,008 students only.

**A code the train group has never seen.** `test.csv` has a few codes that no train student has. The code does not fail on them. In the label version such a code becomes -1, which means "unknown". In the one-hot version it shares one column with the rare codes, the ones that fewer than 10 train students have. For Course, that column is called `Course_infrequent_sklearn` (infrequent means rare).

**Why our test score is higher than cross-validation.** Every model scores 0.6 to 2.6 points higher on the test group than in cross-validation. For the tree it is 77.0% against 76.1%. This group of 531 students happens to be a little easier than average. With 531 students, luck alone moves a score by about 2 points. That is one more reason to use the test group only once: the more you look at one small group, the more you fool yourself.

**Where to look:** notebook, section 1, and the overfitting chart in section 4.

### Questions you might get

- **Why not test on the students the models learned from?** "They could simply remember the answers. A fair score needs students they have never seen."
- **What is data leakage?** "Information from the validation or test students reaching the model while it learns or is tuned. The score then looks better than it really is."
- **What does stratified mean?** "Each group keeps the same share of Graduate, Dropout and Enrolled. For example, about half of each group are graduates."
- **Why does a very deep tree do worse?** "It memorizes. At depth 15 it gets 96.1% of its own students right, but only 68.9% of new ones."
- **How does the tree decide?** "It asks one question after another, such as whether the student passed enough subjects, until it reaches an answer."
- **Did you use the test group to choose anything?** "No. Every choice was made with cross-validation on the other 3,008 students. The test group was only the final check. We scored it again when we improved or simplified the preparation, but never chose anything because of its score."
- **Why are there two versions of each group?** "The Decision Tree and the Genetic Algorithm use label encoding, as the project asks. KNN and the MLP use one-hot encoding, which gives the codes no false order. The students and the split are the same in both."

### Exercise: memorizing versus learning

1. In Colab, run the whole notebook once (*Runtime > Run all*).
2. At the end of section 4, click **+ Code** to add a new cell, and paste:

```python
tree_data = data["Decision Tree"]
for name, tree in [("Tuned tree", models["Decision Tree"]),
                   ("Tree with no limit", DecisionTreeClassifier(random_state=SEED).fit(tree_data["train"], y["train"]))]:
    print(f"{name}: students it learned from {tree.score(tree_data['train'], y['train']):.1%}, test group {tree.score(tree_data['test'], y['test']):.1%}")
```

`data["Decision Tree"]` is the data the tree uses: the label version with the 12 chosen features.

3. Run the cell.

**What to expect:**
- Tuned tree: 77.8% of the students it learned from, 77.0% on the test group.
- Tree with no limit: 99.6% of the students it learned from, but only 69.3% on the test group.

The tree with no limit looks almost perfect on its own students and is the worst on new ones. The tuned tree scores about the same on both, which is what a model that learned the general pattern looks like. This is why we need a separate test group: scoring on the train group would have told us the wrong model is best. It is not quite 100% because a few students have the same features but different results.

This exercise looks at the test group only to show the idea. It doesn't change our results. You can delete the cell afterwards.

---

## 4. Abdelrahman Yasser: KNN and the tuning method

### Your model: KNN

**What it is.** KNN means K-Nearest Neighbors. To predict a new student, it finds the K students in the train group who are most similar, and predicts their most common result. That's all. It doesn't build rules. It just remembers the train group and compares.

**"Similar" means a small distance.** Each student is a list of 134 numbers, one per column of the one-hot version. The distance between two students is worked out from the differences:
- **Euclidean distance:** the straight line between two points, like a ruler.
- **Manhattan distance:** add up the difference in every column, like walking city blocks.

**Why scaling matters.** Phase 1 scaled the number columns so that 0 means average, and every column moves by similar amounts. Without scaling, a column with big numbers would decide almost the whole distance. For example, an age near 23 would swamp a share of subjects passed between 0 and 1.

**Why KNN uses one-hot encoding.** Nine of our columns are codes: the number is a name, such as a course number. With label encoding, the courses are numbered 0, 1, 2 and so on. KNN would then think that courses 3 and 4 are "close" and courses 3 and 12 are "far apart". That is false: they are just three different courses.

One-hot encoding fixes it. Every course gets its own column with 1 for "yes" and 0 for "no". Two students in the same course have no difference there. Two students in different courses always have the same difference, whichever courses they are. Codes that fewer than 10 train students have, and codes never seen before, share one column. For Course it is called `Course_infrequent_sklearn` (infrequent means rare).

Be honest about the effect: it does not make KNN better. In our careful measurement KNN got 75.0% with one-hot and 75.2% with label encoding, and that gap is luck. The MLP does gain from it, and we give both the same data.

**Why KNN uses all 134 columns, not the Genetic Algorithm's features.** The Genetic Algorithm chooses features by scoring a Decision Tree, so it finds what suits a tree. We measured it: KNN gets 75.0% with either set, so nothing is lost or gained. We keep all the columns, so KNN and the MLP are compared on the same data.

**What helped KNN most: the new features.** KNN only measures distances. It cannot work out "passed 5 of 6 subjects" by itself, so Phase 1 hands it the share as a ready column. In our careful measurement KNN got 70.2% with no new features, 73.1% with the four made from the semester results, and 75.0% with all 8.

**The settings we tuned (grid search, 64 combinations):**
- `n_neighbors`: K, the number of similar students (1, 5, 9, … up to 61, in steps of 4).
- `weights`: equal votes, or closer students count more.
- `metric`: Euclidean or Manhattan.

**The winner:** K = 13, Manhattan distance, closer students count more.

**Our numbers:**
- Default settings (K = 5, Euclidean, equal votes): 73.0% in cross-validation.
- Tuned: 75.7% in cross-validation, 74.2% on validation, 76.3% on test.
- With K = 1 (Manhattan), it gets only 68.7%. One unusual neighbour can decide the answer.
- A large K hurts only a little: K = 61 still gets 74.5%. Closer students count more, so the far ones add little.
- Manhattan beats Euclidean: the best Euclidean setting got 74.8%.

**What we tried and left out.** In our earlier research we tried making the money columns count double in the distance, and the parents' columns half. KNN gained about half a point, and part of that is luck. We left it out so that KNN stays simple: every column counts the same.

### Your other job: the tuning method

Every model has settings we choose. Tuning means trying combinations and keeping the best. We used two methods:

- **Grid search** tries **every** combination. We used it for the Decision Tree (80 combinations) and KNN (64), because they are fast.
- **Random search** tries **some** combinations, picked at random. We used it for the MLP: 30 of its 150 combinations. The MLP is slower and has more settings, so trying all of them would take too long. Random search usually finds a setting close to the best much faster.

**How each combination is scored: 5-fold cross-validation.** Split the train group into 5 parts (folds). Learn from 4 and check on the 5th. Repeat 5 times, so every part is checked once. The score is the average. The folds are stratified, so each one has the same mix of results.

**Why cross-validation and not the validation group?**
- The Genetic Algorithm already used the validation group to choose the tree's features. Choosing the settings on it too would fit our choices to those 531 students.
- An average of 5 checks on about 495 students each is steadier than one check on 531 students.

**Each model is tuned on its own data.** The Decision Tree is tuned on the label version with its 12 chosen features. KNN and the MLP are tuned on the one-hot version with all 134 columns. The students and the 5 parts are the same for all three.

**Before and after tuning (cross-validation):**

| Model | Method | Combinations | Default settings | Tuned |
|---|---|---|---|---|
| Decision Tree | Grid search | 80 | 68.7% | 76.1% |
| KNN | Grid search | 64 | 73.0% | 75.7% |
| MLP | Random search | 30 | 73.2% | 77.4% |

**More tuning is not always better.** In our earlier research we tried a much wider search for the tree, with more settings and 300 random tries. It was worse. When a search has very many settings to choose from, it starts picking the one that fits the luck of these students. This is why our grids are small.

**The even steadier check.** To see whether an idea really helps, we repeat the cross-validation 8 times with different shuffles and take the average. A gap under half a point counts as luck.

**Where to look:** notebook, section 3 (the `tune` function every model uses) and section 5.

### Questions you might get

- **What does K mean?** "The number of similar students it looks at. It predicts the most common result among them."
- **Why does KNN need scaling?** "It measures distances. Without scaling, a feature with big numbers would decide almost everything."
- **What is the difference between grid and random search?** "Grid search tries every combination. Random search tries some of them, picked at random. We used random search for the MLP because it is slower and has more settings."
- **What is cross-validation?** "We split the train group into 5 parts, learn from 4 and check on the 5th. We do it 5 times, so every part is checked once, and take the average."
- **Why not tune on the validation group?** "The Genetic Algorithm already used it to choose the tree's features. Cross-validation is also steadier than one check on 531 students."
- **Why does KNN use one-hot columns?** "With one-hot, two students in different courses are simply different. With label encoding they would look close or far apart only because of their course numbers, which are just names. The score is about the same either way."
- **Why does KNN not use the Genetic Algorithm's features?** "Those were chosen for a tree. We measured it, and KNN scores the same with them, 75.0%. We give KNN and the MLP the same data, so the comparison is simple."
- **What improved KNN most?** "Better preparation, not a different K. The 8 new features gave KNN almost 5 points."

### Exercise: what happens without scaling

1. In Colab, run the whole notebook once (*Runtime > Run all*).
2. At the end of section 5, click **+ Code** to add a new cell, and paste:

```python
for name, factor in [("Scaled", 1), ("Age 100 times bigger", 100)]:
    line = name + ":"
    for model in ["KNN", "Decision Tree"]:
        table = data[model]["train"].copy()
        table["Age at enrollment"] *= factor
        line += f" {model} {cross_val_score(models[model], table, y['train'], cv=folds).mean():.1%}"
    print(line)
```

Each model gets its own data here: `data["KNN"]` is the one-hot version, and `data["Decision Tree"]` is the label version with the 12 chosen features.

3. Run the cell.

**What to expect:**
- Scaled: KNN 75.7%, Decision Tree 76.1%.
- Age 100 times bigger: KNN **72.6%**, Decision Tree **76.1%**.

Making one column's numbers 100 times bigger lets age take over KNN's distance, and KNN loses about 3 points. The tree doesn't change at all, because it only asks "is age above this point?", and the size of the numbers doesn't matter for that. This is exactly why KNN needs scaling and the tree doesn't.

---

## 5. Aly Ayman Fathy: MLP and the final comparison

### Your model: the MLP (also Basel's)

**What it is.** MLP means Multi-Layer Perceptron. It is a small **neural network**. The 134 columns of the one-hot version go in on one side, pass through **hidden layers** (the layers in between) of **neurons**, and come out as three scores, one each for Dropout, Enrolled and Graduate. The highest score is the prediction.

**What a neuron does.** It takes the numbers coming in, multiplies each one by a **weight**, adds them up, and passes the result through a simple function called the **activation**. The weights are what the network learns.
- **ReLU:** keeps positive results and turns negative ones into 0.
- **tanh:** squeezes any result into the range −1 to 1.

**How it learns.**
1. It predicts the training students with its current weights.
2. It measures its **error** (also called the **loss**).
3. It changes every weight a little, in the direction that makes the error smaller.
4. It repeats until the error stops falling.

The **learning rate** is how big each change is. Too big and it overshoots, too small and it is slow. **Alpha** punishes large weights. That keeps the network simpler, so it memorizes less.

**Why the MLP uses one-hot encoding.** Nine of our columns are codes: the number is a name, such as a course number. A neuron multiplies its inputs by weights. With label encoding, the courses are numbered 0, 1, 2 and so on, and the network is told that course 12 is "four times as much" as course 3. That is false, and it misleads the network.

One-hot encoding gives every course its own column with 1 for "yes" and 0 for "no". Now the network can learn one separate weight for each course. Codes that fewer than 10 train students have, and codes never seen before, share one column. For Course it is called `Course_infrequent_sklearn` (infrequent means rare). In our careful measurement, one-hot raised the MLP from 76.1% to 77.2%.

**Why the MLP uses all 134 columns, not the Genetic Algorithm's features.** The Genetic Algorithm chooses features by scoring a Decision Tree, so it finds what suits a tree. We measured it: with the tree's features the MLP gets 74.7%, not 77.2%. It loses about 2.5 points.

**The settings we tuned (random search, 30 of 150 combinations):**
- `hidden_layer_sizes`: one layer of 16, 32 or 64 neurons, or two layers of 32 then 16, or 64 then 32.
- `activation`: ReLU or tanh.
- `alpha`: 0.1, 0.3, 1, 2 or 3.
- `learning_rate_init`: 0.001, 0.003 or 0.01.

**The winner:** two layers (32 neurons, then 16), tanh, alpha 3, learning rate 0.003.

**Why alpha is so large.** The default alpha is 0.0001. Ours is 3. With 134 columns going in, the network has about 4,800 weights and only 2,477 students to learn from, so it can memorize easily. A strong alpha stops that. In our careful measurement this network got 71.4% with alpha 0.01, 72.7% with alpha 1 and 77.2% with alpha 3. An even larger alpha does not help: 76.5% with alpha 5.

**Our numbers:**
- Default settings (one layer of 100 neurons, ReLU, almost no alpha): 73.2% in cross-validation.
- Tuned: **77.4%** in cross-validation, 75.9% on validation, **80.0% on test**.
- The next four settings in the random search scored between 76.9% and 77.2%. So several settings work about as well.
- While learning, the error fell from 1.40 to about 0.62 over 60 rounds. A round is one pass over all the training students.

**What we tried that did not help.** In our earlier research, bigger or smaller networks, other ways of learning, and averaging several MLPs all stayed within 0.3 points.

### Your other job: the final comparison

**What we did.** Once every choice was final, we scored the three tuned models on the test group. It was never used to choose a feature or a setting.

| Model | Test accuracy | Students right (of 531) |
|---|---|---|
| MLP | **80.0%** | 425 |
| Decision Tree | 77.0% | 409 |
| KNN | 76.3% | 405 |
| Always "Graduate" (no model) | 49.9% | |

**Where each model makes mistakes.** The **confusion matrix** shows, for each real result, what the model predicted. The share each model found correctly:

| Real result | Students | Decision Tree | KNN | MLP |
|---|---|---|---|---|
| Graduate | 265 | 94% (250) | 95% (253) | 92% (245) |
| Dropout | 171 | 74% (126) | 73% (125) | 84% (144) |
| Enrolled | 95 | 35% (33) | 28% (27) | 38% (36) |

All three find graduates easily and struggle with **enrolled** students. Enrolled is the smallest group, and those students are in between: they pass fewer subjects than graduates and more than dropouts. The Decision Tree and KNN mostly mistake them for graduates. The MLP mistakes them for graduates and dropouts about equally. The MLP wins because it finds many more dropouts (144, against 126 and 125) and a few more enrolled students. It pays for that with a few graduates: it finds 245, where the other two find 250 and 253.

**Is the MLP really better?** Probably a little. It is first in cross-validation (77.4%, against 76.1% and 75.7%) and first on the test group, so both checks agree. But the gaps are small. On the test group it got 16 more students right than the Decision Tree and 20 more than KNN. The MLP alone was right for 34 students where the Decision Tree was wrong, and the Decision Tree alone for 18. The Decision Tree and KNN are so close that their order can be luck.

**80.0% on the test group, about 77% expected on new students.** This is the most important point of the comparison, so learn it well.

- *What we see.* Every model scores 0.6 to 2.6 points higher on the test group than in cross-validation:

| Model | Cross-validation, tuned | Test group | Gap |
|---|---|---|---|
| MLP | 77.4% | 80.0% | 2.6 points |
| Decision Tree | 76.1% | 77.0% | 0.9 points |
| KNN | 75.7% | 76.3% | 0.6 points |

- *What it means.* All three score higher, and the older versions of our models did too. So these 531 students happen to be a little easier than average. The MLP was probably also a bit lucky on them. With 531 students, luck alone moves a score by about 2 points.
- *How we checked, in our earlier research.* No test student is a copy of a student the models learned from. We also made 100 to 200 other random groups of 531 students and scored the same models on each. The MLP's average was about 77%, moving about 1.5 points up or down between groups.
- *What we say.* "80.0% on our test group is a real result. On new students we expect about 77%." Cross-validation is the steadier number, because it is an average over several checks. With all 3,539 students, our careful measurement gives the MLP 77.4%.

**Why not higher than about 77%?** We measured stronger models that the project does not allow us to hand in. With all 3,539 students, a random forest and gradient boosting both get 77.8%, against 77.4% for our MLP. In our earlier research, logistic regression, extra trees and a mix of eight models also stopped at 77 to 78%. So the limit comes from the data. Many Enrolled students look exactly like graduates or like dropouts after two semesters, and no column tells them apart.

**Things we tried in our earlier research and left out:**
- *Making the models find more Enrolled students* (giving Enrolled more weight, or copying Enrolled students in the training data). It works, but each extra Enrolled student found costs more than one wrong Graduate or Dropout. Kaggle scores accuracy only, so we left it.
- *Letting the three models vote.* It scored the same as the MLP alone.

**Where to look:** notebook, section 6 (MLP) and section 7 (comparison).

### Questions you might get

- **Which model is the best?** "The MLP. It has the best cross-validation accuracy, 77.4%, and the best test accuracy, 80.0%. The Decision Tree got 77.0% on the test group and KNN 76.3%."
- **Is the difference real or luck?** "The order is the same in cross-validation and on the test group, so the MLP is probably a little better. But the gaps are small: on the test group it got 16 more students right than the tree and 20 more than KNN, out of 531."
- **Your test accuracy is 80.0%. Why do you say 77%?** "The test group has 531 students, so luck moves the score by about 2 points. Every model we tried scores higher on that group than in cross-validation, so it is a slightly easy group. Cross-validation, repeated with different shuffles, is the steadier number."
- **Why is the accuracy not higher?** "The Enrolled students are in between graduates and dropouts, and after two semesters the data cannot tell many of them apart. We checked with stronger models that we are not allowed to submit, and they stop at 77 to 78% too."
- **How do you know 77% is the limit and not your mistake?** "Four very different kinds of model all stop at the same place, and a mix of eight models gains less than one point."
- **What improved the accuracy most?** "Better preparation, not bigger models. One-hot encoding gave the MLP about 1 point, and the new features gave KNN almost 5."
- **Why are enrolled students hard to predict?** "They are the smallest group, and they are in between: they pass fewer subjects than graduates and more than dropouts."
- **Why not make the models find more Enrolled students?** "We can, but each extra Enrolled student found costs more than one wrong Graduate or Dropout, and the score is accuracy."
- **Is 80% good?** "Always answering Graduate gives 49.9%, so the models learned a lot. They still get about one in five students wrong."
- **How does the MLP learn?** "It predicts, measures its error, and changes its weights a little to make the error smaller. It repeats this until the error stops falling."
- **Why does the MLP use one-hot columns?** "A course code is a name. Label encoding tells the network that course 12 is bigger than course 3, which is false. One-hot gives each course its own yes/no column. It raised the MLP from 76.1% to 77.2%."

### Exercise: where do two models disagree?

1. In Colab, run the whole notebook once (*Runtime > Run all*).
2. At the end of section 7, click **+ Code** to add a new cell, and paste:

```python
right = {name: model.predict(data[name]["test"]) == y["test"] for name, model in models.items()}
other = "Decision Tree"
print("Only the MLP right:", (right["MLP"] & ~right[other]).sum())
print(f"Only the {other} right:", (~right["MLP"] & right[other]).sum())
print("Both right:", (right["MLP"] & right[other]).sum())
print("Both wrong:", (~right["MLP"] & ~right[other]).sum())
```

3. Run it. Then change `"Decision Tree"` to `"KNN"` and run it again.

**What to expect:**

| | MLP and Decision Tree | MLP and KNN |
|---|---|---|
| Only the MLP right | 34 | 40 |
| Only the other model right | 18 | 20 |
| Both right | 391 | 385 |
| Both wrong | 88 | 86 |

The models agree on most students. The MLP's lead comes from a few dozen students where it alone is right. Almost 90 students fool both models, and 76 students fool all three. So some students are simply hard to predict from these features. It fits what we saw when we let the models vote: no gain, because they are mostly wrong about the same students.

---

## 6. Basel Baligh: MLP and the Kaggle predictions

### Your model: the MLP (also Aly's)

Read "Your model: the MLP" in section 5. You need all of it: layers and neurons, weights, how it learns from its error, what alpha and the learning rate do, the settings we tuned, why it uses the one-hot version with all 134 columns, and the winner (two layers of 32 then 16 neurons, tanh, alpha 3, learning rate 0.003).

### Your other job: the Kaggle predictions

**What Kaggle wants.** A file `submission.csv` with one row for each of the 885 students in `test.csv`: their `id` and a predicted `Target` (Graduate, Dropout or Enrolled, written as words). Kaggle knows the real answers and scores our accuracy.

**Step 1: choose the model.** The rule, written in `PLAN.md` before the test group was scored, is: **pick the best cross-validation accuracy.**

| Model | Cross-validation, tuned | Used for Kaggle |
|---|---|---|
| MLP | 77.4% | Yes |
| Decision Tree | 76.1% | No |
| KNN | 75.7% | No |

The MLP wins by 1.3 points. It is also the best on the test group, so this time both ways of choosing agree. The rule still matters: choosing by the test group would make its score unfair, because we would be using the exam to make a choice.

**Step 2: train it again on everyone.** The settings are final. So we train a fresh MLP, with the same settings and the same 134 one-hot columns, on **all 3,539** students whose result we know: train, validation and test together. More students to learn from usually means better predictions.

**Step 3: predict and save.**
- The Kaggle students go through the same Phase 1 preparation as everyone else. The MLP reads their one-hot version (`kaggle_onehot.csv`). Its rows are in the same order as `test.csv`.
- A code in `test.csv` that no train student has goes into the shared column for rare codes, such as `Course_infrequent_sklearn`, so the model never meets a column it does not know.
- Inside the code, the results are numbers (Phase 1 turned Dropout, Enrolled and Graduate into 0, 1 and 2). So the model predicts a number for each student, which is turned back into a word (Dropout, Enrolled or Graduate).
- The ids come from Kaggle's `sample_submission.csv`.

**Step 4: check before saving.** The code stops with an error if:
- the file doesn't have exactly 885 rows,
- an id appears twice,
- or a prediction is not one of the three words.

**The result:** 478 Graduate, 273 Dropout and 134 Enrolled.

**What score to expect.** About 77%, not 80%. Our test group is a slightly easy group (section 5 explains how we know). Kaggle's public leaderboard also uses only about 442 of the 885 students, so anything from 73% to 81% can happen by luck. Do not be alarmed by a score a few points under 80%.

**What we got:** **77.65%** on the public leaderboard (344 of 443 students), exactly what we expected. The final ranking uses the other half of the students (the private leaderboard), which is shown only after the competition ends.

**Other files we tried.** Kaggle allows 4 uploads a day, so we also uploaded files that average many models, and files that change only the few students where many models agree against the MLP. None scored higher than 77.65% (the best one tied it). We kept our MLP's file, because it comes straight from the pipeline we hand in.

**Rules to remember:** register on Kaggle as **one team** before submitting. Individual submissions don't count, and the limit is 4 per day.

**Where to look:** notebook, section 8, and the file `Phase 2/submission.csv`.

### Questions you might get

- **Which model made the Kaggle file, and why?** "The MLP. We decided before seeing the test results to pick the model with the best cross-validation accuracy. That is the MLP with 77.4%, ahead of the Decision Tree with 76.1% and KNN with 75.7%."
- **Why not just pick the winner on the test group?** "Then the test score would no longer be a fair check, because we would have used it to make a choice. This time both ways pick the MLP."
- **What score do you expect on Kaggle?** "About 77%. Our test group is a slightly easy group, and the public leaderboard uses only part of the 885 students, so a few points more or less can happen by luck."
- **What did you get on Kaggle?** "77.65% on the public leaderboard, 344 of 443 students. We expected about 77%."
- **Did you try to get a higher Kaggle score?** "Yes. Averages of many models gained about half a point in cross-validation, but none scored higher on Kaggle, and half a point is about 2 students on the public half, which luck can hide. So we kept the MLP from our pipeline."
- **Why train it again on all students?** "The settings are already chosen, so it can now learn from every student whose result we know."
- **How do you know the file is correct?** "The code checks that it has 885 rows, that no id repeats, and that every prediction is Graduate, Dropout or Enrolled. Otherwise it stops."
- **What do alpha and the learning rate do in the MLP?** "Alpha punishes large weights, so the network memorizes less. The learning rate is how big each correction is."
- **Would the Decision Tree have given different predictions?** "Yes, for 118 of the 885 students. The tree predicts more graduates, and fewer dropouts and enrolled students."

### Exercise: what if we had sent the Decision Tree?

1. In Colab, run the whole notebook once (*Runtime > Run all*), so `submission.csv` exists.
2. In section 8, change
   `chosen = comparison["Cross-validation, tuned"].idxmax()` to `chosen = "Decision Tree"`,
   and `"submission.csv"` to `"submission_tree.csv"`, so the real file isn't overwritten.
3. Run that cell. Then add a new cell and run:

```python
print((submission["Target"] != pd.read_csv("submission.csv")["Target"]).sum())
```

**What to expect:**
- The Decision Tree predicts 529 Graduate, 231 Dropout and 125 Enrolled, against the MLP's 478, 273 and 134.
- The second cell prints **118**: the two models disagree on 118 of the 885 students.
- The three checks still pass.

The tree answers "Graduate" more often and "Dropout" less often. That matches the test group, where the tree found 126 of the 171 dropouts and the MLP found 144.

4. **Change both lines back**, so the notebook keeps making the MLP's `submission.csv`.

---

*If a number in Colab differs by a few tenths from this guide, Colab may have a different version of the library. The pattern is what matters.*
