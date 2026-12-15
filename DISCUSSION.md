# Our project, explained simply

Read this before the discussion. You don't need to have worked on the code to follow it.

## What is the project about?

A university in Portugal gave out data about its students: their age, grades, course, whether they paid their fees, and so on. For each student we want to predict how things ended:

- **Graduate:** finished the degree
- **Dropout:** left without finishing
- **Enrolled:** still studying after the normal time

If a university can spot likely dropouts early, it can help them before they leave.

The project has two phases:

- **Phase 1 (done):** understand the data, fix its mistakes and get it ready.
- **Phase 2 (done):** train programs, called models, to make the predictions.

Phase 1 came first because a model that learns from bad data gives bad answers. Phase 2 is explained in "What did we do in Phase 2?" below, and in more detail in `Phase 2/GUIDE.md`.

## What did we start with?

Two tables, with one row per student and 36 facts about each one:

- **train.csv:** 3,539 students. We know how each one ended up, so the models can learn from them.
- **test.csv:** 885 students. Their result is hidden. We predicted it in Phase 2, and Kaggle scores us.

## What did we do?

### Step 1: We looked for problems

- **Empty values.** About a third of the students in train.csv have something missing, such as a grade or their age.
- **Impossible values.** There were 321 across both files, such as an age of 999, or a grade of 1361 when the maximum is 200.
- **Repeated students.** We found none.

### Step 2: We looked for what matters

- **Passing subjects matters most.** In the second semester, graduates passed about 6 subjects on average. Dropouts passed about 2.
- **Paying fees matters too.** 86% of the students who were behind on their fees dropped out. For students who were up to date, it was 24%.

### Step 3: We split the students into three groups

We split train.csv before fixing anything:

| Group | Share | What it is for |
|---|---|---|
| Train | 70% | The models learn from these students |
| Validation | 15% | In Phase 2, we use these to choose the features |
| Test | 15% | We use these only at the end, for the final score |

It works like studying for an exam. If you see the exam questions while studying, your mark doesn't show what you really know. So the models must not learn anything from the last two groups.

### Step 4: We fixed the problems

We didn't delete any students.

- **Impossible values:** we couldn't know the real value, so we erased them and treated them as empty.
- **Empty numbers, such as age:** we filled in the middle value of the train group.
- **Empty categories, such as a parent's job:** we filled in the most common one.

There is one exception. If a student passed nothing in a semester, their missing semester grade becomes 0, because it is always 0 in this data.

### Step 5: We added 8 new facts

We calculated them from facts we already had.

Four come from the semester results:

- the share of subjects passed in semester 1, and the same for semester 2 (the **approval rate**)
- how much the grade went up or down between the semesters
- the total number of subjects passed

Four put the money columns and the approval rate of both semesters together:

- the approval rate, combined with: fees paid, fees not paid, scholarship, and owing money. For example, "Fees paid x approval rate" is the share of subjects passed if the fees are paid, and 0 if they are not.

Why? Passing 5 out of 5 subjects is better than passing 5 out of 10. The number 5 alone doesn't show that. Some models can't work out such a share by themselves, so we hand it to them.

### Step 6: We put everything in a form the models can use

- **We dropped the id,** because it is a random number that says nothing about the student.
- **We turned the result into a simple number:** Dropout = 0, Enrolled = 1, Graduate = 2.
- **We turned the code columns into numbers, in two ways.** A code column is one where the number is a name, such as a course number. There are 9 of them.
  - **Label encoding:** the column stays one column, and its codes are renumbered 0, 1, 2 and so on.
  - **One-hot encoding:** every code gets its own column, with 1 for "yes" and 0 for "no". A student in course 9500 has 1 in the column `Course_9500` and 0 in the columns of the other courses.
- **We put the number columns on a similar scale.** An admission grade is around 127, while subjects passed is around 5. Without this step, some models would treat the grade as more important just because the number is bigger. This is called **scaling**.

So Phase 1 makes **two versions** of the same students:

| Version | Code columns | Columns | Who uses it in Phase 2 |
|---|---|---|---|
| Label version | Label encoding | 44 | The Genetic Algorithm and the Decision Tree |
| One-hot version | One-hot encoding | 134 | KNN and the MLP |

Why two? Label encoding gives the codes an order that isn't real: course 12 isn't "more" than course 3. A Decision Tree copes with that. KNN and the MLP do sums with the numbers, so the false order can mislead them. One-hot removes it. We measured it: one-hot raised the MLP from 76.1% to 77.2%. KNN stayed about the same, and we give both models the same data to keep things simple.

## Where did Phase 1 leave us?

The data is clean: nothing is empty or impossible, and each student has 44 facts (36 original and 8 new). In the one-hot version the same facts are spread over 134 columns.

## What did we do in Phase 2?

1. **We chose the most useful facts for the Decision Tree.** A method called a Genetic Algorithm searched for a good set of facts, the way evolution improves a species: it mixed the best sets and made small random changes, 30 times over. It kept 12 of the 44. KNN and the MLP use all 134 columns of the one-hot version. The 12 facts were chosen for a tree, and we measured that the MLP does worse with them.
2. **We trained three models:** a Decision Tree, KNN and an MLP (a small neural network). For each one, we tried many combinations of settings and kept the best.
3. **We compared them on the test group,** the students we had kept aside until the very end:

| Model | Right on the test group |
|---|---|
| MLP | 80.0% |
| Decision Tree | 77.0% |
| KNN | 76.3% |
| Always answering "Graduate" (no model) | 49.9% |

4. **We predicted the 885 students in test.csv** for Kaggle with the MLP, in `Phase 2/submission.csv`.

All three models find graduates and dropouts much more easily than enrolled students.

**One honest point about the 80.0%.** Our test group turned out to be a little easier than average: every model scores 0.6 to 2.6 points higher on it than in our other checks. So 80.0% is a real result, but on new students we expect about 77%. We also tried stronger models that the project does not allow, and they stop at 77 to 78% too. `Phase 2/ACCURACY-RESEARCH.md` explains how we know.

Each team member explains one part of this. `Phase 2/GUIDE.md` explains every part in simple words.

---

## Questions they might ask

**Why didn't you just delete the students with missing values?**
We would lose about a third of our data. Most of those students are missing only one or two facts.

**How did you know a value was impossible?**
We set a lowest and highest possible value for columns like grades and age. For example, semester grades go from 0 to 20. Anything outside is impossible.

**Why didn't you try to correct the impossible values?**
We can't know the real value. Some of them, such as 1361, look like a normal grade with the decimal point in the wrong place. We tried correcting those, and no model changed by more than 0.1 points. Treating all impossible values the same way is simpler.

**Is a grade of 0 a mistake?**
No. It belongs to students who passed no subjects that semester.

**Why use the middle value and not the average?**
A few extreme values can pull the average up or down. They hardly change the middle value, which is called the median.

**Why did you split the data before cleaning it?**
So that nothing is learned from the students we test on. Otherwise our score could look better than it really is. This mistake is called data leakage.

**Some students are unusual, such as a 79-year-old. Why keep them?**
They are rare but possible, so they are real students and not mistakes.

**What is the IQR rule?**
It finds values that are unusually far from the rest, which are called outliers. IQR stands for interquartile range: the spread of the middle half of the values. We take that range, multiply it by 1.5, and anything further out than that on either side is an outlier.

For example, with our students' ages:

1. The middle half of the students are between 19 and 25 years old.
2. The IQR is 25 − 19 = 6.
3. 6 × 1.5 = 9. The 1.5 is the standard number for this rule.
4. The limits are 19 − 9 = 10 and 25 + 9 = 34.

So anyone older than 34 is an outlier. We found 349 of them in train.csv. An outlier is unusual but not always wrong: a 40-year-old student is real, so we kept them. An age of 999 is impossible, so we treated it as a mistake.

**There are many more graduates than enrolled students. Is that a problem?**
It can be, because a model may ignore the smallest group. We made sure all three groups from Step 3 have the same mix of students. We didn't add or delete students to even it out, because that can lower accuracy, which is how we are scored.

**What is the difference between label encoding and one-hot encoding?**
Both turn a code column, such as Course, into numbers. Label encoding keeps one column and renumbers the codes 0, 1, 2 and so on. One-hot encoding makes a new column for every code, with 1 for "yes" and 0 for "no".

**Why do you use both?**
Each model gets what suits it. The Decision Tree and the Genetic Algorithm use label encoding: the project asks for it, it keeps the search small (44 features), and a tree copes well with it. KNN and the MLP use one-hot encoding, because label encoding suggests an order that isn't real: course 2 isn't "more" than course 1. We measured it: one-hot raised the MLP from 76.1% to 77.2%. For KNN it made no real difference (75.2% and 75.0%), but this way both models get the same data.

**Why did you add new features?**
They raised the accuracy, mostly for KNN. KNN compares students by distance and can't work out a share such as "passed 5 of 6" by itself. In our measurement KNN got 70.2% without the new features and 75.0% with all 8.

**What is StandardScaler, and why did you use it?**
It puts the features on a similar scale, so that big numbers don't count more just because they are big. KNN and MLP need this. The Decision Tree doesn't. For each value, it calculates:

(value − average) ÷ standard deviation

The standard deviation is how spread out the values usually are. For example, if the average grade were 127 and the standard deviation 14, a grade of 141 would become (141 − 127) ÷ 14 = 1. After scaling, 0 means average, a positive number means above average, and a negative number means below average.

We used it on the 19 original numbers and the 8 new features. In the label version we also used it on the 9 code columns, which makes 36 scaled features. The 8 yes/no features are already 0 or 1, so we left them alone. In the one-hot version, the one-hot columns are also 0 or 1 and are not scaled. The averages and standard deviations come from the train group only.

**How did you find the most important features, and what is the ANOVA F-score?**
A feature is one fact about a student, such as their age. We gave the number and yes/no features a score for how well they separate graduates, dropouts and enrolled students, then sorted them. That score is the ANOVA F-score. It compares two things:

1. How far apart the averages of the three groups are.
2. How much students inside the same group differ from each other.

The score is high when the averages are far apart and the students inside each group are similar. For example:

| Feature | Graduate average | Enrolled average | Dropout average | F-score |
|---|---|---|---|---|
| Subjects passed, 2nd semester | 6.2 | 4.0 | 1.9 | 1,155 |
| Admission grade | 129.0 | 126.1 | 125.3 | 24 |

Subjects passed tells us a lot. The admission grade tells us little, because it is almost the same in all three groups.

**Why didn't you rank features like course?**
Course numbers are only names, so an average of them means nothing.

**Are these the features you will use in the models?**
Not exactly. The F-score looks at one feature at a time and only helped us understand the data. In Phase 2 the Genetic Algorithm chose the Decision Tree's features: 12 of the 44. It left out the semester grades, for example, because features it kept, such as the share of subjects passed in semester 2, say almost the same thing. KNN and the MLP use all the columns of the one-hot version.

**What does the chart about fees, scholarship and debt show? (Figure 4)**
It shows how students' money situation goes together with how they ended up. Each bar is one group of students, and the colours show what share graduated, dropped out or are still enrolled.

- **Fees:** 86% of students who were behind on their fees dropped out. For students who were up to date, it was 24%.
- **Scholarship:** 77% of students with a scholarship graduated. Without one, it was 41%.
- **Debt:** 60% of students who owed money dropped out. For the others, it was 29%.

The small blue part with no number is 5%. The bars don't show how big each group is: only about 12% of students are behind on their fees.

**Do unpaid fees make students drop out?**
We can't say that. The two often happen together, but that doesn't prove one causes the other. For example, a student who has already decided to leave may simply stop paying.

**Why did you compare train.csv and test.csv?**
The models learn from train.csv and then predict test.csv, so both files should have similar students. They do: for example, the average age is 23.5 in both.

**What about codes that appear only in test.csv?**
Some features use a number as a name, such as a code for each nationality. In 6 features, a few rare codes appear only in test.csv. A model can't learn about a code it has never seen. In the label version we turn unknown codes into −1, which means "unknown". In the one-hot version they share one column with the rare codes, the ones that fewer than 10 train students have. For Course, that column is called `Course_infrequent_sklearn` (infrequent means rare). This affects only 12 values in test.csv.

**Which model is the best?**
The MLP. It got 80.0% on the test group, the Decision Tree 77.0% and KNN 76.3%. The MLP is also first in cross-validation (77.4%, against 76.1% and 75.7%), so both checks agree. Cross-validation scores a model using only the train group: split it into 5 parts, learn from 4 and check on the 5th, five times, and take the average.

**Which model made the Kaggle file, and why?**
The MLP. Before we looked at the test group, we agreed to pick the Kaggle model by cross-validation. If we chose by the test group, its score would no longer be a fair check. This time both ways pick the MLP.

**Your test accuracy is 80.0%. Is that what you expect on Kaggle?**
No, we expect about 77%. The test group has 531 students, so luck moves the score by about 2 points. Every model we tried scores 0.6 to 2.6 points higher on that group than in cross-validation, so it is a slightly easy group.

**Why is the accuracy not higher?**
The Enrolled students are in between graduates and dropouts. After two semesters, the data cannot tell many of them apart. We checked with stronger models that we are not allowed to submit, and they stop at 77 to 78% too.

**What did you do to improve the accuracy?**
We improved the preparation, not the size of the models. One-hot encoding gave the MLP about 1 point, and the new features gave KNN almost 5. Many other ideas were measured and left out because they did not help. `Phase 2/ACCURACY-RESEARCH.md` lists them.
