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
- **Phase 2 (next):** train programs, called models, to make the predictions.

**There are no predictions yet.** Phase 1 is only about the data, because a model that learns from bad data gives bad answers.

## What did we start with?

Two tables, with one row per student and 36 facts about each one:

- **train.csv:** 3,539 students. We know how each one ended up, so the models can learn from them.
- **test.csv:** 885 students. Their result is hidden. We will predict it in Phase 2, and Kaggle will score us.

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
| Validation | 15% | We use these to choose the best settings |
| Test | 15% | We use these once, at the end, for the final score |

It works like studying for an exam. If you see the exam questions while studying, your mark doesn't show what you really know. So the models must not learn anything from the last two groups.

### Step 4: We fixed the problems

We didn't delete any students.

- **Grades that were 10 times too big:** 77 grades had the decimal point in the wrong place, so we divided them by 10. For example, 1361 became 136.1.
- **Other impossible values:** we couldn't know the real value, so we erased them and treated them as empty.
- **Empty numbers, such as age:** we usually filled in the middle value of the train group.
- **Empty categories, such as a parent's job:** we filled in the most common one.

In two cases we could do better than the middle value:

- **Unemployment rate:** we could look up the exact number from other columns.
- **Semester grade of a student who passed nothing:** it is always 0 in this data, so we filled in 0.

### Step 5: We added four new facts

We calculated them from facts we already had:

- the share of subjects passed in semester 1
- the share of subjects passed in semester 2
- whether the grade went up or down between the semesters
- the total number of subjects passed

For example, passing 5 out of 5 subjects is better than passing 5 out of 10. The number 5 alone doesn't show that.

### Step 6: We put everything in a form the models can use

- **We dropped the id,** because it is a random number that says nothing about the student.
- **We turned categories into simple numbers.** For example, Dropout = 0, Enrolled = 1, Graduate = 2. This is called **label encoding**.
- **We put the columns on a similar scale.** An admission grade is around 127, while subjects passed is around 5. Without this step, some models would treat the grade as more important just because the number is bigger. This is called **scaling**.

## Where are we now?

The data is clean: nothing is empty or impossible, and each student has 40 facts (36 original and 4 new).

In Phase 2 we will:

1. Choose the most useful facts, using a method called a Genetic Algorithm.
2. Train three models: KNN, Decision Tree and MLP.
3. Compare them and see which one is right most often.

---

## Questions they might ask

**Why didn't you just delete the students with missing values?**
We would lose about a third of our data. Most of those students are missing only one or two facts.

**How did you know a value was impossible?**
We set a lowest and highest possible value for columns like grades and age. For example, semester grades go from 0 to 20. Anything outside is impossible.

**Why did you divide some grades by 10?**
They were normal grades with the decimal point in the wrong place. After dividing, 69 of the 77 matched a grade another student really has.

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

**Why label encoding and not one-hot encoding?**
One-hot makes a new column for almost every category, which would give us 112 columns instead of 40. Fewer columns make Phase 2 simpler. The downside is that the numbers suggest an order that isn't real: course 2 isn't "more" than course 1.

**What is StandardScaler, and why did you use it?**
It puts the features on a similar scale, so that big numbers don't count more just because they are big. KNN and MLP need this. The Decision Tree doesn't. For each value, it calculates:

(value − average) ÷ standard deviation

The standard deviation is how spread out the values usually are. For example, if the average grade were 127 and the standard deviation 14, a grade of 141 would become (141 − 127) ÷ 14 = 1. After scaling, 0 means average, a positive number means above average, and a negative number means below average.

We used it on 32 features: the 19 numbers, the 4 new features and the 9 codes. The 8 yes/no features are already 0 or 1, so we left them alone. The averages and standard deviations come from the train group only.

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
Not necessarily. The F-score looks at one feature at a time and only helped us understand the data. The Genetic Algorithm makes the final choice in Phase 2.

**What does the chart about fees, scholarship and debt show? (Figure 4)**
It shows how students' money situation goes together with how they ended up. Each bar is one group of students, and the colours show what share graduated, dropped out or are still enrolled.

- **Fees:** 86% of students who were behind on their fees dropped out. For students who were up to date, it was 24%.
- **Scholarship:** 76% of students with a scholarship graduated. Without one, it was 41%.
- **Debt:** 60% of students who owed money dropped out. For the others, it was 29%.

The small blue part with no number is 5%. The bars don't show how big each group is: only about 12% of students are behind on their fees.

**Do unpaid fees make students drop out?**
We can't say that. The two often happen together, but that doesn't prove one causes the other. For example, a student who has already decided to leave may simply stop paying.

**Why did you compare train.csv and test.csv?**
The models learn from train.csv and then predict test.csv, so both files should have similar students. They do: for example, the average age is 23.5 in both.

**What about codes that appear only in test.csv?**
Some features use a number as a name, such as a code for each nationality. In 6 features, a few rare codes appear only in test.csv. A model can't learn about a code it has never seen, so we turn unknown codes into −1, which means "unknown". This affects only 12 values in test.csv.

**Which model is the best?**
We don't know yet. That is Phase 2.
