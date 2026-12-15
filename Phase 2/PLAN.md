# Phase 2 plan

Goal: predict whether a student graduates, drops out or stays enrolled, and find which model does it best.

**Deadline: December 20, 2026, 11:30 PM** (Moodle and Kaggle).

Phase 2 starts from the prepared files that Phase 1 made in `outputs/`.

**Updated on 2026-12-15.** The first version of this plan said "Nothing in Phase 1 changes". That is no longer true. Phase 1 now gives:
- **8 new features,** made from the semester results and the money columns.
- **Two versions of the prepared data.** A label version (44 features) for the Genetic Algorithm and the Decision Tree, and a one-hot version (134 columns) for KNN and MLP.

`ACCURACY-RESEARCH.md` explains what was tried on 2026-12-09 to raise the accuracy. On 2026-12-15 the preparation was made simpler to explain, with almost no loss. `DECISIONS.md` has the reasons.

## Who explains what

The work is one notebook. Each member has **one model and one other job**. Names can be swapped.

| Member | Model | Other job | Must be able to explain about the other job |
|---|---|---|---|
| Mohamad Muhannad | Decision Tree | Genetic Algorithm | How it chooses features, and what fitness, crossover and mutation mean |
| Youssef Mohamed | Decision Tree | Data split | Why there are three groups, what each is for, and what data leakage is |
| Abdelrahman Yasser | KNN | Tuning method | Grid search, random search and cross-validation, and why we used each |
| Aly Ayman Fathy | MLP | Final comparison | The accuracy of each model, where each one makes mistakes, and which one won |
| Basel Baligh | MLP | Kaggle predictions | How the final model is trained, and how `submission.csv` is made and checked |

There are three models and five members, so Decision Tree and MLP have two members each. KNN has one, because it is the simplest to explain.

**What to know about your model.** Members who share a model both learn all of it:
- **Decision Tree:** how it decides, and why a very deep tree does worse on new students
- **KNN:** how it finds similar students, what K does, and why scaling matters
- **MLP:** what layers and neurons are, and how the network learns
- **All models:** which settings we tuned, which ones won, and the accuracy before and after

**Everyone** should also know the whole story in short: what we predict, the steps below, and which model won.

## The steps

1. **Load the split (Youssef).** Use the same 70/15/15 split as Phase 1.
2. **Choose features (Mohamad).** The Genetic Algorithm searches the 44 features of the label version. A set's score is the accuracy of a Decision Tree on the validation group, as the project requires. The chosen features are for the Decision Tree. KNN and MLP use all 134 columns of the one-hot version, because the tree's features make the MLP worse, and both should get the same data.
3. **Set up the tuning (Abdelrahman).** Explain the search methods and cross-validation once, for all the models.
4. **Train and tune the models.** Train each one with its default settings first, then tune it, so we can show what tuning changed.
   - Decision Tree (Mohamad and Youssef)
   - KNN (Abdelrahman)
   - MLP (Aly and Basel)
5. **Compare (Aly).** Show the accuracy of the three tuned models on the validation and test groups, and where each one makes mistakes.
6. **Kaggle (Basel).** Predict the 885 students in `test.csv` and save `submission.csv`.

## Choices

| Choice | What we do | Why |
|---|---|---|
| How to write the Genetic Algorithm | Our own short code, not a library | Every step is visible, so it is easier to explain |
| Encoding of the code columns (changed 2026-12-09) | Label encoding for the Decision Tree and the Genetic Algorithm, one-hot encoding for KNN and MLP | A code such as a course number is a name. Label encoding gives it a false order that can mislead KNN and MLP. One-hot raises the MLP from 76.1% to 77.2%. KNN stays about the same. The tree gains nothing from it, and the project asks for label encoding |
| New features (changed 2026-12-15) | 8 features made from the semester results and the money columns | KNN cannot work out a ratio such as "passed 5 of 6" by itself. They raise KNN from 70.2% to 75.0% |
| Who uses the Genetic Algorithm's features (changed 2026-12-09) | The Decision Tree only | They are chosen by scoring a tree. Used by the MLP, they cost it about 2.5 points. KNN scores the same with them |
| Tuning method | Grid search for Decision Tree and KNN, random search for MLP | MLP is slower and has more settings, so trying every combination takes too long |
| How tuning scores the settings | 5-fold cross-validation on the train group: split it in 5, learn from 4 and check on the 5th, in turn | It is steadier than one check on 531 students, and the Genetic Algorithm has already used the validation group |
| How to pick the model for Kaggle | The best cross-validation accuracy. That is now the MLP (77.4%) | If we picked by the test group, its score would no longer be a fair final check |
| Training the Kaggle model | Same columns and settings, trained again on all 3,539 students | More students to learn from |
| What we tell people about the accuracy (added 2026-12-09) | We report 80.0% on the test group, and say we expect about 77% on new students | Every model scores 0.6 to 2.6 points higher on the test group than in cross-validation, so it is a slightly easy group |
| Ideas we measured and left out (added 2026-12-09) | Class weights or copies for Enrolled students, voting and stacking, wider tree tuning, Genetic Algorithm variants, extra column weights for KNN | None gave a gain bigger than luck. The list with numbers is in `ACCURACY-RESEARCH.md` |

## What will be in this folder

| File | What it is |
|---|---|
| `Phase_2.ipynb` | The Colab notebook, with one section per step |
| `GUIDE.md` | One short section per member: their model and other job in simple words, the questions they might get, and one small thing to change and watch |
| `ACCURACY-RESEARCH.md` | How we tried to raise the accuracy: what changed in the project and why, what helped, what did not, and the honest numbers |
| `pipeline.py` | The single Python file for Moodle: Phase 1 and Phase 2, start to finish |
| `submission.csv` | The Kaggle predictions |
| `Phase_2_Documentation.docx` and `.pdf` | The Phase 2 report, in the same style as Phase 1 |

## Order of work

1. Agree on this plan. **Done**
2. Build and check the notebook. **Done**
3. Make `pipeline.py` and check that it gives the same results as the notebook. **Done**
4. Write the guide, so members can start learning their work. **Done**
5. Research how to raise the accuracy (`ACCURACY-RESEARCH.md`). **Done, 2026-12-09**
6. Make the preparation simpler, then run the notebooks and `pipeline.py` again. **Done, 2026-12-15**
7. Bring the guide and the other documents in step. **Done, 2026-12-15**
8. Every member reads their section of the guide again, because the numbers and some explanations changed.
9. Finish the report with the new numbers. **Done, 2026-12-15**
10. The team submits to Kaggle and Moodle.

## What the team has to do

- Register on Kaggle as **one team** before any submission. Individual submissions do not count, and the limit is 4 per day.
- Ask the professor whether Moodle needs the Python file, the notebook or both, and whether the report should be one document for both phases.
- Read about your model and your other job, then explain both to another member without notes.
