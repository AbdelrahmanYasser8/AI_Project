# Academic Success Prediction

AI course project: predict whether a student graduates, drops out or stays enrolled.
Phase 1 checks and prepares the data. Phase 2 trains and compares the models.

New to the project? Read [DISCUSSION.md](DISCUSSION.md) first.

## Run the code

You need 64-bit [Python 3.12 or newer](https://www.python.org/downloads/). Open a terminal in the project folder.

1. Install the libraries, once:

```
py -m pip install -r requirements.txt
```

2. Run Phase 1, then Phase 2:

```
py phase1.py
py "Phase 2/pipeline.py"
```

If your code needs a new library, add it to `requirements.txt`. Everyone else then runs the first command again to get it.

## Open the notebook in Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com), choose **Upload**, and pick `Academic_Success_Prediction.ipynb`.
2. Open the **Files** panel on the left and upload `train.csv` and `test.csv` from `original files/Data`.
3. Choose **Runtime > Run all**.

## What is where

| Path | What it is |
|---|---|
| `Project_Colab_Notebook.ipynb` | The complete code in one Google Colab notebook, Phase 1 and Phase 2. It needs only `train.csv` and `test.csv` |
| `Academic_Success_Prediction.ipynb` | The Google Colab notebook: the same steps as `phase1.py`, with charts |
| `phase1.py` | All the data checks and the preparation |
| `Phase 2/` | The models: the Colab notebook, the complete Python file, the Kaggle predictions and the plan |
| `outputs/` | The prepared files for Phase 2, and the text reports |
| `original files/` | The data and the project description we were given |
| `report/` | The Phase 1 documentation |
| `Project_Report.pdf` | The full report for Moodle: Phase 1, Phase 2 and the accuracy report |
| `AI_Project_Submission.zip` | The complete project, ready to upload to Moodle |
| `DECISIONS.md` | Every choice we made and why |

## Working together

1. **Pull** before you start.
2. Commit small pieces with a message saying what changed.
3. **Push** when you finish, and tell the others if you are editing the Word report: Git cannot merge two versions of it.
