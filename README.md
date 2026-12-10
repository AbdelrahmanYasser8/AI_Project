# Academic Success Prediction

AI course project: predict whether a student graduates, drops out or stays enrolled.
Phase 1 (checking and preparing the data) is done. Phase 2 (the models) is next.

New to the project? Read [DISCUSSION.md](DISCUSSION.md) first.

## Open the app

You need 64-bit Windows and [Python 3.12 or newer](https://www.python.org/downloads/).

1. Clone this repository.
2. Double-click **Create Desktop Icon.bat**. The first time, it downloads what the app needs, which takes a few minutes.
3. From then on, open **Student Analysis** from your desktop.

If you move the folder, run the file again.

## Run the code

After step 2 above, from the project folder:

```
.venv\Scripts\python phase1.py
```

If your code needs a new library, add it to `requirements.txt`. Everyone else then runs **Create Desktop Icon.bat** again to get it.

## Open the notebook in Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com), choose **Upload**, and pick `Academic_Success_Prediction.ipynb`.
2. Open the **Files** panel on the left and upload `train.csv` and `test.csv` from `original files/Data`.
3. Choose **Runtime > Run all**.

## What is where

| Path | What it is |
|---|---|
| `Academic_Success_Prediction.ipynb` | The Google Colab notebook: the same steps as `phase1.py`, with charts |
| `phase1.py` | All the data checks and the preparation |
| `outputs/` | The prepared files for Phase 2, and the text reports |
| `original files/` | The data and the project description we were given |
| `report/` | The Phase 1 documentation |
| `app/` | The Student Analysis app |
| `app/DECISIONS.md` | Every choice we made and why (the app's Why? buttons read it) |

## Working together

1. **Pull** before you start.
2. Commit small pieces with a message saying what changed.
3. **Push** when you finish, and tell the others if you are editing the Word report: Git cannot merge two versions of it.
