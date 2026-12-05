![](UTA-DataScience-Logo.png)

# Project Title: Predicting Hotel Reservation Cancellations

This repository holds an attempt to predict whether a hotel booking will be canceled, using the data from the [Reservation Cancellation](https://www.kaggle.com/competitions/playground-series-s3e7/overview) Kaggle challenge.

## Overview

The task, as defined by the Kaggle challenge, is to use 17 features describing a hotel booking (party size, length of stay, lead time, room and meal type, market segment, price, special requests, arrival date, and the guest’s booking history) to predict the probability that the booking is canceled. The training set has 42,100 bookings, 39.2% of which were canceled, and the test set has 28,068 bookings without labels. Submissions are scored on area under the ROC curve between the predicted probability and the observed target. 

The approach in this repository formulates the problem as binary classification. I compared two baselines, a score based on lead time alone and a logistic regression, against a random forest with 500 trees. The baselines reached validation AUCs of 0.730 and 0.846. My final random forest scored an AUC of 0.887 on a held-out 20% of the labeled data. Submitted to Kaggle after the competition deadline, it scored 0.89805 (public score) and 0.89186 (private score).

## Summary of Workdone

### Data

* Data:
  * Type: tabular data in CSV files.
    * Input: 17 booking features (plus an 'id' column) per booking.
    * Output: 'booking_status', where 0 = booking kept and 1 = booking canceled. Kaggle asks for the predicted probability of 1. 
  * Size: 'train.csv' has 42,100 rows and 19 columns (about 2.1 MB). 'test.csv' has 28,068 rows and 18 columns (no target). 'sample_submission.csv' has 28,068 rows.
  * Class balance: 25,596 bookings kept (60.8%) and 16,504 canceled (39.2%).
  * Instances (Train, Test, Validation Split): the 42,100 labeled rows were split with stratification (random seed 42) into 25,260 for training (60%), 8,420 for validation (20%), and 8,420 for a final holdout (20%). Each piece has a cancel rate of 0.392. The 28,068 unlabeled Kaggle test rows were used only to create the final submission.

#### Preprocessing / Clean up

There were no missing values in the train or test files and no duplicate rows in the training data. Several unusual values were checked against the overall cancel rate of 0.392:

| Issue | Rows | Cancel rate | Decision |
|---|---|---|---|
| `avg_price_per_room == 0` | 641 | 0.042 | kept, flagged with `price_zero` |
| `no_of_adults == 0` | 167 | 0.359 | kept |
| `no_of_children >= 3` | 24 | 0.208 | kept |
| zero-night stay (weekend + week nights = 0) | 114 | 0.175 | kept |
| `avg_price_per_room > 400` | 5 | 0.800 | kept (too few rows to conclude anything) |
| impossible arrival date | 50 | 0.260 | kept, flagged with `invalid_date` |

No rows were removed, because every Kaggle test row needs a prediction and these kinds of rows also appear there. Zero-price bookings almost never cancel (0.042), so they carry real information and are flagged rather than treated as errors. The other groups are small, and the bookings with impossible dates are otherwise valid, so they were kept as well.

Other steps:
* Added `price_zero` and `invalid_date` flag columns, and a `total_nights` column (weekend nights + week nights).
* One-hot encoded `type_of_meal_plan`, `room_type_reserved`, `market_segment_type`, and `arrival_month`. The encoding was built on train and test together so both end up with identical columns (44 features in total).
* Dropped `id` from the features and kept the test IDs for the submission.
* The random forest needs no scaling. For logistic regression, a `StandardScaler` is part of the model pipeline, so it is fit on the training split only.

#### Data Visualization

Cancel rates differ a lot between groups of bookings (overall rate 0.392):

| Feature | Observation |
|---|---|
| `market_segment_type` | from 0.016 (segment 4) to 0.505 (segment 1, the largest group with 25,885 rows) |
| `arrival_year` | 0.180 in 2017 vs 0.428 in 2018 |
| `arrival_month` | 0.072 in January, rising to 0.528 in August |
| `repeated_guest` | 0.009 for repeat guests vs 0.404 for first-time guests |
| `required_car_parking_space` | 0.109 with a parking space vs 0.399 without |
| `type_of_meal_plan` | 0.556 for plan 1 vs 0.377 for plan 0 |

![Lead Lime](figures/lead_time.png)
![Average Price Per Room](figures/avg_price_per_room.png)
![No. of Special Requests](figures/no_of_special_requests.png)
![Cancel Rate by Month](figures/cancel_rate_by_month.png)
![ROC Validation](figures/roc_validation.png)

### Problem Formulation

* Define:
  * Input / Output
    * Input: the 44 prepared features for one booking.
    * Output: the probability that the booking is canceled.
  * Models
    * Baseline 1: `lead_time` used directly as the score (a longer lead time means a higher cancel score). No training involved.
    * Baseline 2: logistic regression (`StandardScaler` plus `LogisticRegression`, `max_iter=1000`), using all features.
    * Final model: random forest (`RandomForestClassifier`, 500 trees, `min_samples_leaf=3`, random seed 42).
  * Loss, Optimizer, other Hyperparameters.
    * Logistic regression minimizes log-loss with scikit-learn's default L2 regularization.
    * The random forest chooses splits with the default Gini impurity criterion and has no optimizer. Its hyperparameters were chosen once and not tuned.

### Training

* Software: Python 3.10, pandas, NumPy, scikit-learn, and Jupyter Notebook, in a virtual environment.
* Hardware: CPU only (AMD Ryzen 5 7530U, 12 logical cores). with 3.5 GB of RAM available in the Linux environment used for the notebook. The random forest uses all available cores (`n_jobs=-1`).
* Training time: about 4.6 seconds (wall time) to fit the 500-tree random forest on the 25,260 training rows and score the validation set.
* Training curves: not applicable. The models have no epochs, and the forest uses a fixed 500 trees.
* Stopping: no early stopping. The model settings were fixed in advance.
* The final random forest was retrained on all 42,100 labeled rows before predicting the Kaggle test set.

### Performance Comparison

* The key metric is the area under the ROC curve (AUC), which is also the competition metric. All models were compared on the same validation set. The holdout set was scored once, for the final model only.

| Model | Validation AUC | Holdout AUC | Kaggle AUC |
|---|---|---|---|
| `lead_time` alone | 0.7303 | - | - |
| Logistic regression | 0.8461 | - | - |
| Random forest (500 trees) | 0.8843 | 0.8871 | 0.89186 (private), 0.89805 (public) |

The Kaggle scores come from the final random forest retrained on all 42,100 labeled rows and submitted after the competition deadline.

### Conclusions

* Lead time alone already ranks bookings fairly well (validation AUC 0.730), and a logistic regression on all features improves on it by about 0.116.
* The random forest (validation AUC 0.8843) improves on logistic regression (0.8461) by about 0.038, so it was chosen as the final model.
* The data shows large differences in cancel rate between market segments, years, months, and between repeat and first-time guests. This analysis did not measure feature importance, so these patterns are not claimed to be what the models rely on.
* The holdout AUC (0.8871) is very close to the validation AUC (0.8843), so the validation score was not overly optimistic. The Kaggle scores (0.89186 private, 0.89805 public) are slightly higher than the holdout AUC. That is plausible, because the final model was retrained on all 42,100 labeled rows instead of the 25,260 used when the holdout was scored. Either way, the validation and holdout estimates held up on unseen data.

### Future Work

* Tune the random forest and try gradient-boosted trees (for example XGBoost, LightGBM, or scikit-learn's `HistGradientBoostingClassifier`).
* Use cross-validation for a steadier performance estimate.
* Engineer more features, such as the day of week of arrival or price per night.
* Look at feature importance to see which inputs the best model uses.
* Study the strong gap between 2017 and 2018 cancel rates, since the models may be picking up on time-related differences.

## How to reproduce results

To reproduce the results, set up the environment, download the data, and run the notebook from top to bottom. It splits the data, trains all three models, scores them, and writes the submission file.

### Overview of files in repository

* `README.md`: this file.
* `working_scratch.ipynb`: loads the data, explores and cleans it, creates the splits, trains and compares the models, and writes the Kaggle submission.
* `data/`: holds the Kaggle CSV files (not committed to the repository).
* `submissions/`: holds the generated submission CSV (not committed).
* `.gitignore`: keeps the data and CSV files out of the repository.

* Note that all of these notebooks should contain enough text for someone to understand what is happening.

### Software Setup

* Python 3.10 and these packages: `notebook`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`.
* Installation (from the repository folder):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install notebook pandas numpy matplotlib scikit-learn
```

### Data

* Download the data from the [competition's Data tab](https://www.kaggle.com/competitions/playground-series-s3e7/data), or with the Kaggle command line tool:
```bash
kaggle competitions download -c playground-series-s3e7
```
* Unzip the files into a `data/` folder in the repository, so that `data/train.csv`, `data/test.csv`, and `data/sample_submission.csv` exist.
* The notebook performs all preprocessing, so nothing needs to be done by hand.

### Training

* Start Jupyter with `jupyter notebook` and run `working_scratch.ipynb` from top to bottom. The models train in the cells after the data split.

#### Performance Evaluation

* The validation AUCs are computed in the baseline and random forest cells, the holdout AUC is computed once for the final model, and the last cells write `submissions/submission_rf.csv` and check it against `sample_submission.csv`. Upload that file to Kaggle to get the competition score.

## Citations

* Kaggle Playground Series, Season 3, Episode 7: Reservation Cancellation Prediction. https://www.kaggle.com/competitions/playground-series-s3e7
* Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research 12, pp. 2825-2830, 2011.







