# Review-Informed Skincare Product Discovery Using NLP and Data Analytics

![Domain](https://img.shields.io/badge/Domain-Beauty%20%26%20Wellness-coral)
![Language](https://img.shields.io/badge/Language-Python-blue)
![Stage](https://img.shields.io/badge/Stage-Week%206%20Model%20Evaluation-success)
![Status](https://img.shields.io/badge/Status-Evaluation%20and%20Reporting%20Completed-brightgreen)

## Project Overview

This repository contains the Week 6 work for the YuvaIntern Data Science
with Python Analyst Internship project, **Review-Informed Skincare
Product Discovery Using NLP and Data Analytics**.

Week 6 focuses on evaluating the predictive models developed during Week
5 and communicating their performance in a way that is understandable to
both technical and non-technical stakeholders. The evaluation examines
held-out test performance, class-wise precision, recall and F1-score,
the confusion matrix, training-versus-test performance, cross-validation
results and Random Forest feature importance.

The purpose of this stage is not simply to identify the model with the
highest accuracy. The rating classes are imbalanced, so the evaluation
gives particular attention to macro F1-score and per-class results. The
report also discusses model limitations, potential business use,
validation requirements and recommendations for future improvement.

> **Scope note:** The underlying source is a broad Amazon Beauty reviews
> dataset, not a verified skincare-only dataset. Results describe the
> selected working sample and must not be presented as findings
> representative of the entire skincare market.

## Business Problem

Online product reviews contain star ratings and written feedback that
may help businesses understand customer experiences. However, rating
distributions can be imbalanced, and a model may perform well on the
most common rating while failing to recognize less frequent ratings.

**Problem question:** How well do the Week 5 predictive models classify
customer review ratings, what types of errors do they make, and what
further validation would be needed before their outputs could support a
business review-analysis workflow?

## Week 6 Objectives

1.  Load and inspect the evaluation outputs generated during Week 5.
2.  Compare the Majority Class Baseline, Decision Tree and Random Forest
    using held-out test metrics.
3.  Evaluate accuracy, macro precision, macro recall, macro F1 and
    weighted F1.
4.  Explain why accuracy alone is insufficient for an imbalanced
    rating-classification problem.
5.  Derive and examine class-wise precision, recall, F1-score and
    support for the Random Forest.
6.  Interpret the Random Forest confusion matrix and identify common
    rating-class errors.
7.  Compare training and held-out test performance to assess possible
    overfitting.
8.  Review three-fold stratified cross-validation results and their
    variability.
9.  Examine Random Forest impurity-based feature importance.
10. Discuss the practical meaning and limitations of the evaluation
    results.
11. Translate the technical findings into cautious, actionable business
    recommendations.
12. Document future validation steps, including product-grouped
    evaluation, text-based features and human review.

## Data Source and Evaluation Inputs

### Original working dataset

**Amazon Beauty Reviews dataset --- hosted on Hugging Face**

Dataset page:
https://huggingface.co/datasets/jhan21/amazon-beauty-reviews-dataset

The Week 5 modeling workflow used the Week 4 feature-engineered working
dataset derived from the first 10,000 source records. After Week 3
cleaning, the master dataset contained 9,987 records. Week 4 feature
engineering retained all 9,987 rows and expanded the dataset from 21 to
33 columns.

### Week 6 evaluation inputs

Week 6 reads the saved Week 5 model outputs. It does not need to reload
or retrain the original review dataset for the evaluation notebook.

  ----------------------------------------------------------------------------------
  Input file                                     Purpose
  ---------------------------------------------- -----------------------------------
  `week5_model_comparison.csv`                   Held-out test comparison of the
                                                 baseline, Decision Tree and Random
                                                 Forest

  `week5_overfitting_check.csv`                  Training-versus-test performance
                                                 comparison

  `week5_random_forest_confusion_matrix.csv`     Actual versus predicted Random
                                                 Forest rating classes

  `week5_random_forest_cross_validation.csv`     Three-fold stratified
                                                 cross-validation summary

  `week5_random_forest_feature_importance.csv`   Random Forest impurity-based
                                                 feature importance
  ----------------------------------------------------------------------------------

The evaluation notebook derives the class-wise metric table from the
saved confusion matrix and exports a consolidated evaluation summary.

### Data-use note

The dataset's public accessibility does not automatically establish
unrestricted redistribution rights. Check the dataset card, provenance,
licence and current terms before publishing source data or derived
extracts. Do not commit private credentials, access tokens or
unnecessary reviewer identifiers.

## Environment Setup: Conda and JupyterLab

The project was developed in a separate Conda environment named
`skincare-ds`.

### 1. Activate the existing Conda environment

Open **Anaconda Prompt** and run:

``` bash
conda activate skincare-ds
```

### 2. Install the project dependencies

From the Week 6 repository root, run:

``` bash
python -m pip install -r requirements.txt
```

The evaluation workflow uses Python data-analysis and machine-learning
libraries, including Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn,
JupyterLab and IPython kernel support.

### 3. Register the environment as a Jupyter kernel

``` bash
python -m ipykernel install --user --name skincare-ds --display-name "Python (skincare-ds)"
```

### 4. Launch JupyterLab

From the repository directory:

``` bash
jupyter lab
```

Open the Week 6 notebook and select:

**Kernel → Change Kernel → Python (skincare-ds)**

### 5. Verify the active environment

Run this in a notebook cell:

``` python
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

print("Python executable:", sys.executable)
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Environment is ready!")
```

The Python executable should point to the active Conda environment.
Package versions can differ when the environment is recreated.

## Evaluation Workflow

### 1. Load Week 5 outputs

The notebook reads the five Week 5 CSV files from `data/input/`. Confirm
that the filenames and column names match the files generated by the
Week 5 notebook.

### 2. Validate evaluation inputs

The notebook checks that the expected files are available, loads their
contents and inspects their dimensions and columns. The Random Forest
confusion matrix is checked against the five rating classes.

The confusion matrix contains **1,998 held-out test observations**. Its
row and column totals are used to validate the test-set size and derive
class-wise metrics.

### 3. Compare model performance

The three tested approaches are:

-   **Majority Class Baseline:** predicts the most frequent rating class
    and provides a simple reference.
-   **Decision Tree:** uses decision rules to model non-linear
    relationships in the structured predictors.
-   **Random Forest:** combines multiple decision trees to improve
    predictive performance and reduce the variance of a single tree.

The evaluation compares accuracy, macro F1 and weighted F1, while the
underlying model-comparison output also contains the additional metrics
recorded during Week 5.

### 4. Class-wise evaluation

Precision, recall, F1-score and support are examined separately for
ratings 1 through 5.

This is important because an overall score can hide poor performance on
less frequent classes. In this project, the lower rating classes are
particularly important to inspect if the proposed business use involves
identifying potentially dissatisfied customers.

### 5. Confusion matrix analysis

The confusion matrix compares actual rating classes with predicted
rating classes. Correct predictions appear on the diagonal. Off-diagonal
values show where the model confuses one rating with another.

The matrix is interpreted as an error-analysis tool rather than as proof
that the model understands the meaning of review text.

### 6. Training-versus-test comparison

Training and held-out test metrics are compared to identify a
performance gap. A substantially higher training score than test score
can indicate overfitting or limited generalization.

### 7. Cross-validation analysis

The saved three-fold stratified cross-validation results are reviewed
using their mean and standard deviation. These values describe variation
across the training folds; they do not replace the independent held-out
test result.

**Configuration note:** The cross-validation output was produced using a
separate 120-tree Random Forest configuration, while the final Week 5
test-set comparison used a 250-tree Random Forest. The cross-validation
result is therefore not a direct cross-validation estimate of the exact
final 250-tree estimator.

### 8. Feature-importance analysis

The notebook examines impurity-based Random Forest feature importance to
identify which structured predictors contributed most to the fitted
forest's splits.

Feature importance is not causal evidence. Correlated variables can
share or distort importance, and the values do not establish that a
feature causes a particular customer rating.

## Evaluation Results

### Overall held-out test performance

  Model                 Accuracy   Macro F1   Weighted F1
  ------------------- ---------- ---------- -------------
  Random Forest           0.4219     0.2946        0.4622
  Decision Tree           0.2988     0.2487        0.3480
  Majority baseline       0.5891     0.1483        0.4360

**Interpretation:** The Majority Class Baseline achieved the highest
accuracy because five-star reviews dominate the sample. However, its
macro F1 was substantially lower. Random Forest achieved the highest
macro F1 among the three tested models, indicating a better balance
across rating classes than the baseline, although its absolute
performance remains limited.

### Random Forest class-wise results

  Rating      Precision   Recall   F1-score   Support
  --------- ----------- -------- ---------- ---------
  1 star         0.1661   0.2907     0.2115       172
  2 stars        0.0840   0.1810     0.1151       116
  3 stars        0.1247   0.2359     0.1632       195
  4 stars        0.3491   0.3491     0.3491       338
  5 stars        0.7775   0.5166     0.6114     1,177

**Interpretation:** Five-star reviews have the strongest F1-score.
Two-star and three-star recall are weak, meaning that many actual
reviews in those classes are not identified correctly. This is a
material limitation if the intended business use is to surface
dissatisfied or mixed customer feedback.

### Training and test performance

The Random Forest training macro F1 is approximately **0.5104**,
compared with a held-out test macro F1 of approximately **0.2946**. The
gap is approximately **0.2158**.

**Interpretation:** The difference indicates a generalization problem
and is consistent with overfitting. Further validation and model
refinement are needed before operational use.

### Cross-validation

The three-fold stratified cross-validation macro F1 mean is
approximately **0.2823**, with a standard deviation of approximately
**0.0067**.

The cross-validation result suggests similar scores across the three
training folds. It does not remove the held-out test gap or establish
performance on unseen products.

### Feature importance

The largest impurity-based importance values in the saved Random Forest
output are:

  Feature                 Importance
  --------------------- ------------
  `text_char_count`           0.2386
  `text_word_count`           0.2170
  `review_year`               0.1288
  `review_month`              0.1215
  `exclamation_count`         0.0994

These values describe the fitted model's use of the predictors. They do
not establish causal relationships. Word count and character count are
strongly related, so their importance should be interpreted with care.

## Visualizations

The Week 6 notebook generates the following charts:

1.  **Model metric comparison:** Compares accuracy, macro F1 and
    weighted F1 for all three approaches.
2.  **Class-wise recall and F1:** Shows Random Forest performance for
    each actual rating class.
3.  **Confusion matrix:** Displays actual versus predicted rating
    counts.
4.  **Training versus test macro F1:** Highlights the generalization
    gap.
5.  **Random Forest feature importance:** Ranks predictors by
    impurity-based importance.
6.  **Cross-validation results:** Shows mean scores and fold-to-fold
    standard deviation.

The notebook generates these charts during execution. A separate
`images/` directory is not required unless you choose to store exported
chart files in the repository.

## Business Impact and Recommendations

### Potential business application

A future application could use model predictions as an advisory signal
to help a human analyst prioritize reviews for inspection. A reviewer
would still examine the original customer feedback and decide whether it
should be routed for further investigation.

### Recommendations

1.  Keep the current model as an experimental baseline rather than
    deploying it for automated rating assignment.
2.  Validate product metadata and create a defensible skincare-only
    subset before making skincare-specific claims.
3.  Compare structured-feature models with TF-IDF text-only and combined
    text-plus-structured models.
4.  Use product-grouped train/test evaluation, such as grouping by
    `parent_asin`, to test performance on unseen products.
5.  Improve minority-class recall and report the associated precision
    trade-offs.
6.  Tune hyperparameters only within the training data and preserve an
    untouched final test set.
7.  Evaluate predicted probabilities and calibration before using
    confidence scores to prioritize reviews.
8.  Conduct a human-reviewed pilot and measure operational outcomes
    before claiming business value.

### Business impact not established

This experiment does not demonstrate increased revenue, improved
conversion, higher retention, reduced support costs or financial return
on investment. Such outcomes would require a separately designed
business pilot with measurable outcomes and an appropriate comparison.

## Limitations

  -----------------------------------------------------------------------
  Limitation                          Why it matters
  ----------------------------------- -----------------------------------
  Broad beauty dataset                The source is not verified as
                                      skincare-only, so results cannot
                                      represent the skincare market as a
                                      whole.

  First 10,000 source records         The working sample may reflect
                                      source ordering and may not
                                      represent the complete dataset.

  Imbalanced rating classes           Accuracy can be misleading when
                                      five-star reviews dominate.

  Structured predictors               The Week 5 model does not directly
                                      use the semantic content of review
                                      text.

  Weak minority-class recall          Two-star and three-star reviews are
                                      frequently missed.

  Training-test performance gap       The model has not demonstrated
                                      sufficient generalization.

  Random review-level split           It may not measure performance on
                                      completely unseen products.

  Impurity-based feature importance   Importance is not causal and can be
                                      affected by correlated predictors.

  No measured business KPI            Operational and financial benefits
                                      remain untested.
  -----------------------------------------------------------------------

## Running the Week 6 Evaluation

1.  Place all five Week 5 CSV inputs in `data/input/`.
2.  Activate the `skincare-ds` Conda environment.
3.  Install dependencies using `requirements.txt`.
4.  Launch JupyterLab from the repository root.
5.  Open `notebooks/Week6_Model_Evaluation.ipynb`.
6.  Confirm the input paths in the notebook point to `data/input/`.
7.  Select the `Python (skincare-ds)` kernel.
8.  Choose **Kernel → Restart Kernel and Run All Cells**.
9.  Confirm that all cells complete successfully.
10. Check the generated evaluation CSV files and visualizations.

## Generated Outputs

The notebook exports the following evaluation tables into `outputs/`:

-   `week6_evaluation_summary.csv`
-   `week6_random_forest_class_metrics.csv`

The six visualizations listed above can be exported to `figures/` if the
repository needs to include the generated chart images.

## Repository Contents

Update this section if your actual filenames or folder names differ.

``` text
week-6-skincare-review-nlp-analysis/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── input/
│       ├── week5_model_comparison.csv
│       ├── week5_overfitting_check.csv
│       ├── week5_random_forest_confusion_matrix.csv
│       ├── week5_random_forest_cross_validation.csv
│       └── week5_random_forest_feature_importance.csv
│
├── notebooks/
│   └── Week6_Model_Evaluation_and_Business_Impact.ipynb
│
├── outputs/
│   ├── week6_evaluation_summary.csv
│   └── week6_random_forest_class_metrics.csv
│
├── figures/
│   ├── model_metric_comparison.png
│   ├── classwise_recall_f1.png
│   ├── confusion_matrix.png
│   ├── train_test_macro_f1.png
│   ├── feature_importance.png
│   └── cross_validation.png
│
└── report/
    ├── Final_Internship_Project_Report_Muppur_Gnaneswar.docx
    └── Final_Internship_Project_Report_Muppur_Gnaneswar.pdf
```

Do not commit the full raw dataset, private credentials, access tokens
or unnecessary reviewer identifiers. Check the contents of all CSV files
and the dataset's redistribution terms before publishing them.

## Current Status

**Week 6 --- Model Evaluation, Reporting & Business Impact Communication
completed.**

Completed in this stage:

-   Loaded and inspected the Week 5 model evaluation outputs.
-   Compared the Majority Class Baseline, Decision Tree and Random
    Forest.
-   Reviewed accuracy, macro F1 and weighted F1.
-   Derived and analyzed class-wise precision, recall and F1-score.
-   Examined the Random Forest confusion matrix.
-   Compared training and held-out test performance.
-   Reviewed three-fold stratified cross-validation results.
-   Examined Random Forest feature importance.
-   Prepared visualizations and evaluation summary outputs.
-   Documented business recommendations, validation requirements and
    limitations.

**Not established by this stage:** production readiness, skincare-market
representativeness, improved revenue or customer retention, or a
measured financial return on investment.

## Final Project Conclusion

The Week 6 evaluation shows that Random Forest achieved the highest
macro F1 among the three tested approaches, while the Majority Class
Baseline achieved the highest accuracy because five-star reviews
dominate the working sample. The Random Forest still has weak recall for
two-star and three-star reviews and a substantial training-to-test macro
F1 gap.

The model should therefore be treated as an experimental baseline.
Product-grouped validation, text-based features, stronger minority-class
performance, probability calibration and human review are important next
steps before considering an operational application.

## References

-   Hugging Face Amazon Beauty Reviews dataset:
    https://huggingface.co/datasets/jhan21/amazon-beauty-reviews-dataset
-   Pandas documentation: https://pandas.pydata.org/docs/
-   NumPy documentation: https://numpy.org/doc/
-   Matplotlib documentation: https://matplotlib.org/stable/
-   Seaborn documentation: https://seaborn.pydata.org/
-   Scikit-learn model evaluation:
    https://scikit-learn.org/stable/modules/model_evaluation.html
-   Scikit-learn cross-validation:
    https://scikit-learn.org/stable/modules/cross_validation.html
-   Scikit-learn permutation importance:
    https://scikit-learn.org/stable/modules/permutation_importance.html
-   JupyterLab documentation: https://jupyterlab.readthedocs.io/

------------------------------------------------------------------------

**YuvaIntern --- Data Science with Python Analyst Internship**\
**Project:** Review-Informed Skincare Product Discovery Using NLP and
Data Analytics\
**Week:** 6 --- Model Evaluation, Reporting & Business Impact
Communication
