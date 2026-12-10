# Amazon Review Sentiment Classification

Classifying 34,627 Amazon product reviews as negative, neutral, or positive when 93% of them are positive. The project compares regularization and class-imbalance techniques to find models that actually catch unhappy customers instead of just predicting "positive" for everything.

*Michelle Adamson · IFI 8420 Machine Learning, Georgia State University (Spring 2026)*

## The problem

A model that labels every review "positive" scores 93% accuracy and is useless: the reviews a business most needs to see are the rare negative and neutral ones. The baseline model here hit 89% accuracy but caught only 30% of negative reviews, missing 360 of the 462 negative and neutral reviews in the test set.

**Goal:** catch substantially more negative and neutral reviews while keeping overall performance acceptable.

![Class distribution](images/class_imbalance.png)

| Class | Reviews | Share |
|---|---|---|
| Positive (4–5 stars) | 32,316 | 93.3% |
| Neutral (3 stars) | 1,499 | 4.3% |
| Negative (1–2 stars) | 812 | 2.3% |

## Approach

**Features (5,008 total)**
- TF-IDF on unigrams and bigrams (5,000 features)
- 8 engineered features: word count, character count, exclamation marks, question marks, all-caps words, negative-word count, positive-word count, and average word length (standardized)

**Experimental design:** a 2×2 grid of regularization × imbalance handling, plus an unregularized baseline:

| | Class weights | SMOTE |
|---|---|---|
| **L2 logistic regression** | ✓ | ✓ |
| **Random Forest** (depth and leaf-size limits) | ✓ | ✓ |

**Evaluation:** stratified 80/20 split (6,926 test reviews). TF-IDF, scaling, and SMOTE were all fit on training data only. Models were judged on minority-class recall and F1, not accuracy.

## Results

| Model | Negative recall | Neutral recall | Negative F1 | Neutral F1 | Accuracy |
|---|---|---|---|---|---|
| Baseline (no regularization) | 30% | 18% | 0.29 | 0.15 | 89% |
| L2 + class weights | 56% | 43% | 0.33 | 0.22 | 83% |
| L2 + SMOTE | 52% | 36% | 0.33 | 0.21 | 85% |
| Random Forest + class weights | **67%** | **45%** | 0.25 | 0.18 | 75% |
| Random Forest + SMOTE | 49% | 34% | **0.35** | **0.24** | **87%** |

![Confusion matrices](images/confusion_matrices.png)

**Key findings**
- **Imbalance handling more than doubled minority detection.** Random Forest with class weights caught 242 of 462 negative and neutral reviews, versus 102 for the baseline (+137%).
- **Recall and precision trade off sharply.** That same model also flagged about 1,500 positive reviews as negative or neutral. Random Forest with SMOTE caught fewer (180) but had the best F1 and kept 87% accuracy.
- **Engineered features mattered.** Negative-word count and positive-word count were the two most important features in the Random Forest, ahead of every TF-IDF term. Six of the eight engineered features ranked in the top 20.
- **Neutral is the hardest class.** Neutral reviews share vocabulary with both other classes (one-vs-rest AUC of 0.71–0.77, versus 0.86–0.90 for negative).

![ROC curves](images/roc_curves.png)

## Recommendation

- **Random Forest + SMOTE** for production, when human review capacity is limited. It has the best F1 and the fewest false alarms.
- **Random Forest + class weights** when missing an unhappy customer costs more than reviewing extra flags.
- **Workflow:** the model flags reviews, a person verifies them, and the team responds within 24 hours.

## Limitations and next steps

- No cross-validation or hyperparameter search, because of compute limits. Results come from a single train/test split.
- Minority-class F1 stays modest (0.35 at best), so there's room to improve.
- Next steps: per-class threshold tuning, 5-fold stratified cross-validation with grid search, ensembles, and transformer models such as BERT.

## Files

| File | Contents |
|---|---|
| `IFI_Final_Sentiment_Modeling.ipynb` | Full pipeline: data prep, feature engineering, 5 models, and evaluation, with outputs |
| `Final_Report.pdf` | 14-page written report |
| `sentiment_presentation.html` | 16-slide presentation (download and open in a browser) |
| `images/` | Charts from the notebook |

## Data

Amazon product reviews (34,627 reviews with rating and review text), provided through Georgia State University coursework. The data file is not included in this repository. To re-run the notebook, place it at `data/product_reviews_with_sentiment.csv`.

## Tools

Python · scikit-learn · imbalanced-learn (SMOTE) · pandas · NumPy · matplotlib · seaborn
