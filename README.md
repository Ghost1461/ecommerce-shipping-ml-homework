# E-Commerce Shipping Delivery Prediction Using Machine Learning

## Project Overview

This project is developed as part of the **CME 4403 Machine Learning** course.

The main objective is to predict whether an e-commerce shipment will be delivered on time using different machine learning classification algorithms.

The project compares four classification models, evaluates their performance, and investigates the effects of hyperparameter tuning.

## Dataset

**Dataset:** E-Commerce Shipping Data

**Source:** [Kaggle – E-Commerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics)

The dataset contains **10,999 records** describing e-commerce shipments and their associated characteristics.

Some of the features include:

- Warehouse block
- Mode of shipment
- Customer care calls
- Customer rating
- Product cost
- Prior purchases
- Product importance
- Discount offered
- Product weight

**Target Variable:** `Reached.on.Time_Y.N`

- `0`: Delivered on time
- `1`: Not delivered on time (delayed)

## Machine Learning Models

The following classification algorithms were implemented and compared:

1. **K-Nearest Neighbors (KNN)**
2. **Decision Tree Classifier**
3. **Logistic Regression**
4. **Random Forest Classifier**

## Methodology

1. **Exploratory Data Analysis (EDA)**

   - Dataset inspection
   - Missing value and duplicate analysis
   - Feature distributions and class distribution
   - Correlations, delay rates by shipment mode, discount binning
   - Outlier analysis (IQR rule)
   - Relationship between row order (`ID`) and the target
2. **Data Preprocessing**

   - No missing values, so no imputation
   - `ID` excluded from the features
   - One-hot encoding of categorical features
   - Standardization for KNN and Logistic Regression only
   - Stratified 80/20 train-test split (`random_state=42`)
3. **Model Training**

   - Preprocessing and model combined in a scikit-learn `Pipeline`
   - 5-fold stratified cross-validation, grid search on ROC AUC (training set only)
   - Default vs. tuned comparison and training/validation curves for each model
4. **Model Evaluation**

   - Accuracy, precision, recall, F1-score, ROC-AUC
   - Confusion matrices and ROC curves on the test set
5. **Model Comparison**

   - Two baselines: always predicting "delayed", and the rule "delayed if discount > 10"
   - Experiments without `Discount_offered` and without customer calls and rating
   - Strengths and limitations of each algorithm

## Results (test set)

| Model | Accuracy | ROC AUC |
|---|---|---|
| Random Forest | 0.675 | 0.748 |
| Decision Tree | 0.674 | 0.747 |
| KNN | 0.671 | 0.734 |
| Logistic Regression | 0.637 | 0.730 |
| *Always predict "delayed"* | 0.597 | 0.500 |

Key findings:

- Decision Tree and Random Forest perform about equally well; the Decision Tree is preferred because it is simpler.
- All shipments with `Discount_offered` above 10 are delayed, and every record with an `ID` up to 3135 is delayed. In the remaining rows the features say very little about delay, which limits every model.
- Tuning helps the Decision Tree the most (cross-validated ROC AUC 0.63 to 0.74). These patterns are associations, not proof that discounts cause delays.

See the notebook for all tables and figures and the report for the full discussion.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Project Structure

```Shell
ecommerce-shipping-ml-homework/
│
├── ecommerce_shipping_ml.ipynb   # EDA, preprocessing, models, evaluation (run top to bottom)
├── report/
│   ├── ML_final_report.pdf
│   └── ML_final_report.docx
│
├── README.md
├── .gitignore
└── Train.csv
```

`data_preprocessing.ipynb` is the earlier EDA and preprocessing notebook; its content is included as Parts 1 and 2 of `ecommerce_shipping_ml.ipynb`.

## How to Run

1. Install the packages listed above.
2. Keep `Train.csv` in the same folder as the notebook.
3. Open `ecommerce_shipping_ml.ipynb` and choose **Run All**. It takes a few minutes on a laptop.

## Course Information

**Course:** CME 4403 – Machine Learning

**Department:** Computer Engineering

**University:** Dokuz Eylül University

**Academic Year:** 2026–2027

## References

- [E-Commerce Shipping Dataset – Kaggle](https://www.kaggle.com/datasets/prachi13/customer-analytics)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
