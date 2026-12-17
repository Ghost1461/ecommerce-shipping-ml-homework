# E-Commerce Shipping Delivery Prediction

Term project for **CME 4403 Machine Learning** (Dokuz Eylül University, 2026–2027 fall semester).

**Task:** binary classification. Predict whether an e-commerce shipment is delayed (`Reached.on.Time_Y.N`: 0 = on time, 1 = delayed) from 10 shipment, product and customer features.

## Dataset

[E-Commerce Shipping Data (Kaggle)](https://www.kaggle.com/datasets/prachi13/customer-analytics): 10,999 shipments, 59.7% delayed. The file `Train.csv` is included in this repository.

## Files

| File | Content |
|---|---|
| `ecommerce_shipping_ml.ipynb` | Everything: EDA, preprocessing, tuning of four models, evaluation, error analysis, fairness check |
| `data_preprocessing.ipynb` | Earlier EDA and preprocessing notebook; its content is Parts 1 and 2 of the main notebook |
| `Train.csv` | The dataset |
| `requirements.txt` | Python dependencies |
| `report/Final_Report_IEEE.pdf`, `.docx` | Final report in the IEEE conference template |
| `presentation/Final_Presentation.pptx` | 24-slide final presentation (with animations and speaker notes) |
| `report/figures/`, `report/results.json` | Figures and tables written by the notebook (used in the report) |

## How to run

1. Install Python 3.10 or newer, then the dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Open `ecommerce_shipping_ml.ipynb` (Jupyter or VS Code) with `Train.csv` in the same folder.
3. Choose **Run All**. It takes a few minutes and uses all CPU cores for the model search.

## Method in short

- Stratified 80/20 train-test split (`random_state=42`); the test set is used only for the final evaluation.
- One-hot encoding for categorical features; standardization for KNN and Logistic Regression only. Preprocessing is inside a scikit-learn `Pipeline`, so it is fitted on training folds only.
- Models: K-Nearest Neighbors, Logistic Regression, Decision Tree, Random Forest.
- Hyperparameters chosen with grid search and 5-fold stratified cross-validation on the training set (ROC AUC); all random seeds are 42.
- Evaluation: accuracy, precision, recall, F1, ROC AUC, confusion matrices, a "without discount / calls and rating / gender" experiment, error analysis and a gender fairness check.

## Results (test set)

| Model | Accuracy | ROC AUC |
|---|---|---|
| Random Forest | 0.675 | 0.748 |
| Decision Tree | 0.674 | 0.747 |
| KNN | 0.671 | 0.734 |
| Logistic Regression | 0.637 | 0.730 |
| *Always predict "delayed"* | 0.597 | 0.500 |

Every shipment with `Discount_offered` above 10, and every record with an `ID` up to 3135, is delayed. In the remaining rows the features say very little about delay, which limits all models. See the report for details and limitations.

## Acknowledgments

- Dataset: Kaggle, "E-Commerce Shipping Data" (link above).
- Libraries: pandas, NumPy, scikit-learn, Matplotlib, Seaborn.
- AI assistance: **the project design and plan are the authors' own** (the problem, the dataset, the choice of the four models, the analysis plan, and the earlier progress report and EDA/preprocessing notebook), and the authors directed and reviewed all work. **Most of the implementation and writing was done with Claude (Anthropic), an AI assistant**: the modeling, error-analysis and fairness code, the figures, this README, the report text and the presentation.
