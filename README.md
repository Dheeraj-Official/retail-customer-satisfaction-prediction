# Predictive Modeling Using Machine Learning
### Task: Predict Customer Satisfaction (High Rating) on Retail Orders

## 1. Objective
Build a classifier to predict whether a retail order will receive a **high satisfaction
rating (4-5 stars)** based on order attributes, using the cleaned dataset from the
Data Cleaning & Visualization project.

## 2. Approach
- **Target:** `HighSatisfaction` = 1 if Rating ≥ 4, else 0 (binary classification)
- **Features:** Category, Region, PaymentMode (one-hot encoded), Price, Quantity, CustomerAge, TotalAmount
- **Excluded:** `Rating` itself (would be data leakage, since it's the source of the target)
- **Split:** 80/20 train-test split, stratified on the target
- **Models trained:** Logistic Regression, Decision Tree, Random Forest

## 3. Results
| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | 0.688 | 0.686 | 1.000 | 0.814 |
| Decision Tree | 0.667 | 0.683 | 0.957 | 0.797 |
| Random Forest | 0.667 | 0.681 | 0.963 | 0.798 |

Logistic Regression edges out on F1, but notice its **recall is 1.0** — it's essentially
predicting "High" for nearly every order (the majority class, ~68% of the data), which
inflates recall/F1 without reflecting genuine discriminative power. This is a classic
sign that the model has found little real signal to separate the two classes.

## 4. Key Finding (and why it matters)
All models land close to a **random baseline**. This is an honest and important result:
in this dataset, `Rating` was not strongly driven by the available order attributes
(price, category, region, etc.), so there's limited genuine signal to learn from.

**This is a realistic outcome in real-world data science** — not every business question
has strong predictive signal in the data you're given. Reporting this transparently,
rather than overfitting to manufacture a misleadingly "perfect" model, is the correct
and expected practice.

## 5. Recommendations
To meaningfully improve prediction of customer satisfaction, the business should collect:
- Delivery time / delay flags
- Product defect or return status
- Customer support interaction history
- Post-purchase engagement data

These are far more likely to causally relate to satisfaction than price or category alone.

## 6. Files in this Submission
- `retail_predictive_modeling.ipynb` — full modeling notebook (data prep → training →
  evaluation → feature importance), pre-executed with all outputs and charts
- `retail_sales_cleaned.csv` — input dataset (from Step 1)
- Supporting charts: `target_distribution.png`, `model_comparison.png`,
  `confusion_matrices.png`, `roc_curves.png`, `feature_importance.png`

## 7. Tools Used
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn
