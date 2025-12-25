# Customer Churn Prediction — Credit Card Attrition
**Machine Learning Classification Project**

## Overview
This project predicts credit card customer churn using machine learning techniques.  
It uses the [Kaggle Credit Card Customers dataset](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) and applies several classification models, including **Random Forest** and **Gradient Boosting**, with hyperparameter tuning to optimise performance.

**Final model performance:**
- **Test Accuracy:** 96.5%
- **AUC:** 0.9909
- **High Recall**, making it suitable for customer retention strategies.

The project also utilises a custom Python toolkit, **PDSS (Python Data Science Support Tools)**, to simplify model training, evaluation, and cross-validation.

---

## Dataset
- **Source:** [Kaggle](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)  
- **Records:** 10,127 customers  
- **Features:** Behavioural, demographic, and account activity variables  
- **Target:** `Attrition_Flag`  
- Final two columns removed as per dataset guidance

---

## Data Preparation
Steps included:  
1. Removing irrelevant columns  
2. Handling categorical variables via **one-hot encoding**  
3. Validating class balance  
4. Building both numeric-only and fully encoded feature sets  
5. **Train/test split** using PDSS toolkit defaults  

---

## Models Tested

| Model                 | Status           |
|-----------------------|----------------|
| Logistic Regression   | Baseline       |
| Random Forest         | Strong performance |
| Gradient Boosting     | Best overall   |
| AdaBoost              | Compared       |
| KNN                   | Tested         |
| SVM                   | Tested         |

---

## PDSS Toolkit Functions Used
- `train_classifier()` — trains single or multiple models  
- `validate_model()` — 5-fold cross-validation  
- Automated metric printing  
- Confusion matrix plotting  
- RandomizedSearchCV-based hyperparameter tuning  

---

## Model Results
### Best Model: GradientBoostingClassifier
After hyperparameter tuning (`n_iter=40`, parallel processing):  

**Test Set Performance:**
- Accuracy: **96.50%**  
- Precision: **97.02%**  
- Recall: **98.89%**  
- F1 Score: **97.95%**  
- AUC: **0.9909**  

**Cross-validation (5-fold):**
- Mean Accuracy: 0.926  
- Std Dev: 0.050 (good stability)

---

## ROC Curve
A custom ROC function was used to evaluate binary class separability:  

**AUC Score:** 0.9909  

> This indicates the model is highly effective at ranking customers by churn risk.

---

## Key Insights
- Behavioural and categorical features strongly influence churn predictions  
- **Gradient Boosting** outperforms other models in precision, recall, and stability  
- Model can be operationalised to:  
  - Rank customers by risk  
  - Support targeted retention campaigns  
  - Prioritise outreach to high-risk profiles
