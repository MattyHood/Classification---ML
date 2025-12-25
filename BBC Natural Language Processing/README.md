# BBC News Article Classification (Natural Language Processing)

This project builds a text classifier to predict BBC news article categories using **TF-IDF vectorisation** and **Logistic Regression**.
The goal was to develop a clear, well-structured NLP pipeline and demonstrate model optimisation using both PDSS and GridSearchCV.

---

## 1. Approach

### **TF-IDF Vectorisation**
Articles were converted into numerical features using TF-IDF (`max_features=5000`).
This method works extremely well for topic-based text and provides clean, interpretable features.

### **Baseline Model**
A Logistic Regression classifier (via PDSS) was trained on the TF-IDF matrix.
The baseline already performed strongly, showing that the feature space was well-separated.

---

## 2. Hyperparameter Tuning

Two optimisation approaches were used:

- **PDSS random search:** to quickly identify promising ranges.
- **GridSearchCV:** to refine the search around the strongest region.

The tuning focused mainly on:

- `C` (regularisation strength)
- `max_iter` (solver convergence)
- `solver` (lbfgs / newton-cg)

### **Best Parameters**
```python
{'C': 4, 'max_iter': 25, 'penalty': 'l2', 'solver': 'lbfgs'}
```
### 3. Final Performance
> - Metric	Score
> - Test Accuracy	98.88%
> - Precision	98.99%
> - Recall	98.96%
> - F1-Score	98.97%

### 4. Key Insights

> - TF-IDF + Logistic Regression is a highly effective classical NLP approach for this dataset

> - Hyperparameter tuning mainly served to validate the configuration rather than improve it dramatically

> - The final accuracy (~99%) is close to the known performance ceiling for BBC news classification
