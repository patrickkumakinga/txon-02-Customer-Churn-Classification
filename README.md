# Customer Churn Classification

## 1. Project Overview

This project focuses on analyzing customer churn and building Machine Learning classification models to predict whether customers are likely to leave a telecommunications company.

The project uses the IBM Telco Customer Churn dataset.

The main objective is to explore customer behavior, identify factors associated with churn, train classification models, and evaluate their predictive performance.

## 2. Project Objectives

- Explore and understand the customer dataset.
- Perform data cleaning and preprocessing.
- Analyze customer churn patterns.
- Identify factors associated with customer churn.
- Apply One-Hot Encoding to categorical variables.
- Standardize numerical features.
- Train Logistic Regression, Decision Tree, and Random Forest models.
- Compare model performance using classification metrics.
- Analyze feature importance and model coefficients.
- Save trained models and evaluation results.

## 3. Dataset Description

The project uses the IBM Telco Customer Churn dataset.

The dataset contains:

- **Number of observations:** 7,043
- **Original columns:** 21
- **Input features after removing customerID:** 19
- **Target variable:** `Churn`

The target variable indicates whether a customer has left the company.

### Target Distribution

| Churn Status | Customers | Percentage |
|---|---:|---:|
| No Churn | 5,174 | 73.46% |
| Yes Churn | 1,869 | 26.54% |

### Data Preprocessing

The initial dataset contained 11 empty values in the `TotalCharges` column.

The following operations were performed:

- Converted `TotalCharges` to numerical format.
- Handled missing values.
- Saved the cleaned dataset.
- Removed `customerID` from the input features.
- Encoded the target variable (`No = 0`, `Yes = 1`).
- Applied One-Hot Encoding to categorical variables.
- Applied StandardScaler to numerical variables.
- Split the dataset into training and testing sets.

The dataset was divided into:

- **Training set:** 80% (5,634 observations)
- **Testing set:** 20% (1,409 observations)

After preprocessing, the dataset contained 45 features.

## 4. Technologies and Libraries

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## 5. Project Structure

```text
02_CLASSIFICATION/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── classification_analysis.ipynb
│
├── outputs/
│   ├── metrics/
│   ├── visualizations/
│   └── models/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 6. Exploratory Data Analysis (EDA)

The exploratory analysis included:

- Dataset inspection and descriptive statistics.
- Data quality assessment.
- Missing value analysis.
- Churn distribution analysis.
- Customer tenure analysis.
- Monthly charges analysis.
- Contract type analysis.
- Internet service analysis.
- Payment method analysis.
- Customer service and subscription analysis.
- Correlation analysis.

### Key Findings

The exploratory analysis revealed several patterns:

- Customers with month-to-month contracts have a higher churn rate.
- Customers who leave the company have a shorter average tenure.
- Customers with higher average monthly charges show a higher churn rate.
- Fiber optic customers have a higher churn rate than DSL customers.
- Customers using electronic checks have a higher churn rate.
- Customers without online security and technical support show higher churn rates.

These observations describe associations in the dataset and do not establish causal relationships.

## 7. Data Visualizations

The following visualizations were created during exploratory data analysis.

### 7.1 Churn Distribution

This chart shows the distribution of customers who stayed and those who left the company.

![Churn Distribution](outputs/visualizations/churn_distribution.png)

### 7.2 Churn by Contract Type

This visualization compares churn rates across different contract types.

![Churn by Contract](outputs/visualizations/churn_by_contract.png)

### 7.3 Customer Tenure by Churn

This boxplot compares customer tenure between customers who stayed and those who left.

![Tenure by Churn](outputs/visualizations/tenure_by_churn.png)

### 7.4 Monthly Charges by Churn

This visualization compares monthly charges between the two customer groups.

![Monthly Charges by Churn](outputs/visualizations/monthly_charges_by_churn.png)

### 7.5 Churn by Internet Service

![Churn by Internet Service](outputs/visualizations/churn_by_internet_service.png)

### 7.6 Churn by Payment Method

![Churn by Payment Method](outputs/visualizations/churn_by_payment_method.png)

### 7.7 Churn by Customer Characteristics

The following charts explore relationships between customer characteristics and churn.

**Senior Citizen**

![Churn by Senior Citizen](outputs/visualizations/churn_by_senior_citizen.png)

**Partner**

![Churn by Partner](outputs/visualizations/churn_by_partner.png)

**Dependents**

![Churn by Dependents](outputs/visualizations/churn_by_dependents.png)

**Gender**

![Churn by Gender](outputs/visualizations/churn_by_gender.png)

### 7.8 Churn by Subscribed Services

These visualizations explore the relationship between subscribed services and customer churn.

**Online Security**

![Churn by Online Security](outputs/visualizations/churn_by_online_security.png)

**Online Backup**

![Churn by Online Backup](outputs/visualizations/churn_by_online_backup.png)

**Device Protection**

![Churn by Device Protection](outputs/visualizations/churn_by_device_protection.png)

**Technical Support**

![Churn by Tech Support](outputs/visualizations/churn_by_tech_support.png)

**Streaming TV**

![Churn by Streaming TV](outputs/visualizations/churn_by_streaming_tv.png)

**Streaming Movies**

![Churn by Streaming Movies](outputs/visualizations/churn_by_streaming_movies.png)

**Phone Service**

![Churn by Phone Service](outputs/visualizations/churn_by_phone_service.png)

**Multiple Lines**

![Churn by Multiple Lines](outputs/visualizations/churn_by_multiple_lines.png)

### 7.9 Correlation Analysis

The correlation heatmap shows relationships between numerical features.

![Correlation Heatmap](outputs/visualizations/correlation_heatmap.png)

## 8. Machine Learning Models

Three classification algorithms were trained and evaluated.

### 8.1 Logistic Regression

Logistic Regression was used as a baseline classification model to predict customer churn.

It estimates the probability that a customer belongs to the churn class.

### 8.2 Decision Tree

Decision Tree is a tree-based classification algorithm that learns decision rules from the training data.

It helps identify patterns and relationships between customer characteristics and churn.

### 8.3 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve predictive performance and robustness.

## 9. Model Evaluation and Visualizations

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 9.1 Logistic Regression

**Confusion Matrix**

![Logistic Regression Confusion Matrix](outputs/visualizations/logistic_regression_confusion_matrix.png)

**Model Coefficients**

This visualization shows the most influential coefficients in the Logistic Regression model.

![Logistic Regression Coefficients](outputs/visualizations/logistic_regression_coefficients.png)

### 9.2 Decision Tree

**Confusion Matrix**

![Decision Tree Confusion Matrix](outputs/visualizations/decision_tree_confusion_matrix.png)

**Feature Importance**

This chart highlights the features that contributed most to the Decision Tree model.

![Decision Tree Feature Importance](outputs/visualizations/decision_tree_feature_importance.png)

### 9.3 Random Forest

**Confusion Matrix**

![Random Forest Confusion Matrix](outputs/visualizations/random_forest_confusion_matrix.png)

**Feature Importance**

This chart shows the most important features identified by the Random Forest model.

![Random Forest Feature Importance](outputs/visualizations/random_forest_feature_importance.png)

## 10. Final Model Comparison

The models were compared using Accuracy and F1-score for the positive class (`Yes Churn`).

| Model | Accuracy | F1-Score (Yes Churn) |
|---|---:|---:|
| Logistic Regression | 0.805536 | 0.604046 |
| Random Forest | 0.786373 | 0.547368 |
| Decision Tree | 0.721079 | 0.483574 |

### Results Interpretation

Logistic Regression achieved the best overall performance among the three models.

It obtained an accuracy of approximately 80.55% and an F1-score of approximately 60.40% for customers who churned.

Random Forest achieved an accuracy of 78.64%, while Decision Tree obtained 72.11%.

Logistic Regression was therefore selected as the best-performing model in this experiment based on the evaluated metrics.

However, its churn detection performance still leaves room for improvement.

## 11. Feature Analysis

Feature analysis was performed to understand which variables contribute most to model predictions.

The analysis included:

- Logistic Regression coefficients.
- Decision Tree feature importance.
- Random Forest feature importance.

Important features included customer tenure, total charges, monthly charges, contract type, and internet service.

These results can help identify customer characteristics associated with churn and support further business analysis.

## 12. Saved Outputs

The project contains:

- Cleaned dataset.
- Exploratory analysis metrics.
- Churn analysis visualizations.
- Correlation heatmap.
- Confusion matrices.
- Feature importance charts.
- Logistic Regression coefficients.
- Model comparison results.
- Preprocessing pipeline.
- Trained classification models.

All generated outputs are available in the `outputs/` directory.

## 13. Limitations

- The dataset contains more customers who stayed than customers who left.
- Logistic Regression achieved moderate F1-score performance for the churn class.
- The models may not capture every factor influencing customer churn.
- Feature importance and model coefficients indicate predictive associations, not causation.
- Further model optimization and validation are required before real-world deployment.

## 14. Installation and Execution

### Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd 02_CLASSIFICATION
```

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the notebook

```bash
jupyter notebook
```

Open:

`notebooks/classification_analysis.ipynb`

## 15. Future Improvements

- Perform hyperparameter optimization.
- Explore additional classification algorithms.
- Improve churn detection performance.
- Investigate class imbalance handling techniques.
- Apply cross-validation.
- Develop a predictive application using FastAPI.
- Build an interactive dashboard using React or Next.js.
- Explore the integration of Machine Learning into business decision-making systems.

## 16. Author

**Machine Learning Project – TXON Internship, Week 2**

**Project:** Customer Churn Classification
