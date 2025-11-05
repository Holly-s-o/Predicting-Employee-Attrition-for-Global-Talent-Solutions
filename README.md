# Predicting Employee Attrition for Global Talent Solutions
This project explores employee attrition patterns within a corporate workforce and builds a predictive model to identify employees who are most likely to leave.
The analysis helps Global Talent Solutions proactively manage retention strategies by using data-driven insights to improve employee satisfaction and reduce turnover costs.

## Objectives

* Identify the key factors driving employee attrition.
* Build a machine learning model that predicts whether an employee is likely to leave.
* Provide evidence-based recommendations for talent retention and workforce planning.
* Visualize trends in employee demographics, job satisfaction, and performance.

## Dataset Description

The dataset includes demographic, job-related, and performance attributes such as:

* Age, gender, and marital status
* Job role, department, and salary
* Years at the company and number of promotions
* Job satisfaction, work-life balance, and overtime
* Attrition status (target variable)

Target Variable: Attrition (Yes / No)

## Data Preprocessing

Key cleaning and preparation steps:
1. Removed duplicate and irrelevant records.
2. Converted categorical variables (e.g., Department, JobRole, MaritalStatus) using Label Encoding and One-Hot Encoding.
3. Scaled continuous features (e.g., Age, MonthlyIncome, YearsAtCompany) with StandardScaler.
4. Handled class imbalance using SMOTE (Synthetic Minority Oversampling Technique).
5. Split dataset into training (80%) and testing (20%) sets.

```python
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()

# Encode categorical columns
encoder.fit(data["Gender"])
data["Gender"] = encoder.fit_transform(data["Gender"])
data["OverTime"] = encoder.fit_transform(data["OverTime"])
data["Attrition"] = encoder.fit_transform(data["Attrition"])

# Scale numerical data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data[num_cols_to_scale] = scaler.fit_transform(data[num_cols_to_scale])

# Balance classes
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
```

## Exploratory Data Analysis (EDA)

### Key Insights

* Age & Attrition: Younger employees (<30 years) are more likely to leave.
* Overtime: Employees working overtime show a high attrition rate.
* Job Satisfaction: Attrition is inversely correlated with satisfaction levels.
* Tenure: Most exits occur within the first 3 years.
* Income: Employees with lower monthly income tend to leave more frequently.

## Visualization Examples

* Attrition by Department and Job Role
* Monthly Income vs. Attrition Status
* Attrition Count by Overtime and Work-Life Balance

## Model Building

Several algorithms were tested:
* Logistic Regression
* Random Forest Classifier
* Gradient Boosting
* Support Vector Machine (SVM)

The **Random Forest** model performed best in terms of accuracy, precision, and interpretability.

```python
from sklearn.ensemble import RandomForestClassifierr
# Model Initialization
rf_model = RandomForestClassifier(random_state=42)
# Model Training
rf_model.fit(X_train, y_train)
# Predict on the test set 
y_pred = rf_model.predict(X_test)
report = classification_report(y_test,y_pred)
print("Random Forest Report")
print(report)
```

## Model Performance

| Metric        | Score |
| :------------ | ----: |
| **Accuracy**  |  0.82 |
| **Precision** |  0.79 |
| **Recall**    |  0.87 |
| **F1 Score**  |  0.83 |

The model achieved strong predictive power, making it useful for HR analytics and proactive retention planning.

## Feature Importance

Top predictive features influencing attrition:

1. Overtime
2. Monthly Income
3. Job Satisfaction
4. Years at Company
5. Work-Life Balance
6. Age

These features help HR departments identify potential flight risks early.

## Insights & Recommendations

1. Monitor Overtime: Implement limits or compensation plans to reduce burnout.
2. Focus on Early-Career Employees: Provide mentorship and career growth opportunities.
3. Improve Job Satisfaction: Regular surveys and feedback channels.
4. Enhance Compensation Fairness: Review salary structures for lower bands.
5. Retention Analytics Dashboard: Build real-time dashboards for HR to track risk indicators.

## Tech Stack

* Language: Python
* Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Imbalanced-learn
* Model: Random Forest Classifier
* Tools: Jupyter Notebook

## Next Steps

* Integrate SHAP values for model interpretability.
* Develop a Streamlit dashboard for HR use.
* Extend the analysis to predict promotion likelihood and employee satisfaction trends.

## Author

**Holiness Segun-Olufemi**
Public Policy Professional | Data Scientist | Researcher
