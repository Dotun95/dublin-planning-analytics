# dublin-planning-analytics
Data mining and machine learning analysis of 18,981 Dublin planning decisions using Apriori association rules, temporal analysis, Ridge regression and KNN classification in Python.

# Mining Dublin Planning Applications (2022–2025)

## Project Overview

This project applies data mining and machine learning techniques to investigate planning application outcomes, decision processing times and temporal patterns across Dublin's four local authorities.

The analysis was conducted using 30,213 planning application records, of which 18,981 were retained following data cleaning and preparation.

This project was completed as part of the Data Mining and Machine Learning module of the MSc in Data Analytics at the National College of Ireland.

## Research Objectives

- Identify combinations of planning authority, application type and site-area characteristics associated with grant or refusal outcomes.
- Investigate temporal patterns in application volumes, grant rates, refusal rates and decision processing times.
- Evaluate the effectiveness of Ridge Regression in predicting planning application processing times.
- Assess the ability of k-Nearest Neighbours (KNN) to distinguish between granted and refused applications, particularly the minority refusal class.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Mlxtend
- Jupyter Notebook

## Dataset Overview

The dataset was obtained from the National Planning Applications dataset published on Ireland's open data portal.

**Data Source:** [National Planning Applications Dataset](https://data.gov.ie/en_GB/dataset/national-planning-applications)

| Dataset Characteristic | Value |
|---|---:|
| Original Records | 30,213 |
| Cleaned Records | 18,981 |
| Granted Applications | 16,728 |
| Refused Applications | 2,253 |
| Study Period | 2022–2025 |
| Local Authorities | 4 |

The analysis covers:

- Dublin City Council
- Fingal County Council
- South Dublin County Council
- Dún Laoghaire–Rathdown County Council

## Methodology

### 1. Data Cleaning and Preparation

The data preparation process involved:

- Missing value identification
- Standardisation of decision labels
- Removal of invalid and irrelevant records
- Duplicate record detection and removal
- Date conversion and validation
- Feature engineering
- Categorical variable encoding
- Missing predictor value imputation

Following data cleaning, 18,981 planning applications with clear grant or refusal outcomes were retained for analysis.

### 2. Exploratory Data Analysis

Exploratory data analysis was conducted to investigate:

- Distribution of planning application decisions
- Application volumes across local authorities
- Distribution of decision processing times
- Descriptive statistics
- Correlations between numerical variables
- Class imbalance

![Planning Decision Distribution](figures/decision_class_balance.png)

#### Key Findings

- Granted applications accounted for 88.1% of the cleaned dataset.
- Refused applications accounted for 11.9%, indicating significant class imbalance.
- Dublin City Council recorded the highest number of retained applications, with 7,253 records.
- The median decision processing time was 55 days.
- The mean decision processing time was approximately 75.52 days.

### 3. Association Rule Mining

The Apriori algorithm was implemented to identify combinations of planning authority, application type and site-area characteristics associated with planning outcomes.

The analysis involved:

- Site-area discretisation
- Transaction encoding
- Frequent itemset generation
- Association rule generation
- Evaluation using support, confidence and lift

A minimum support threshold of 0.005 and a minimum confidence threshold of 0.10 were applied.

A total of 610 association rules were generated before final filtering.

#### Selected Association Rules

| Planning Authority | Site Area Group | Outcome | Confidence | Lift |
|---|---|---|---:|---:|
| South Dublin | 206–360 | GRANT | 95.95% | 1.087 |
| Fingal | Above 840 | REFUSE | 22.60% | 1.928 |
| Fingal | 360–840 | REFUSE | 18.09% | 1.543 |
| Dún Laoghaire–Rathdown | Above 840 | REFUSE | 17.47% | 1.491 |

All rules displayed above relate to the PERMISSION application type.

![Refusal Association Rules](figures/refusal_rule_comparison.png)

The strongest refusal association rule recorded a lift of 1.93, indicating that the identified combination was associated with approximately 1.93 times the baseline refusal rate in the eligible association mining dataset.

These relationships represent statistical associations rather than causal effects.

### 4. Temporal Analysis

Temporal analysis was conducted to investigate changes in planning application volumes, grant rates, refusal rates and median decision processing times between 2022 and 2025.

![Annual Planning Application Volumes](figures/annual_application_volume.png)

![Annual Planning Trends](figures/annual_planning_trends.png)

#### Grant Rate Comparison

| Planning Authority | 2022 | 2025 |
|---|---:|---:|
| Dublin City Council | 86.83% | 91.35% |
| Dún Laoghaire–Rathdown | 85.83% | 89.70% |
| Fingal County Council | 82.29% | 81.58% |
| South Dublin County Council | 87.91% | 95.27% |

South Dublin County Council recorded an increase of 7.36 percentage points in its grant rate between 2022 and 2025.

Fingal County Council's median decision processing time increased from 49 days to 54 days during the same period.

All reported rates and volumes relate to the retained grant and refusal decisions rather than every planning submission.

### 5. Predictive Modelling

A chronological data splitting approach was adopted for both the regression and classification models.

| Dataset | Period | Observations |
|---|---|---:|
| Training | 2022–2023 | 9,379 |
| Validation | 2024 | 4,833 |
| Testing | 2025 | 4,769 |

This approach preserves the chronological ordering of applications and reduces the risk of temporal data leakage compared with randomly mixing applications across years.

Decision outcomes and decision dates were excluded from the prediction inputs.

### 6. Ridge Regression

Ridge Regression was implemented to predict the number of calendar days between application receipt and decision.

Three feature combinations were evaluated:

1. Planning Authority
2. Planning Authority and Application Type
3. Planning Authority, Application Type and Site Area

Regularisation parameters of 0.1, 1 and 10 were evaluated using the validation dataset.

#### Validation Results

| Model | Alpha | Validation MAE |
|---|---:|---:|
| Ridge Model 1 | 10 | 38.27 |
| Ridge Model 2 | 10 | 36.7059 |
| Ridge Model 3 | 10 | 36.7082 |

Ridge Model 2 was selected because it achieved the lowest validation Mean Absolute Error, although its performance was very close to that of Model 3.

#### Test Performance

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error | 35.06 days |
| Mean Squared Error | 2,857.79 days² |
| Mean Absolute Percentage Error | 43% |
| R² Score | -0.10 |

The negative R² score indicates that the model performed worse than the test-set mean reference under squared-error evaluation, highlighting the limitations of the selected predictors.

### 7. K-Nearest Neighbours Classification

KNN classification was implemented to distinguish granted applications from refused applications using information available at application submission.

Three feature combinations were evaluated using different values of k, ranging from 1 to 7.

| Model | Selected K | Validation Refusal F1 |
|---|---:|---:|
| KNN Model 1 | 3 | 0.1142 |
| KNN Model 2 | 1 | 0.2094 |
| KNN Model 3 | 1 | 0.1718 |

KNN Model 2 was selected because it achieved the highest refusal-class F1 score on the validation dataset.

![Model Validation Comparison](figures/validation_model_comparison.png)

#### Classification Results

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| GRANT | 0.91 | 0.63 | 0.74 | 4,259 |
| REFUSE | 0.13 | 0.46 | 0.20 | 510 |
| Macro Average | 0.52 | 0.55 | 0.47 | 4,769 |
| Weighted Average | 0.82 | 0.61 | 0.69 | 4,769 |

Overall classification accuracy: 61.3%.

![KNN Confusion Matrix](figures/knn_confusion_matrix.png)

The selected model correctly identified 236 of the 510 refused applications, achieving a refusal recall of approximately 46.3%.

However, the relatively low precision indicates a substantial number of false positives, highlighting the challenges of classification using imbalanced data.

## Key Findings

- Significant class imbalance exists between granted and refused planning applications.
- Association rule mining identified meaningful combinations of planning authority, application type and site area associated with decision outcomes.
- Planning application outcomes and processing times varied across local authorities and time periods.
- Planning authority and application type formed the best-performing feature combination on the validation data for both predictive tasks.
- Both predictive models demonstrated limitations, highlighting opportunities for additional feature engineering and model optimisation.

## Limitations and Future Improvements

- Investigate class imbalance techniques such as class weighting and resampling.
- Evaluate alternative regression and classification algorithms.
- Introduce additional submission-time explanatory variables.
- Compare model performance against appropriate baseline models.
- Investigate outliers and unusually long decision processing times.
- Strengthen chronological validation by considering when historical decision outcomes became available.
- Validate association rules across independent time periods.

## Installation

Install the required Python libraries:

    pip install -r requirements.txt

Place the authorised datasets in the data directory and execute the Jupyter notebooks in sequence.

## Author
**Dotun Farombi**


MSc Data Analytics  
National College of Ireland
