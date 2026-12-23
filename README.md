# diabetes-prediction-ml
Predicting Diabetes Status from Raw Public Health Survey Data using Machine Learning.
# Member 1 – Data Collection & Exploratory Data Analysis

## 1. Overview

The main responsibility of Member 1 is to collect, explore, and analyze the dataset used in the Diabetes Prediction Machine Learning project.

This phase aims to understand the dataset structure, identify data quality issues, analyze the target variable, explore relationships between health indicators, and identify relevant features for diabetes prediction.

The dataset is based on the **BRFSS 2025 (Behavioral Risk Factor Surveillance System)** and contains information about health conditions, demographic characteristics, and lifestyle habits.

### Main objectives

- Collect and organize the BRFSS 2025 dataset.
- Explore the dataset structure and variables.
- Identify missing values and special response codes.
- Define the binary target variable.
- Analyze class imbalance.
- Perform Exploratory Data Analysis (EDA).
- Investigate BMI distribution and outliers.
- Analyze lifestyle variables and correlations.
- Identify relevant features for the prediction task.
- Implement a Python data-loading module.

---

## 2. Dataset Collection

### Dataset information

The project uses a reduced dataset extracted from BRFSS 2025.

| Property | Value |
|---|---|
| Dataset | BRFSS 2025 |
| Total observations | 1,000 |
| Total columns | 21 |
| Input features | 20 |
| Target variable | DIABETE4 |
| File format | Excel (.xlsx) |

### Dataset location

```text
data/
└── BRFSS_2025_1000_21_colonnes.xlsx
```

The dataset contains health-related information, including:

- Age
- BMI (Body Mass Index)
- Smoking status
- Alcohol consumption
- Physical activity
- Sleep duration
- Fruit and vegetable consumption
- General health indicators
- Other demographic and health variables

The objective is to use these variables to identify patterns associated with diabetes.

---

## 3. Dataset Exploration

The first step was to examine the dataset and understand its structure.

The following elements were checked:

- Number of rows and columns.
- Feature names and data types.
- First and last observations.
- Statistical descriptions.
- Unique values in important variables.
- General distribution of the data.

### Dataset dimensions

```text
Dataset shape: (1000, 21)
Features shape: (1000, 20)
Target shape: (1000,)
```

This confirms that the dataset contains 1,000 observations, 20 input features, and one target variable.

### Why is this step important?

Understanding the dataset structure helps identify potential problems before applying preprocessing techniques or training Machine Learning models.

---

## 4. Missing Values and Special Codes Analysis

BRFSS datasets may contain special codes representing unknown, refused, or unavailable responses.

These values must be distinguished from valid observations.

### Analysis results

| Category | Number of cells |
|---|---:|
| Missing values (NaN) | 459 |
| Special response codes | 443 |
| Total problematic cells | 902 |
| Total dataset cells | 21,000 |

The problematic cells represent approximately **4.30%** of the complete dataset.

### Important observation

The variable `INCOME3` contains the highest proportion of missing values, approximately 20.5%.

### Why is this analysis important?

Missing values and special codes can negatively affect Machine Learning algorithms.

Identifying them allows the preprocessing phase to apply appropriate treatment techniques, such as:

- Median imputation for numerical variables.
- Mode imputation for categorical variables.
- Conversion of invalid response codes into missing values.

These preprocessing operations are handled in the subsequent preprocessing phase.

---

## 5. Target Variable Definition

The original target variable is `DIABETE4`.

It represents the respondent's diabetes status.

For the Machine Learning task, the original variable is transformed into a binary classification target called `Y`.

### Binary target mapping

| Original DIABETE4 value | Meaning | New target Y |
|---|---|---|
| 1 | Yes | 1 – Diabetic |
| 2 | No | 0 – Non-diabetic |
| 3 | No, prediabetes | 0 – Non-diabetic |
| 4 | No, gestational diabetes | 0 – Non-diabetic |

Unknown or invalid target responses are excluded from the valid target analysis.

### Valid observations

Out of the initial 1,000 observations, 999 have valid target responses.

### Final classification objective

The project is treated as a **Binary Classification Problem**:

- Class 0: Non-diabetic.
- Class 1: Diabetic.

---

## 6. Class Imbalance Analysis

After defining the target variable, the distribution of both classes was analyzed.

### Results

| Class | Observations | Percentage |
|---|---:|---:|
| Non-diabetic (0) | 860 | 86.09% |
| Diabetic (1) | 139 | 13.91% |
| Total | 999 | 100% |

### Imbalance ratio

The dataset presents a class imbalance of approximately:

**6.19 : 1**

This means that the non-diabetic class is approximately 6 times larger than the diabetic class.

### Why is this a problem?

A Machine Learning model trained on imbalanced data may become biased toward the majority class.

For example, a model could predict non-diabetic for most observations and still obtain relatively high accuracy while failing to identify many diabetic individuals.

### Proposed solution

This issue is addressed during the preprocessing phase through oversampling of the minority class in the training data.

---

## 7. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the distributions of important variables and identify potential relationships with diabetes status.

The analysis included:

- Distribution plots.
- Histograms.
- Boxplots.
- Comparison between diabetic and non-diabetic groups.
- Correlation analysis.

### 7.1 Age Distribution by Diabetes Status

A histogram with density curves was created to compare the age distributions of both classes.

**Main observation:**

The diabetic group presents a higher concentration of observations among older individuals.

This suggests an association between age and diabetes status in the analyzed sample.

### 7.2 BMI Distribution by Diabetes Status

A boxplot was created to compare BMI values between diabetic and non-diabetic individuals.

BMI (Body Mass Index) is an indicator calculated using weight and height.

**Main observations:**

- The diabetic group has a higher median BMI.
- The non-diabetic group has a lower median BMI.
- Several extreme BMI observations were identified.
- The diabetic group shows a wider distribution of BMI values.

### Average BMI comparison

| Diabetes status | Average BMI |
|---|---:|
| Non-diabetic | 28.19 |
| Diabetic | 31.67 |

These results indicate an association between higher BMI values and diabetes status.

However, this observation does not establish a causal relationship.

---

## 8. Outlier Analysis

Outliers are observations that are unusually far from the majority of values in a variable.

They were investigated using boxplots, particularly for BMI.

### Boxplot interpretation

A boxplot contains:

- Median: the middle value of the distribution.
- First quartile (Q1): the 25th percentile.
- Third quartile (Q3): the 75th percentile.
- Interquartile range (IQR): Q3 − Q1.
- Whiskers: the range of non-outlier observations.
- Individual points outside the whiskers: potential outliers.

### IQR method

The standard IQR method identifies potential outliers using:

```text
Lower Bound = Q1 - 1.5 × IQR

Upper Bound = Q3 + 1.5 × IQR
```

Observations below the lower bound or above the upper bound are classified as potential outliers.

### Important conclusion

An outlier is not necessarily an incorrect value.

For example, a person with a very high BMI may represent a real observation.

Therefore, outliers must be investigated before deciding whether to remove or retain them.

---

## 9. Lifestyle and Correlation Analysis

Additional analysis was performed to investigate relationships between lifestyle variables, health indicators, and diabetes status.

The variables investigated include:

- Smoking status.
- Alcohol consumption.
- Physical activity.
- Sleep duration.
- Fruit consumption.
- Vegetable consumption.
- General health indicators.

### Correlation analysis

A correlation matrix was used to explore relationships between numerical variables.

A heatmap helps visualize the strength and direction of correlations.

Correlation values range from:

- +1: Strong positive correlation.
- 0: No linear correlation.
- -1: Strong negative correlation.

### Purpose

This analysis helps:

- Understand relationships between variables.
- Identify potentially redundant features.
- Discover relevant patterns.
- Support feature selection for the Machine Learning phase.

Correlation does not necessarily imply causation.

---

## 10. Feature Selection and Justification

After exploring the dataset, relevant input features were investigated for the diabetes prediction task.

Feature selection aims to identify variables that provide useful information for classification.

The selection is based on:

- Relevance to diabetes prediction.
- Statistical relationships.
- Health and lifestyle significance.
- Data quality.
- Redundancy between variables.

The selected features are documented in the exploratory analysis notebook.

The final feature preparation and encoding are performed in the preprocessing phase.

---

## 11. Python Data Loading Module

A Python module was implemented to centralize dataset loading.

### File structure

```text
diabetes-prediction-ml/
│
├── data/
│   └── BRFSS_2025_1000_21_colonnes.xlsx
│
├── notebooks/
│   └── data_analysis.ipynb
│
└── src/
    └── data.py
```

### Module responsibilities

The file `src/data.py` is responsible for:

1. Loading the Excel dataset.
2. Reading the original dataset.
3. Separating input features from the target variable.
4. Returning the raw dataset, features, and target.

### Execution

Run the following command from the project root:

```bash
python src/data.py
```

### Expected output

```text
Dataset shape: (1000, 21)
Features shape: (1000, 20)
Target shape: (1000,)

Dataset loaded successfully!
```

This confirms that the data-loading module works correctly.

---

## 12. Deliverables

The main deliverables completed by Member 1 are:

| File | Description |
|---|---|
| `data/BRFSS_2025_1000_21_colonnes.xlsx` | Reduced BRFSS dataset |
| `notebooks/data_analysis.ipynb` | Complete exploratory analysis |
| `src/data.py` | Python data-loading module |

### GitHub contribution

The work was developed on the following branch:

```text
data-analysis
```

The contribution was submitted through a Pull Request:

**Data Collection and Exploratory Data Analysis**

The Pull Request was successfully merged into the `main` branch.

---

## 13. Testing and Validation

The following checks were performed:

- [x] Dataset successfully loaded.
- [x] Dataset dimensions verified.
- [x] Input features separated from the target.
- [x] Missing values and special codes analyzed.
- [x] Binary target variable defined.
- [x] Class distribution calculated.
- [x] Age distribution visualized.
- [x] BMI distribution analyzed.
- [x] Potential outliers investigated.
- [x] Lifestyle and correlation analysis performed.
- [x] Feature selection investigated.
- [x] Python data-loading module tested.
- [x] GitHub Pull Request successfully merged.

---

## 14. Conclusion

Member 1 completed the initial data collection and exploratory analysis phase of the Diabetes Prediction project.

The work provided a better understanding of the BRFSS 2025 dataset, its structure, missing values, target distribution, and important relationships between health indicators and diabetes status.

The analysis also identified a significant class imbalance and potential BMI outliers, which are important considerations for subsequent Machine Learning development.

The dataset and data-loading module are now available for the next project phase: **Data Preprocessing and Machine Learning Preparation**.

**Member 1: Data Collection & Exploratory Data Analysis**

