# Bias in Advertising Detection using Machine Learning

## Project Overview

This project investigates how machine learning models can learn and
potentially amplify demographic bias in advertising systems.

Advertising platforms often use structured demographic attributes such
as age, gender, income, religion, and political orientation to optimize
targeting. While effective for performance, these attributes can
introduce unintended bias in predictive models.

The objective of this project is to:

-   Analyze demographic data used in advertising
-   Train regression-based machine learning models
-   Evaluate model performance
-   Examine whether predictions are disproportionately influenced by
    sensitive features

------------------------------------------------------------------------

## Dataset Description

The dataset contains structured demographic and socioeconomic attributes
including:

-   Religion\
-   Politics\
-   College Education\
-   Parents\
-   Homeownership\
-   Gender\
-   Income\
-   Age\
-   Area (Urban/Rural)

Total size:

**1,443,140 rows × 12 columns**

------------------------------------------------------------------------

## Data Preprocessing

Machine learning models require numerical inputs. Therefore, categorical
variables were converted into numerical representations using mapping
dictionaries.

Example mappings:

-   Gender → {'Unknown': 0, 'F': 1, 'M': 2}
-   Income → {'Unknown': 0, '\<100K': 1, '\>100K': 2}
-   Age groups mapped ordinally

This encoding step transforms structured demographic data into
model-compatible numerical format.

Note: Ordinal encoding may introduce unintended ordering assumptions,
which is important when evaluating bias behavior.

------------------------------------------------------------------------

## Feature Influence Analysis

Feature importance analysis was performed to assess the predictive
impact of demographic attributes.

Key observations:

-   Age shows the strongest predictive impact.
-   Gender and Religion contribute significantly.
-   Income and Political orientation show moderate influence.

High predictive contribution from demographic features may indicate
fairness-sensitive model behavior.

------------------------------------------------------------------------

## Models Implemented

-   Linear Regression\
-   Support Vector Regression (SVR)\
-   Optional Deep Neural Network

### Evaluation Metrics

-   Mean Absolute Error (MAE)
-   Mean Squared Error (MSE)
-   R² Score

------------------------------------------------------------------------

## Residual Analysis

Residual plots were used to analyze prediction errors.

Observations:

-   Residual variance increases at higher actual values
    (heteroscedasticity).
-   Non-linear clustering suggests imperfect model fit.
-   Certain value ranges show systematic prediction deviation.

This indicates model performance may vary across different demographic
segments --- a key consideration in bias evaluation.

------------------------------------------------------------------------

## Ethical Considerations

-   Demographic features strongly influence predictions.
-   Encoding strategies can impact fairness outcomes.
-   Accuracy alone is insufficient for evaluating responsible AI
    systems.
-   Bias detection requires both statistical and contextual analysis.

------------------------------------------------------------------------

## How to Run

``` bash
git clone https://github.com/your-username/bias-in-advertising-detection.git
cd bias-in-advertising-detection

python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

Run Notebook:

``` bash
jupyter notebook notebooks/AAI_Final_Project.ipynb
```

Run Script:

``` bash
python src/aai_final_project.py
```

------------------------------------------------------------------------

## Author

Ammar Ali\
Applied Artificial Intelligence Project
