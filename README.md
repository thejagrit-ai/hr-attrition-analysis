# HR Attrition Analysis

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

An HR analytics project focused on exploring employee attrition patterns, understanding workforce trends, and identifying the factors most associated with retention risk.

## Overview

This repository contains an end-to-end analysis workflow built around a real HR dataset. It covers data cleaning, exploratory analysis, model comparison, and employee risk segmentation so the results can be reviewed in both notebook and script form.

The project helps answer questions such as:

- Which workforce patterns are most strongly linked to attrition?
- How do compensation, engagement, absence history, and role information relate to turnover?
- Which employees fall into higher-risk groups that may need attention?

## Repository Contents

```text
hr_attrition_project/
├── data/
│   └── HRDataset_v14.csv
├── notebooks/
│   └── HR_Attrition_Analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── model_training.py
│   ├── risk_segmentation.py
│   └── predict.py
├── assets/
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Dataset

The dataset contains 311 employee records with 36 columns covering areas such as:

- Salary and compensation
- Performance and engagement
- Absences and lateness
- Department and role details
- Demographic and employment information

The target column is `Termd`, which indicates whether an employee has left.

## How to Run

```bash
git clone https://github.com/thejagrit-ai/hr-attrition-analysis.git
cd hr-attrition-analysis
pip install -r requirements.txt
```

If you want to run the scripts directly:

```bash
cd src
python data_preprocessing.py
python eda.py
python model_training.py
python risk_segmentation.py
```

Or open the notebook for the full walkthrough:

```bash
jupyter notebook notebooks/HR_Attrition_Analysis.ipynb
```

## Outputs

- EDA charts showing attrition trends across salary, engagement, department, and demographics
- Model comparison results for several classification approaches
- A simple risk-tiering workflow that groups employees into low, medium, and high risk
- A prediction utility for scoring new employee records

## Tech Stack

- Python
- pandas and numpy
- scikit-learn
- matplotlib and seaborn
- joblib

## License

MIT License
