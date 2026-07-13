# Medical Dataset Analysis

A Python data-analysis project that explores the Breast Cancer Wisconsin Diagnostic dataset using Pandas, NumPy, Matplotlib, and Scikit-learn.

## Features

- Loads a real medical dataset
- Inspects dataset shape and sample records
- Checks missing values
- Generates descriptive statistics
- Compares benign and malignant diagnosis counts
- Finds features most correlated with the target
- Creates and saves three data visualizations

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
medical-dataset-analysis/
├── src/
│   └── analysis.py
├── images/
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/medical-dataset-analysis.git
cd medical-dataset-analysis
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies and run:

```bash
pip install -r requirements.txt
python src/analysis.py
```

## Output

The program prints dataset statistics in the terminal and saves charts in the `images` folder.

## Dataset

This project uses the Breast Cancer Wisconsin Diagnostic dataset available through Scikit-learn.

## Disclaimer

This project is for educational data-analysis purposes only. It is not a medical diagnosis tool.
