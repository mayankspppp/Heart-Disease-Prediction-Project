# Heart Disease Prediction Project

This project analyzes a heart disease dataset and builds a simple machine learning model to predict the presence of heart disease.

## Project Contents

- `main.py` - Python script that loads the dataset, performs exploratory data analysis, preprocesses the data, trains a logistic regression model, and prints evaluation results.
- `heart.csv` - Dataset containing medical and demographic features for heart disease prediction.
- `requirements.txt` - Python dependencies required to run the project.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

Run the main script with:

```bash
python main.py
```

This will:

- load `heart.csv`
- display dataset statistics and visualizations
- preprocess categorical and numerical features
- train a logistic regression model
- print training and test accuracy, classification reports, and confusion matrices

## Notes

- The script uses `StandardScaler` to normalize numeric features.
- One-hot encoding is applied to categorical variables before modeling.
- `train_test_split` is used to split the dataset into training and test sets.

## Author

Generated for the heart disease prediction demonstration project.
