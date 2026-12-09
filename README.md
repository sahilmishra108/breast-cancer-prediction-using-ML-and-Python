# Breast Cancer Prediction with Machine Learning

Classifies breast tumours as **benign** or **malignant** from 30 measurements of cell nuclei in
fine-needle aspirate images, comparing three classical machine-learning models.

## Results

Held-out test set of 114 samples (20% split):

| Model | Test accuracy |
| --- | --- |
| **Random Forest** | **97.4%** |
| Logistic Regression | 96.5% |
| Decision Tree | 93.9% |

The notebook also reports precision, recall and F1-score for each model.

## Approach

1. **Exploration:** class balance, pair plots and a correlation heatmap.
2. **Preprocessing:** drop empty columns, label-encode the diagnosis, standardise the measurements.
3. **Modelling:** train Logistic Regression, Decision Tree and Random Forest classifiers.
4. **Evaluation:** compare training and test accuracy and per-class classification reports.
5. **Export:** save the trained model with joblib (`breast_cancer_prediction_model_ML1.joblib`).

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic):
569 samples, 30 numeric features (radius, texture, perimeter, area, smoothness and more, as mean, standard
error and worst value), included as `data.csv`.

## Run it

```bash
git clone https://github.com/sahilmishra108/breast-cancer-prediction-using-ML-and-Python.git
cd breast-cancer-prediction-using-ML-and-Python
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
jupyter notebook "Breast Cancer Prediction using ML and python.ipynb"
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## License

[MIT](LICENSE)
