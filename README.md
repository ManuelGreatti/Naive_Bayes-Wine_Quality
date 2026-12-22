# Naive_Bayes-Wine_Quality
Binary classification predicting Portuguese "Vinho Verde" wine quality (red &amp; white) using Gaussian Naive Bayes.

# Wine Quality Classification (Gaussian Naive Bayes)

A supervised machine learning project that predicts whether a Portuguese "Vinho Verde" wine (red or white) is of high quality or lower quality based on 11 physicochemical measurements, using **Gaussian Naive Bayes**.

## Dataset

This project combines the red and white variants of the **UCI Wine Quality Dataset** (`winequality-red.csv` and `winequality-white.csv`, semicolon-delimited).

* **Samples:** 6,497 wines total (1,599 red + 4,898 white)
* **Features:** 11 continuous numerical physicochemical properties
* **Missing Values:** None (`0` NaN values; 151 zero values in `citric acid` are valid measurements)
* **Target (`quality`):** Originally scored from 0 to 10 (observed range: 3–9), converted into a binary target:
  * `1` — High quality (`quality >= 6`): 4,113 samples (63.31%)
  * `0` — Lower quality (`quality < 6`): 2,384 samples (36.69%)

| Feature | Type | Mean | Min | Max |
|---|---|---|---|---|
| `fixed acidity` | `float64` | 7.22 | 3.80 | 15.90 |
| `volatile acidity` | `float64` | 0.34 | 0.08 | 1.58 |
| `citric acid` | `float64` | 0.32 | 0.00 | 1.66 |
| `residual sugar` | `float64` | 5.44 | 0.60 | 65.80 |
| `chlorides` | `float64` | 0.06 | 0.01 | 0.61 |
| `free sulfur dioxide` | `float64` | 30.53 | 1.00 | 289.00 |
| `total sulfur dioxide` | `float64` | 115.74 | 6.00 | 440.00 |
| `density` | `float64` | 0.99 | 0.99 | 1.04 |
| `pH` | `float64` | 3.22 | 2.72 | 4.01 |
| `sulphates` | `float64` | 0.53 | 0.22 | 2.00 |
| `alcohol` | `float64` | 10.49 | 8.00 | 14.90 |

## Key EDA Insights

* **Strongest positive correlation with quality:** `alcohol` (+0.40)
* **Strongest negative correlations with quality:** `density` (-0.27), `volatile acidity` (-0.27), and `chlorides` (-0.18)
* **Learned Alcohol Distribution (GaussianNB):**
  * Lower quality (`0`): mean = `9.871%`, variance = `0.716`
  * High quality (`1`): mean = `10.840%`, variance = `1.495`

## Workflow

1. **Data Loading & Target Binarization:** Load and concatenate red and white wine CSVs (`sep=";"`), then bin `quality >= 6` as `1` and `< 6` as `0`.
2. **Exploratory Data Analysis (EDA):** Inspect distributions via histograms and feature relationships via a correlation heatmap.
3. **Train/Test Split:** Stratified 75% training (4,872 samples) / 25% testing (1,625 samples) split (`random_state=42`). Feature scaling is skipped because Gaussian Naive Bayes models each feature's distribution independently, so scaling does not affect class probabilities.
4. **Model Training & Visualization:** Fit `GaussianNB`, visualize the learned class-conditional Gaussian bell curves for `alcohol`, and evaluate performance on the test set.

## Results

| Metric | Score |
|---|---|
| Test Accuracy | `[Insert accuracy %]` |
| Precision (High Quality) | `[Insert precision]` |
| Recall (High Quality) | `[Insert recall]` |
| F1-Score | `[Insert F1-score]` |

## Explore the analysis

### Option 1: Run in Google Colab
Click the **Open in Colab** badge at the top of `wine_quality_naive_bayes.ipynb` and upload both `winequality-red.csv` and `winequality-white.csv` to the Colab session files.

### Option 2: Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/wine-quality-naive-bayes.git
cd wine-quality-naive-bayes
pip install -r requirements.txt
jupyter notebook wine_quality_naive_bayes.ipynb
