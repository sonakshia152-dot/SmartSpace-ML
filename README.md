# SmartSpace – Intelligent Room Occupancy Estimation and Energy Management Using Machine Learning

## Project Overview

SmartSpace is a machine learning-based project that predicts the number of people present inside a room using environmental sensor readings. Based on the predicted occupancy, the system provides energy management recommendations to help reduce unnecessary electricity usage.

## Problem Statement

Electrical appliances such as lights, fans and air conditioners often remain switched on even when a room is empty. This project aims to address this problem by predicting room occupancy using machine learning.

## Objectives

- Analyse environmental sensor data.
- Predict room occupancy from 0 to 3 people.
- Implement and compare different machine learning algorithms.
- Select a suitable model based on evaluation results.
- Develop an interactive web application.
- Provide occupancy-based energy management recommendations.

## Dataset

- Dataset: Room Occupancy Estimation
- Source: UCI Machine Learning Repository
- Total records: 10,129
- Total columns: 19
- Input features: 16
- Target variable: Room_Occupancy_Count
- Problem type: Multiclass Classification
- Output classes: 0, 1, 2 and 3

Dataset Link:
https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation

The dataset is available under the CC BY 4.0 license.

## Input Features

- Temperature
- Light intensity
- Sound
- CO2 concentration
- CO2 slope
- PIR motion sensor readings

## Machine Learning Methodology

1. Data collection and preprocessing
2. Exploratory Data Analysis (EDA)
3. Correlation analysis
4. Train-test splitting (80:20)
5. Logistic Regression
6. Feature standardization
7. L1 and L2 Regularization
8. K-Means Clustering
9. Elbow Method
10. Principal Component Analysis (PCA)
11. Decision Tree Classification
12. Random Forest Classification
13. Hyperparameter tuning using GridSearchCV
14. Model comparison and chronological validation
15. Final model selection and application development

## Model Performance

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 99.31% |
| Scaled Logistic Regression | 99.46% |
| L1 Regularization | 99.36% |
| L2 Regularization | 99.31% |
| Logistic Regression with PCA | 93.73% |
| Decision Tree | 99.61% |
| Tuned Decision Tree | 99.61% |
| Random Forest | 99.70% |
| Tuned Random Forest | 99.70% |

## Chronological Validation

| Model | Accuracy | Macro F1 Score |
|---|---:|---:|
| Scaled Logistic Regression | 95.26% | 61.58% |
| Tuned Decision Tree | 95.06% | 76.85% |
| Tuned Random Forest | 93.78% | 73.00% |

Chronological validation was performed by training models on earlier sensor readings and testing them on later readings. Class 1 was absent from the chronological test set, so the macro F1 score was calculated for the three available classes.

## Final Model

The Tuned Decision Tree was selected as the final model because it achieved the highest macro F1 score during chronological validation.

Selected hyperparameters:

- max_depth = 8
- min_samples_split = 5
- min_samples_leaf = 1

The final model was retrained on the complete dataset and saved using Joblib. The reported evaluation results are from the earlier train-test experiments.

## Application Features

The Streamlit application contains five sections:

- Home
- Occupancy Prediction
- Data Analysis
- Model Performance
- About Project

Users can select existing dataset samples or manually enter sensor readings to predict room occupancy and receive energy management recommendations.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Visual Studio Code

## Project Files

| File | Description |
|---|---|
| SmartSpace.ipynb | Complete machine learning implementation |
| app.py | Streamlit web application |
| Occupancy_Estimation.csv | Original dataset |
| smartspace_model.pkl | Saved trained model |
| feature_names.pkl | Input feature names |
| model_results.csv | Model comparison results |
| chronological_results.csv | Chronological validation results |
| requirements.txt | Required Python libraries |
| README.md | Project documentation |
| .gitignore | Files excluded from GitHub |

## How to Run the Project

Open the project folder in VS Code and install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

## Limitations

- The model predicts occupancy between 0 and 3 people.
- The dataset was collected in a controlled room environment.
- Real-time physical sensors are not integrated.
- The system provides recommendations instead of automatically controlling appliances.
- Actual electricity savings have not been measured.
- Further testing on independent datasets is required.

## Future Scope

- Integration with real-time IoT sensors.
- Automatic control of lights, fans and air conditioners.
- Occupancy prediction for larger rooms.
- Real-time energy consumption monitoring.
- Cloud deployment.
- Further improvement in model generalization.

## Developed By

Sonakshi Agrawal

B.Tech Artificial Intelligence

Jagran Lakecity University, Bhopal

Academic Machine Learning Project – 2026
