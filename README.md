
# 🛡️ AI Fraud Detection Lab

An interactive AI-powered fraud detection application built with
Streamlit for educational demonstrations and AI for Finance workshops. It explores fraud classification, anomaly detection, transaction risk
scoring, class imbalance, explainable AI, model performance, classification thresholds, and the financial cost of fraud detection errors.

## Features

### 1. Interactive Fraud Dashboard

- Transaction volume and fraud statistics
- Fraud prevalence
- Fraud vs legitimate transaction distribution
- Transaction amount distributions
- Fraud rate by transaction channel
- Fraud rate by hour of day
- Fraud rate by location
- Feature distribution comparisons

### 2. Transaction Risk Simulator

Change transaction parameters interactively:

- Transaction amount
- Transaction time
- Device familiarity
- Transaction channel
- International transaction indicator
- Distance from previous location
- Transaction velocity
- Failed transactions
- Account age
- Spending deviation

The Random Forest model produces a fraud probability and
an educational risk recommendation.

### 3. Machine Learning

The application uses:

- Random Forest Classifier
- Class-weight balancing
- Stratified train-test split
- Probability-based classification

### 4. Anomaly Detection

Isolation Forest is used to identify unusual transactions
without relying exclusively on fraud labels.

### 5. Model Evaluation

Explore:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- True positives
- True negatives
- False positives
- False negatives
- ROC curve
- Precision-recall curve

### 6. Threshold Laboratory

Investigate how changing the fraud probability threshold
affects model performance.

Visualize:

- Precision vs threshold
- Recall vs threshold
- F1 vs threshold
- Accuracy vs threshold
- False positive count
- False negative count
- Estimated financial cost

### 7. Explainable AI

Explore:

- Random Forest feature importance
- Feature importance bar chart
- Feature importance pie chart
- Feature importance radar chart
- Anomaly score visualizations

### 8. Data Explorer

Includes:

- Transaction filtering
- Channel filters
- Fraud filters
- Transaction dataset preview
- Correlation heatmap
- Treemap
- Sunburst chart
- Amount quantile analysis
- Location-distance comparison
- CSV download

### 9. Learning Center

Topics include:

- Classification
- Class imbalance
- Precision
- Recall
- F1-score
- False positives
- False negatives
- Anomaly detection
- Classification thresholds
- ROC-AUC
- PR-AUC
- Model limitations
- Classroom experiments

## Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-fraud-detection-lab.git
cd ai-fraud-detection-lab
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate the environment.

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Deployment on Streamlit Community Cloud

1. Upload `app.py` and `requirements.txt` to a GitHub repository.
2. Log in to Streamlit Community Cloud.
3. Create a new application.
4. Select the GitHub repository.
5. Select `app.py` as the main file.
6. Deploy.

No API key is required.

## Educational Use

This application is suitable for:

- AI for Finance workshops
- Financial technology courses
- Machine learning demonstrations
- Data science classrooms
- Fraud analytics training
- Banking analytics demonstrations
- Interactive student assignments

## Suggested Classroom Experiments

1. Reduce fraud prevalence to 1%.
2. Observe why accuracy can remain high while fraud recall is poor.
3. Change the classification threshold.
4. Compare precision and recall.
5. Compare ROC-AUC and PR-AUC.
6. Modify transaction amount and time.
7. Change device familiarity.
8. Compare known and unknown devices.
9. Increase transaction velocity.
10. Compare Random Forest and Isolation Forest.
11. Analyze false-positive costs.
12. Analyze false-negative costs.
13. Discuss how fraud detection affects customer experience.
14. Discuss concept drift and changing fraud patterns.

## Important Limitations

This application uses simulated data and is designed exclusively
for educational purposes.

The generated fraud patterns are artificial and do not represent
actual banking behavior or a validated financial fraud model.

The model should not be used to:

- Approve or reject real transactions
- Block real customers
- Make real financial decisions
- Replace banking fraud systems
- Make legal or regulatory decisions

Real fraud detection systems require extensive validation,
real-world data governance, privacy protection, calibration,
monitoring, and human oversight.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn

## License

MIT License

Educational and research use.
