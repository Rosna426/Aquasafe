# AquaSafe - Water Potability Prediction System 💧

AquaSafe is an AI-powered minimal, modern web application designed to predict water potability aligned with UN Sustainable Development Goal 6 (Clean Water and Sanitation).

## Features
- Machine Learning Prediction (Random Forest)
- Custom Water Quality Score (0-100)
- Automated Recommendations for non-compliant parameters
- Dataset Insights Page with visualizations

## Setup and Run
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python train_model.py
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Tech Stack
- Frontend: Streamlit
- Backend: Python
- Machine Learning: Scikit-learn (Random Forest)
- Data Visualization: Plotly
