import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os

# Page Config
st.set_page_config(page_title="AquaSafe", page_icon="💧", layout="wide")

# Custom CSS for UI styling
st.markdown("""
    <style>
    /* Global App Settings */
    [data-testid="stAppViewContainer"] {
        background-color: #F1F5F9;
        color: #0F172A;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #1E293B;
        color: white;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Sidebar Navigation Buttons */
    [data-testid="stSidebar"] .stButton>button {
        background: transparent;
        color: white;
        border: 1px solid #475569;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        box-shadow: none;
        transition: all 0.2s ease;
        display: flex;
        justify-content: flex-start;
    }
    [data-testid="stSidebar"] .stButton>button:hover {
        background: #334155;
        border-color: #94A3B8;
        transform: none;
        box-shadow: none;
    }
    
    /* Typography */
    h1, h2, h3 {
        color: #0F172A;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .gradient-text {
        background: linear-gradient(90deg, #2563EB, #06B6D4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 900;
        margin-bottom: 0px;
    }
    .subtitle-text {
        color: #64748B;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Primary Analyze Button */
    .stButton>button {
        background: linear-gradient(90deg, #14B8A6, #22C55E);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.75rem 1.5rem;
        font-weight: 700;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
        color: white;
    }
    
    /* Cards Customization */
    .custom-card {
        background: white;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        border-top: 5px solid #2563EB;
        height: 100%;
    }
    .card-purple { border-top-color: #8B5CF6; }
    .card-green { border-top-color: #22C55E; }
    .card-orange { border-top-color: #F97316; }
    .card-red { border-top-color: #EF4444; }
    
    .card-title {
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 10px;
        color: #0F172A;
    }
    .card-desc {
        color: #475569;
        font-size: 0.95rem;
    }
    </style>
""", unsafe_allow_html=True)

# Load Model and Scaler
@st.cache_resource
def load_model():
    try:
        model = pickle.load(open('models/water_model.pkl', 'rb'))
        scaler = pickle.load(open('models/scaler.pkl', 'rb'))
        return model, scaler
    except Exception as e:
        return None, None

model, scaler = load_model()

# Load Dataset for Insights
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('dataset/water_potability.csv')
        return df
    except Exception as e:
        return None

df = load_data()

# Navigation
if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

def nav_to(page_name):
    st.session_state.active_page = page_name

st.sidebar.markdown("---")

if st.sidebar.button("🏠 Home", use_container_width=True):
    nav_to("Home")
if st.sidebar.button("🧪 Water Analysis", use_container_width=True):
    nav_to("Water Analysis")
if st.sidebar.button("📈 Dataset Insights", use_container_width=True):
    nav_to("Dataset Insights")

page = st.session_state.active_page

# --- Helper Functions ---
def calculate_water_score(inputs):
    # Ideal ranges (approximate for the sake of the project)
    ideal_ranges = {
        'ph': (6.5, 8.5),
        'Hardness': (150, 250),
        'Solids': (0, 1000),      # TDS
        'Chloramines': (0, 4),
        'Sulfate': (0, 250),
        'Conductivity': (0, 400),
        'Organic_carbon': (0, 2),
        'Trihalomethanes': (0, 80),
        'Turbidity': (0, 5)
    }

    score = 100
    deductions = []

    for key, (low, high) in ideal_ranges.items():
        val = inputs[key]
        if val < low or val > high:
            score -= 10
            if val < low:
                deductions.append(f"{key} is too low ({val:.2f}).")
            else:
                deductions.append(f"{key} is too high ({val:.2f}).")

    score = max(0, min(100, score))
    return score, deductions

def get_recommendations(inputs):
    recs = []
    if inputs['ph'] < 6.5:
        recs.append("Water is acidic. Consider pH correction (e.g., using neutralizing filters).")
    elif inputs['ph'] > 8.5:
        recs.append("Water is alkaline. May cause scaling. Consider lowering pH.")
        
    if inputs['Hardness'] > 300:
        recs.append("Water is very hard. Consider installing a water softener.")
        
    if inputs['Turbidity'] > 5:
        recs.append("High turbidity detected. Filtration recommended to remove suspended particles.")

    if inputs['Sulfate'] > 250:
        recs.append("High sulfate level detected. May cause laxative effects. Reverse osmosis or distillation advised.")
        
    if inputs['Solids'] > 1000:
        recs.append("High Total Dissolved Solids (TDS). Consider a Reverse Osmosis (RO) system.")
        
    if inputs['Chloramines'] > 4:
        recs.append("High levels of Chloramines. Use carbon filtration to reduce.")
        
    if not recs:
        recs.append("All parameters seem within reasonable limits, keep monitoring.")

    return recs

# --- Pages ---

if page == "Home":
    st.markdown('<h1 class="gradient-text">AquaSafe 🌊</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-text">AI-Powered Water Potability Prediction</p>', unsafe_allow_html=True)
    st.markdown("**Aligned with UN SDG 6: Clean Water and Sanitation** 🌍")
    
    st.markdown("""
    Welcome to **AquaSafe**, your modern intelligent assistant for analyzing water safety. 
    Using machine learning, AquaSafe predicts whether water is safe for drinking based on essential water quality parameters.
    """)
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="custom-card card-purple">
            <div class="card-title">🧠 Machine Learning Prediction</div>
            <div class="card-desc">Advanced Random Forest model trained to classify water potability based on chemical properties.</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="custom-card card-blue">
            <div class="card-title">📊 Water Quality Score</div>
            <div class="card-desc">Dynamically calculates a progressive custom score out of 100 based on ideal threshold ranges.</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
        <div class="custom-card card-orange">
            <div class="card-title">💡 Safety Recommendations</div>
            <div class="card-desc">Provides smart, automated recommendations for non-compliant parameters and treatment suggestions.</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br><br>", unsafe_allow_html=True)
        

elif page == "Water Analysis":
    st.title("🧪 Water Analysis")
    st.markdown("Enter the water parameters to check its potability.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        ph = st.number_input("pH level", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
        hardness = st.number_input("Hardness (mg/L)", min_value=0.0, value=200.0)
        solids = st.number_input("Solids (TDS in ppm)", min_value=0.0, value=20000.0)
        chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, value=7.0)
        sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, value=300.0)
        
    with col2:
        conductivity = st.number_input("Conductivity (μS/cm)", min_value=0.0, value=400.0)
        organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, value=10.0)
        trihalomethanes = st.number_input("Trihalomethanes (μg/L)", min_value=0.0, value=60.0)
        turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, value=4.0)
        
    inputs = {
        'ph': ph, 'Hardness': hardness, 'Solids': solids, 'Chloramines': chloramines, 
        'Sulfate': sulfate, 'Conductivity': conductivity, 'Organic_carbon': organic_carbon,
        'Trihalomethanes': trihalomethanes, 'Turbidity': turbidity
    }
    
    if st.button("🔍 Analyze Water", use_container_width=True):
        if model is None or scaler is None:
            st.error("Model not found. Please train the model first by running `train_model.py`.")
        else:
            with st.spinner("Analyzing..."):
                input_df = pd.DataFrame([inputs])
                input_scaled = scaler.transform(input_df)
                
                prediction = model.predict(input_scaled)[0]
                proba = model.predict_proba(input_scaled)[0][prediction]
                
                score, deductions = calculate_water_score(inputs)
                
            st.markdown("---")
            st.subheader("Results")
            
            # Result Card
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                if prediction == 1:
                    st.markdown("""
                    <div class="custom-card card-green" style="background:#f0fdf4; border-top-color:#22C55E;">
                        <h3 style="color:#15803d; margin-top:0;">✅ Safe to Drink</h3>
                        <p style="color:#166534; font-size:1.1rem; margin-bottom:0px;">
                        The model predicts this water is safe with <b>{:.2f}%</b> confidence.<br>
                        </p>
                    </div>
                    """.format(proba*100), unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="custom-card card-red" style="background:#fef2f2; border-top-color:#EF4444;">
                        <h3 style="color:#b91c1c; margin-top:0;">❌ Not Safe to Drink</h3>
                        <p style="color:#991b1b; font-size:1.1rem; margin-bottom:0px;">
                        The model predicts this water is not safe with <b>{:.2f}%</b> confidence.<br>
                        </p>
                    </div>
                    """.format(proba*100), unsafe_allow_html=True)
                
            # Score
            with res_col2:
                if score >= 90:
                    cat = "Excellent"
                elif score >= 75:
                    cat = "Good"
                elif score >= 50:
                    cat = "Fair"
                else:
                    cat = "Poor"
                    
                st.markdown(f"**Water Quality Score:** {score}/100 ({cat})")
                st.progress(score/100)
                
            # Recommendations
            st.markdown("### 💡 Recommendations")
            recs = get_recommendations(inputs)
            for r in recs:
                st.info(r)
                

elif page == "Dataset Insights":
    st.title("📈 Dataset Insights")
    
    if df is not None:
        st.write("Overview of the Water Potability Dataset.")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", df.shape[0])
        col2.metric("Total Features", df.shape[1] - 1)
        col3.metric("Missing Values", df.isnull().sum().sum())
        
        st.markdown("### Data Preview")
        st.dataframe(df.head())
        
        st.markdown("### Potable vs Non-Potable")
        potable_counts = df['Potability'].value_counts().reset_index()
        potable_counts.columns = ['Potability', 'Count']
        potable_counts['Potability'] = potable_counts['Potability'].map({0: 'Not Safe', 1: 'Safe'})
        fig = px.pie(potable_counts, names='Potability', values='Count', color='Potability',
                     color_discrete_map={'Safe': 'green', 'Not Safe': 'red'}, hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### Feature Correlation Heatmap")
        corr = df.corr()
        fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale=["#14B8A6", "#2563EB", "#8B5CF6"])
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("### Feature Distribution Examples")
        fig_dist = px.histogram(df, x="ph", color="Potability", nbins=50, 
                                color_discrete_sequence=["#EF4444", "#22C55E"], barmode="overlay")
        st.plotly_chart(fig_dist, use_container_width=True)
        
    else:
        st.error("Dataset not found. Please ensure `dataset/water_potability.csv` exists.")

