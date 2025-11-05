import streamlit as st
import pandas as pd
import numpy as np
import joblib
from explainer import ClusterAwareExplainer # Import your custom class

# --- 1. LOAD ARTIFACTS (Models, Scaler, Data, Feature Lists) ---
# Set cache_resource to True for models/data that don't change
@st.cache_resource
def load_artifacts():
    """Loads all necessary artifacts for the app."""
    try:
        explainer_engine = joblib.load('cluster_aware_explainer.joblib')
        reference_data = pd.read_csv('test_set_reference.csv')
        all_features = joblib.load('all_features.joblib')
        return explainer_engine, reference_data, all_features
    except FileNotFoundError:
        st.error("ERROR: Model artifacts not found. Please ensure all .joblib and .csv files are in the same directory.")
        return None, None, None

explainer_engine, reference_data, all_features = load_artifacts()

# --- 2. CONFIGURE STREAMLIT PAGE ---
st.set_page_config(
    page_title="Lifestyle Disease Risk Profiler",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 3. SIDEBAR - USER INPUTS ---
st.sidebar.title("👤 Your Lifestyle Profile")
st.sidebar.markdown("Enter your information below to get a risk assessment.")

# We need to collect all 35 features
# We'll group them for a better UI

st.sidebar.header("Biometrics & Vitals")
age = st.sidebar.slider("Age", 18, 100, 45)
bmi = st.sidebar.slider("BMI (Body Mass Index)", 15.0, 50.0, 24.5, 0.1)
waist_size = st.sidebar.slider("Waist Size (cm)", 60, 150, 85)
blood_pressure = st.sidebar.slider("Systolic Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.sidebar.slider("Cholesterol (mg/dL)", 100, 300, 190)
glucose = st.sidebar.slider("Blood Glucose (mg/dL)", 70, 200, 90)
heart_rate = st.sidebar.slider("Resting Heart Rate (bpm)", 50, 110, 70)
insulin = st.sidebar.slider("Insulin (µU/mL)", 4.0, 30.0, 15.0, 0.1)

st.sidebar.header("Daily Habits")
sleep_hours = st.sidebar.slider("Average Sleep (hours/night)", 4.0, 12.0, 7.5, 0.1)
daily_steps = st.sidebar.slider("Average Daily Steps", 1000, 20000, 7500, 100)
physical_activity = st.sidebar.slider("Physical Activity (hours/week)", 0.0, 20.0, 3.5, 0.1)
screen_time = st.sidebar.slider("Daily Screen Time (hours)", 0.0, 15.0, 4.0, 0.1)
water_intake = st.sidebar.slider("Daily Water Intake (Liters)", 0.5, 5.0, 2.0, 0.1)

st.sidebar.header("Diet & Other")
# Get string inputs for categorical maps
diet_type_str = st.sidebar.selectbox("Primary Diet Type", ['Omnivore', 'Vegetarian', 'Vegan', 'Keto', 'Paleo'])
alcohol_str = st.sidebar.selectbox("Alcohol Consumption", ['None', 'Occasionally', 'Regularly'])
smoking_str = st.sidebar.selectbox("Smoking Level", ['Non-smoker', 'Light', 'Heavy'])
caffeine_str = st.sidebar.selectbox("Caffeine Intake", ['None', 'Low', 'Moderate', 'High'])
exercise_str = st.sidebar.selectbox("Primary Exercise Type", ['None', 'Cardio', 'Strength', 'Mixed'])
meals_per_day = st.sidebar.selectbox("Meals Per Day", [1, 2, 3, 4, 5], index=2)

st.sidebar.header("Well-being & Environment")
stress_level = st.sidebar.slider("Stress Level (0-10)", 0, 10, 5)
mental_health_score = st.sidebar.slider("Mental Health Score (0-10)", 0, 10, 7)
sleep_quality_str = st.sidebar.selectbox("Sleep Quality", ['Poor', 'Fair', 'Good', 'Excellent'])
sunlight_str = st.sidebar.selectbox("Sunlight Exposure", ['Low', 'Moderate', 'High'])

# --- 4. DATA PREPARATION (Create the input DataFrame) ---
def create_input_df(user_data):
    """
    Takes the dictionary of user inputs and transforms it into the
    35-feature DataFrame that the model expects.
    """
    
    # 1. Initialize an empty dictionary with all feature names
    input_data = {feature: 0 for feature in all_features}
    
    # 2. Update dictionary with direct user inputs
    input_data.update(user_data)
    
    # 3. Handle categorical encodings
    # One-hot encodings (set the selected one to 1)
    input_data[f'diet_type_{diet_type_str}'] = 1
    input_data[f'exercise_type_{exercise_str}'] = 1
    
    # Custom map encodings (already handled by explainer, but good to be explicit)
    input_data['alcohol_encoded'] = {'None': 0, 'Occasionally': 1, 'Regularly': 2}[alcohol_str]
    input_data['smoking_encoded'] = {'Non-smoker': 0, 'Light': 1, 'Heavy': 2}[smoking_str]
    input_data['caffeine_encoded'] = {'None': 0, 'Low': 1, 'Moderate': 2, 'High': 3}[caffeine_str]
    input_data['sunlight_encoded'] = {'Low': 0, 'Moderate': 1, 'High': 2}[sunlight_str]
    input_data['sleep_quality_encoded'] = {'Poor': 0, 'Fair': 1, 'Good': 2, 'Excellent': 3}[sleep_quality_str]
    
    # 4. Re-calculate engineered features (The model was trained on these!)
    input_data['lifestyle_risk_score'] = (
        (input_data['screen_time'] / 10) +
        (input_data['stress_level'] / 10) +
        (abs(8 - input_data['sleep_hours']) / 4) +
        ((10 - input_data['mental_health_score']) / 10)
    )
    input_data['healthy_habits_score'] = (
        input_data['sleep_quality_encoded'] +
        input_data['physical_activity']
    )
    input_data['stress_sleep_imbalance'] = input_data['stress_level'] - (input_data['sleep_hours'] / 2)
    
    # We ignore the other engineered features (cv_risk, metabolic)
    # as they weren't in the top 10 and aren't used for clustering/advice
    
    # 5. Convert to DataFrame, ensuring column order is correct
    input_df = pd.DataFrame([input_data])
    input_df = input_df[all_features] # CRITICAL: Enforce column order
    
    return input_df

# Collect all inputs into a dictionary
user_inputs = {
    'age': age, 'bmi': bmi, 'waist_size': waist_size, 'blood_pressure': blood_pressure,
    'cholesterol': cholesterol, 'glucose': glucose, 'heart_rate': heart_rate, 'insulin': insulin,
    'sleep_hours': sleep_hours, 'daily_steps': daily_steps, 'physical_activity': physical_activity,
    'screen_time': screen_time, 'water_intake': water_intake, 'stress_level': stress_level,
    'mental_health_score': mental_health_score, 'meals_encoded': meals_per_day
    # Other features will be set in create_input_df
}

# --- 5. RUN PREDICTION & EXPLANATION ---
if st.sidebar.button("Click to Analyze My Risk"):
    if explainer_engine is not None:
        # Create the 1-row DataFrame for the model
        patient_df = create_input_df(user_inputs)
        
        # Run the full explanation
        with st.spinner("Analyzing your profile..."):
            explanation = explainer_engine.explain_individual(patient_df, reference_data)
        
        st.header("Your Personalized Health Risk Assessment")
        st.markdown("---")
        
        # --- 6. DISPLAY RESULTS ---
        
        col1, col2 = st.columns(2)
        
        # Column 1: Risk & Cluster
        with col1:
            st.subheader("Disease Risk Probability")
            prob = explanation['probability']
            if prob > 0.65:
                color = "red"
                emoji = "🚨"
            elif prob > 0.35:
                color = "orange"
                emoji = "⚠️"
            else:
                color = "green"
                emoji = "✅"
            
            st.markdown(f"""
            <div style="text-align: center; border: 2px solid {color}; border-radius: 10px; padding: 20px;">
                <span style="font-size: 64px; font-weight: bold; color: {color};">{prob:.1%}</span>
                <br>
                <span style="font-size: 24px;">{emoji} Your profile indicates a <strong>{color}</strong> risk level.</span>
            </div>
            """, unsafe_allow_html=True)
            
            st.subheader("Your Lifestyle Group")
            st.info(f"""
            **Cluster:** {explanation['cluster_description']} (Cluster {explanation['cluster_id']})
            
            **Group's Average Risk:** {explanation['cluster_disease_risk']:.1%}
            
            *This means your lifestyle is most similar to a group of people
            who, on average, have this level of disease risk.*
            """)

        # Column 2: Key Factors & Advice
        with col2:
            st.subheader("🔍 Key Factors (Compared to your group)")
            key_factors = explanation.get('key_factors', [])
            if key_factors:
                for factor in key_factors:
                    st.markdown(f"""
                    - **{factor['feature'].replace('_', ' ').title()}:**
                      - *Your value:* `{factor['patient_value']:.1f}`
                      - *Group average:* `{factor['cluster_average']:.1f}`
                      - **Result:** Your value is **{abs(factor['difference_percent']):.0f}% {factor['direction']}** than your group, which **{factor['impact']}** your risk.
                    """)
            else:
                st.success("Your key habits align well with your lifestyle group.")
            
            st.subheader("💡 Personalized Advice")
            advice_list = explanation.get('personalized_advice', [])
            if advice_list:
                for advice in advice_list:
                    st.markdown(f"- {advice}")
            else:
                st.success("Keep up the good habits!")

    else:
        st.error("Application is not initialized. Please check logs.")

else:
    st.info("Please fill in your details in the sidebar and click 'Analyze My Risk' to begin.")
