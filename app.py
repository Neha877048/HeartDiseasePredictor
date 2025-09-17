# # sreamlit
# import streamlit as st
# import pandas as pd
# import joblib
# model=joblib.load("KNN_heart.pkl")
# scalel=joblib.load("scaler.pkl")
# expected_columns=joblib.load("columns.pkl")

# st.title(" Heart stroke prediction by Neha 💔")
# st.markdown("provide the following deatails")
# age=st.slider("Age",18,100,40)
# sex=st.selectbox("SEX",['M','F'])
# Chest_pain=st.selectbox("Chest Pain Type",["ATA","NAP","TA","ASY"])
# resting_bp=st.number_input("Resting Blood Pressure (mm hg)",80,200,120)
# cholesterol=st.number_input("Chelosterol (mg/dl)",100,600,200)
# fasting_bs=st.selectbox("Fasting Blood Sugar > 120 mg/dl",[0,1])
# resting_esg=st.selectbox("Resting ECG",["Normal","ST","LVH"])
# max_hr=st.slider("Max Heart Rate",60,220,150)
# exercise_angina=st.selectbox("Exercise-Induced Angina",["y","n"])
# oldpeak=st.slider("Oldpeak (ST Depression)",0.0,6.0,1.0)
# st_slope=st.selectbox("ST Slope",["Up","Flat","Down"])

# if st.button("predict"):
#     raw_input = {
#     'Age': age,
#     'RestingBP': resting_bp,
#     'Cholesterol': cholesterol,
#     'FastingBS': fasting_bs,
#     'MaxHR': max_hr,
#     'Oldpeak': oldpeak,
#     'Sex_': 1,
#     'ChestPainType_': 1,
#     'RestingECG_': 1,
#     'ExerciseAngina_': 1,
#     'ST_Slope_': 1
# }
    
#     input_df=pd.DataFrame([raw_input])
#     for col in expected_columns:
#         if col not in input_df.columns:
#             input_df[col]=0
#     input_df=input_df[expected_columns]
#     scaled_input=scaler.transform(input_df)
#     prediction=model.predict(scaled_input)[0]


#     if prediction==1:
#         st.err("High Risk of Heart Disease")
#     else:
#         st.success("Low Risk of Heart Disease")
    

                            
# heart_disease_app.py
# heart_disease_app.py
import streamlit as st
import pandas as pd
import joblib
import altair as alt

# ----------------------------
# Load Model, Scaler, Columns
# ----------------------------
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")  # Ensure this matches your final model columns

# ----------------------------
# Page Layout
# ----------------------------
st.set_page_config(page_title="Heart Disease Predictor ❤️", layout="wide")
st.markdown("<h1 style='text-align:center; color:red;'>Heart Disease Prediction by Neha 💔</h1>", unsafe_allow_html=True)
st.markdown("### Provide the following details:")

# ----------------------------
# Tabs for Inputs & About
# ----------------------------
tab1, tab2 = st.tabs(["Prediction", "About Model"])

with tab1:
    st.subheader("Enter Your Health Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("Age", 18, 100, 40, help="Your age in years")
        sex = st.selectbox("Sex", ['M','F'], help="Select your gender")
        chest_pain = st.selectbox("Chest Pain Type", ["ATA","NAP","TA","ASY"], help="Type of chest pain")
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    
    with col2:
        cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0,1])
        resting_ecg = st.selectbox("Resting ECG", ["Normal","ST","LVH"])
        max_hr = st.slider("Max Heart Rate", 60, 220, 150)
    
    with col3:
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y","N"])
        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
        st_slope = st.selectbox("ST Slope", ["Up","Flat","Down"])
    
    # ----------------------------
    # Show Input Summary
    # ----------------------------
    st.markdown("### Your Input Summary:")
    input_summary = {
        "Age": age,
        "Sex": sex,
        "Chest Pain": chest_pain,
        "Resting BP": resting_bp,
        "Cholesterol": cholesterol,
        "Fasting BS": fasting_bs,
        "Resting ECG": resting_ecg,
        "Max HR": max_hr,
        "Exercise Angina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST Slope": st_slope
    }
    st.write(pd.DataFrame([input_summary]))
    
    # ----------------------------
    # Prediction Button
    # ----------------------------
    if st.button("Predict"):
        # Prepare input data
        raw_input = {
            'Age': age,
            'RestingBP': resting_bp,
            'Cholesterol': cholesterol,
            'FastingBS': fasting_bs,
            'MaxHR': max_hr,
            'Oldpeak': oldpeak,
        }

        # One-hot encoding according to model columns
        raw_input['Sex_M'] = 1 if sex=='M' else 0

        raw_input['ChestPainType_ATA'] = 1 if chest_pain=='ATA' else 0
        raw_input['ChestPainType_NAP'] = 1 if chest_pain=='NAP' else 0
        raw_input['ChestPainType_TA']  = 1 if chest_pain=='TA' else 0
        # ChestPainType_ASY not in model → ignore

        raw_input['RestingECG_Normal'] = 1 if resting_ecg=='Normal' else 0
        raw_input['RestingECG_ST']     = 1 if resting_ecg=='ST' else 0
        # RestingECG_LVH not in model → ignore

        raw_input['ExerciseAngina_Y'] = 1 if exercise_angina=='Y' else 0
        # ExerciseAngina_N not in model → ignore

        raw_input['ST_Slope_Flat'] = 1 if st_slope=='Flat' else 0
        raw_input['ST_Slope_Up']   = 1 if st_slope=='Up' else 0
        # ST_Slope_Down not in model → ignore

        # Convert to DataFrame
        input_df = pd.DataFrame([raw_input])

        # Ensure all expected columns exist
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Reorder columns according to model
        input_df = input_df[expected_columns]

        # Scale & predict
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

        # ----------------------------
        # Show Result
        # ----------------------------
        st.markdown("### Prediction Result:")
        if prediction == 1:
            st.error("High Risk of Heart Disease ⚠️")
            st.info("💡 Tips: Exercise regularly, monitor cholesterol, consult a doctor")
        else:
            st.success("Low Risk of Heart Disease ✅")
            st.info("💡 Tips: Maintain healthy lifestyle, balanced diet, regular checkups")

        # ----------------------------
        # Feature Chart
        # ----------------------------
        chart_data = pd.DataFrame({
            'Feature': ['Age','Cholesterol','MaxHR','Oldpeak'],
            'Value': [age, cholesterol, max_hr, oldpeak]
        })
        st.altair_chart(alt.Chart(chart_data).mark_bar(color='red').encode(
            x='Feature',
            y='Value'
        ), use_container_width=True)

with tab2:
    st.subheader("About the Model")
    st.markdown("""
    - **Model**: K-Nearest Neighbors (KNN)
    - **Scaler**: StandardScaler
    - **Features Used**: Age, Sex_M, ChestPainType_ATA/NAP/TA, RestingBP, Cholesterol, FastingBS, RestingECG_Normal/ST, MaxHR, ExerciseAngina_Y, Oldpeak, ST_Slope_Flat/Up
    - **Author**: Neha Ahirwar
    """)
