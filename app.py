# app.py
# pip install streamlit pandas torch shap
import streamlit as st
import pandas as pd
import torch
from sepsis_detector import TimeSeriesTransformer, HourlySepsisDataset

st.title("Sepsis Early Warning Demo (Prototype)")

uploaded = st.file_uploader("Upload hourly_features.csv (one patient or many)", type='csv')
if uploaded:
    df = pd.read_csv(uploaded)
    st.dataframe(df.head())
    # pick a patient
    pid = df['patient_id'].unique()[0]
    st.write("Showing patient:", pid)
    p_df = df[df['patient_id']==pid].sort_values('hour')
    st.line_chart(p_df.set_index('hour')[['HR','MAP','SpO2']].fillna(method='ffill'))

    # load model
    model = TimeSeriesTransformer(num_features=len([c for c in df.columns if c not in ['patient_id','hour','label_6h']]))
    model.load_state_dict(torch.load('model_fold1.pt', map_location='cpu'))
    model.eval()

    # make predictions for last seq
    ds = HourlySepsisDataset(p_df.reset_index(drop=True), seq_len=24, feature_cols=[c for c in df.columns if c not in ['patient_id','hour','label_6h']])
    sample = ds[-1]
    with st.spinner("Predicting..."):
        x = sample['x'].unsqueeze(0)
        mask = sample['mask'].unsqueeze(0)
        with torch.no_grad():
            score = torch.sigmoid(model(x, mask)).item()
        st.metric("Sepsis risk (next 6h)", f"{score:.3f}")
