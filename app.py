import streamlit as st
import pandas as pd
import requests
import time
import os

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Deal Intelligence Agent", page_icon="🤖", layout="wide")

st.title("🤝 Deal Intelligence Agent")
st.markdown("Your AI assistant for remembering deal history, analyzing notes, and predicting outcomes.")

# Tabs
tab1, tab2, tab3 = st.tabs(["Dashboard & Predictions", "Analyze Notes", "Chat With Memory"])

with tab1:
    st.header("Deal Predictor")
    
    st.sidebar.header("Deal Parameters")
    
    # Data Synchronization Button
    if st.sidebar.button("🔄 Sync AI Memory", help="Update memory and retrain models from CSV"):
        with st.spinner("Synchronizing data..."):
            try:
                response = requests.post(f"{API_URL}/sync")
                if response.status_code == 200:
                    st.sidebar.success("✅ Memory & Models Updated!")
                else:
                    st.sidebar.error("❌ Sync Failed.")
            except Exception as e:
                st.sidebar.error(f"Error: {e}")

    with st.sidebar.form("predict_form"):
        industry = st.selectbox("Industry", ["SaaS", "Finance", "Healthcare", "Retail", "Manufacturing", "Education"])
        deal_size = st.number_input("Deal Size ($)", min_value=1000, value=50000, step=1000)
        calls_count = st.number_input("Calls Count", min_value=0, value=5)
        emails_count = st.number_input("Emails Count", min_value=0, value=10)
        meetings_count = st.number_input("Meetings Count", min_value=0, value=2)
        sentiment_score = st.slider("Sentiment Score", 0.0, 1.0, 0.7)
        objections_count = st.number_input("Objections Count", min_value=0, value=1)
        competitor_mentioned = st.selectbox("Competitor Mentioned", ["Yes", "No"])
        pricing_issue = st.selectbox("Pricing Issue", ["Yes", "No"])
        stakeholder_count = st.number_input("Stakeholder Count", min_value=1, value=3)
        days_in_pipeline = st.number_input("Days in Pipeline", min_value=1, value=30)
        last_activity_days = st.number_input("Days Since Last Activity", min_value=0, value=2)
        engagement_score = st.slider("Engagement Score", 0, 100, 80)
        rep_experience = st.number_input("Rep Experience (Years)", min_value=1, value=5)
        won_previous_deals = st.number_input("Won Previous Deals with Client", min_value=0, value=0)
        
        submitted = st.form_submit_button("Predict Outcome")

    if submitted:
        payload = {
            "industry": industry,
            "deal_size": deal_size,
            "calls_count": calls_count,
            "emails_count": emails_count,
            "meetings_count": meetings_count,
            "sentiment_score": sentiment_score,
            "objections_count": objections_count,
            "competitor_mentioned": competitor_mentioned,
            "pricing_issue": pricing_issue,
            "stakeholder_count": stakeholder_count,
            "days_in_pipeline": days_in_pipeline,
            "last_activity_days": last_activity_days,
            "engagement_score": engagement_score,
            "rep_experience": rep_experience,
            "won_previous_deals": won_previous_deals
        }
        
        with st.spinner("Analyzing deal..."):
            try:
                response = requests.post(f"{API_URL}/predict", json=payload)
                if response.status_code == 200:
                    data = response.json()
                    st.success("Prediction Complete!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Win Probability", f"{data['win_probability']}%")
                    with col2:
                        st.metric("Recommended Strategy", data['recommended_strategy'])
                        
                    if data['win_probability'] < 40:
                        st.warning("⚠️ High Risk Deal: Consider switching strategy or offering a discount.")
                    elif data['win_probability'] > 75:
                        st.balloons()
                        st.success("🌟 High Probability Deal: Keep up the momentum!")
                else:
                    st.error(f"Error from API: {response.text}")
            except Exception as e:
                st.error(f"Could not connect to API. Is it running? {e}")

with tab2:
    st.header("NLP Notes Analyzer")
    st.write("Paste meeting notes or CRM logs to extract insights automatically.")
    notes = st.text_area("Meeting Notes", height=150, placeholder="Client worried about pricing and competitor Salesforce...")
    
    if st.button("Analyze Notes"):
        if notes:
            with st.spinner("Processing text..."):
                try:
                    response = requests.post(f"{API_URL}/analyze_notes", json={"text": notes})
                    if response.status_code == 200:
                        info = response.json()
                        st.write("### Extracted Insights")
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Sentiment", info["Sentiment"])
                        col2.metric("Competitors", info["Competitors"])
                        col3.metric("Objections", info["Objections"])
                        col4.metric("Risk Score", info["Risk_Score"])
                    else:
                        st.error("Error from API")
                except Exception as e:
                    st.error(f"Could not connect to API. {e}")

with tab3:
    st.header("Chat With Deal Memory")
    st.write("Ask questions about past deals, objections, and winning strategies.")
    
    query = st.text_input("Ask a question:", placeholder="What worked in similar lost deals?")
    if st.button("Ask Memory Engine"):
        if query:
            with st.spinner("Searching ChromaDB memory..."):
                try:
                    response = requests.post(f"{API_URL}/ask_memory", json={"query": query})
                    if response.status_code == 200:
                        st.markdown(response.json()["response"])
                    else:
                        st.error("Error from API")
                except Exception as e:
                    st.error(f"Could not connect to API. {e}")

st.markdown("---")
st.caption("Deal Intelligence Agent | Built with Streamlit, FastAPI & Machine Learning")
