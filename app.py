import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="CareGap Kenya | SHA Health Insurance Exclusion & Policy Simulator",
    page_icon="🇰🇪",
    layout="wide"
)

# Palette aligned with CareGap Kenya master notebook
COL_2022 = "#FFD700"
COL_2025 = "#228B22"

@st.cache_resource
def load_model(path):
    return joblib.load(path)

@st.cache_data
def load_county_data(path):
    return pd.read_csv(path)

# Locate artifacts in current directory or Google Drive output folder
DEFAULT_DIR = "/content/drive/MyDrive/CareGap_Kenya_Data/master_outputs"
model_file = "caregap_champion_model.joblib" if os.path.exists("caregap_champion_model.joblib") else os.path.join(DEFAULT_DIR, "caregap_champion_model.joblib")
policy_file = "county_policy_tiers_2026.csv" if os.path.exists("county_policy_tiers_2026.csv") else os.path.join(DEFAULT_DIR, "county_policy_tiers_2026.csv")

st.title("🇰🇪 CareGap Kenya: SHA Health Insurance Exclusion & Policy Decision Support")
st.markdown(
    "Tracking Kenya's transition from **NHIF (2022)** to **SHA/SHIF (2025–2026)** across all 47 counties, "
    "identifying exclusion risk drivers, and prioritizing county outreach."
)

if not (os.path.exists(model_file) and os.path.exists(policy_file)):
    st.error("Deployment artifacts not found. Please ensure caregap_champion_model.joblib and county_policy_tiers_2026.csv are in the app directory.")
    st.stop()

model = load_model(model_file)
county_df = load_county_data(policy_file)

tab1, tab2, tab3 = st.tabs([
    "1. Household Risk Screener",
    "2. 47-County EBI & Policy Tiers",
    "3. Reform Impact & Policy Brief"
])

# ---------------------------------------------------------
# TAB 1: INDIVIDUAL / HOUSEHOLD EXCLUSION RISK SCREENER
# ---------------------------------------------------------
with tab1:
    st.subheader("Resident & Household SHA Exclusion Risk Screener")
    st.caption("Designed for Community Health Promoters (CHPs) and County Health Management Teams.")

    c1, c2, c3 = st.columns(3)
    with c1:
        county = st.selectbox("County of Residence", sorted(county_df["county"].unique()))
        residence = st.radio("Residence Setting", ["Rural", "Urban"], horizontal=True)
        wealth_group = st.selectbox("Household Wealth Quintile", ["Poorest", "Poorer", "Middle", "Richer", "Richest"])
    with c2:
        age = st.slider("Resident Age (Years)", min_value=0, max_value=95, value=28)
        sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
        education = st.selectbox("Highest Education Level", ["No education", "Primary", "Secondary", "Higher"])
    with c3:
        household_head_sex = st.radio("Household Head Sex", ["Male", "Female"], horizontal=True)
        household_size = st.number_input("Household Size (Members)", min_value=1, max_value=25, value=4)
        owns_informal_business = st.checkbox("Household Operates Informal Business", value=True)
        owns_agricultural_land = st.checkbox("Household Owns Agricultural Land", value=False)

    # Derive age_group matching training schema
    if age <= 14:
        age_group = "0-14"
    elif age <= 24:
        age_group = "15-24"
    elif age <= 59:
        age_group = "25-59"
    else:
        age_group = "60+"

    input_row = pd.DataFrame([{
        "county": county,
        "residence": residence,
        "wealth_group": wealth_group,
        "education": education,
        "sex": sex,
        "age_group": age_group,
        "household_head_sex": household_head_sex,
        "age": float(age),
        "household_size": float(household_size),
        "owns_informal_business": float(int(owns_informal_business)),
        "owns_agricultural_land": float(int(owns_agricultural_land)),
    }])

    risk_prob = float(model.predict_proba(input_row)[0, 1]) * 100
    county_row = county_df[county_df["county"] == county].iloc[0]

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Exclusion Risk", f"{risk_prob:.1f}%", delta=f"{risk_prob - 59.1:+.1f} pp vs. National Avg", delta_color="inverse")
    m2.metric(f"{county} Uninsured Rate (2025–2026)", f"{county_row['2025-2026']:.1f}%", delta=f"{county_row['Change_pp']:+.1f} pp vs. 2022", delta_color="inverse")
    m3.metric("County Policy Tier", county_row["Policy_Tier"].split(":")[0], delta=f"EBI Score: {county_row['EBI_Score']:.1f}/100")

    if risk_prob >= 70:
        st.warning(
            "**High Exclusion Risk — Recommended Action:** Prioritize household for SHA indigency/vulnerability "
            "means-testing subsidy verification and assisted mobile registration via local CHP."
        )
    elif risk_prob >= 45:
        st.info(
            "**Moderate Exclusion / Lapse Risk — Recommended Action:** Enroll in flexible M-Pesa micro-installment "
            "SHIF payment reminders tailored for informal/seasonal income earners."
        )
    else:
        st.success(
            "**Lower Exclusion Risk — Recommended Action:** Confirm active monthly SHIF remittance status and dependent linkage."
        )

# ---------------------------------------------------------
# TAB 2: 47-COUNTY EBI & POLICY TIER EXPLORER
# ---------------------------------------------------------
with tab2:
    st.subheader("47-County Exclusion Burden Index (EBI) & SHIF Retention Tracker")
    selected_tiers = st.multiselect(
        "Filter by Policy Action Tier",
        options=sorted(county_df["Policy_Tier"].unique()),
        default=sorted(county_df["Policy_Tier"].unique())
    )
    filtered_df = county_df[county_df["Policy_Tier"].isin(selected_tiers)].copy()

    fig_bar = px.bar(
        filtered_df.sort_values("2025-2026", ascending=True),
        x="2025-2026",
        y="county",
        color="Policy_Tier",
        orientation="h",
        labels={"2025-2026": "Weighted Uninsured Rate 2025–2026 (%)", "county": "County"},
        title="Post-SHA Uninsured Rate by County & Policy Action Tier",
        height=850
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("### County Policy Intelligence Table")
    st.dataframe(
        filtered_df[["county", "2022", "2025-2026", "Change_pp", "Share_of_Uninsured_2025_%", "EBI_Score", "SHIF_Lapse_Rate_%", "Policy_Tier"]],
        use_container_width=True
    )

# ---------------------------------------------------------
# TAB 3: EXECUTIVE REFORM & POLICY BRIEF
# ---------------------------------------------------------
with tab3:
    st.subheader("Executive Policy Summary: 2022 NHIF vs. 2025–2026 SHA Rollout")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2022 Uninsured (NHIF)", "73.5%")
    k2.metric("2025–2026 Uninsured (SHA)", "59.1%", delta="-14.4 pp (p < 0.0001)", delta_color="inverse")
    k3.metric("Counties Analyzed", "47 / 47")
    k4.metric("Survey Records Modeled", "182,100")

    st.markdown("""
    ### Key Strategic Takeaways
    1. **Significant National Coverage Expansion:** Health insurance exclusion fell by **14.4 percentage points** nationally between 2022 and 2025–2026, driven by expanded SHA registration across men, women, and children.
    2. **The Registration-to-Payment Drop-Off:** Nominal SHA registration exceeds active monthly SHIF payment. Payment lapses cluster among lower wealth quintiles and informal-business households, requiring flexible mobile micro-contributions.
    3. **Dual-Track County Targeting:** Using the **Exclusion Burden Index (EBI)** separates high-rate arid/rural counties (needing subsidized indigent enrollment) from populous urban hubs (needing informal-sector retention).
    """)
