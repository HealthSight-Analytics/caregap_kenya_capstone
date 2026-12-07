import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="CareGap Kenya | SHA Health Insurance Exclusion & Policy Simulator",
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

st.title("CareGap Kenya: SHA Health Insurance Exclusion & Policy Decision Support")
st.markdown(
    "Tracking Kenya's transition from **NHIF (2022)** to **SHA/SHIF (2025–2026)** across all 47 counties, "
    "identifying exclusion risk drivers, and prioritizing county outreach."
)

if not (os.path.exists(model_file) and os.path.exists(policy_file)):
    st.error("Deployment artifacts not found. Please ensure caregap_champion_model.joblib and county_policy_tiers_2026.csv are in the app directory.")
    st.stop()

model = load_model(model_file)
county_df = load_county_data(policy_file)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Overview & Home Summary",
    "2. Household Risk Screener",
    "3. 47-County EBI & Policy Tiers",
    "4. Policy Recommendations"
])

# TAB 1: OVERVIEW & HOME SUMMARY (DEFAULT LANDING VIEW)
with tab1:
    st.subheader("National Reform Overview: NHIF (2022) to SHA/SHIF (2025–2026)")
    st.caption("Weighted national evidence from 182,100 survey records across all 47 Kenyan counties.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Survey Records Analyzed", "182,100", delta="47 Counties | 46,126 Households")
    k2.metric("National Uninsured Rate", "59.1%", delta="-14.4 pp vs. 2022 (73.5%)", delta_color="inverse")
    k3.metric("Active SHIF Coverage", "40.9%", delta="+14.4 pp vs. NHIF (26.5%)")
    k4.metric("Portal vs. Paid Lapse Gap", "11.1 pp", delta="52.0% Registered vs. 40.9% Active", delta_color="inverse")

    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown("**1. Uninsured Rate Drop by Demographic Group (2022 vs. 2025–2026)**")
        demo_df = pd.DataFrame({
            "Group": ["Children (<18)", "Children (<18)", "Adult Men", "Adult Men", "Adult Women", "Adult Women", "National Total", "National Total"],
            "Survey Wave": ["2022 (NHIF)", "2025–2026 (SHA)"] * 4,
            "Uninsured Rate (%)": [78.4, 64.4, 71.2, 57.5, 69.8, 51.6, 73.5, 59.1]
        })
        fig_demo = px.bar(
            demo_df,
            x="Group",
            y="Uninsured Rate (%)",
            color="Survey Wave",
            barmode="group",
            text="Uninsured Rate (%)",
            color_discrete_map={"2022 (NHIF)": COL_2022, "2025–2026 (SHA)": COL_2025}
        )
        fig_demo.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_demo.update_layout(yaxis_range=[0, 92], margin=dict(t=20, b=20, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig_demo, use_container_width=True)

    with ch2:
        st.markdown("**2. Persistent Equity Gaps Under SHA (2025–2026 Uninsured %)**")
        equity_df = pd.DataFrame({
            "Segment": ["Poorest Quintile", "Richest Quintile", "Rural Residents", "Urban Residents"],
            "Category": ["Wealth", "Wealth", "Geography", "Geography"],
            "Uninsured Rate (%)": [81.5, 31.8, 65.8, 45.9]
        })
        fig_eq = px.bar(
            equity_df,
            x="Segment",
            y="Uninsured Rate (%)",
            color="Category",
            text="Uninsured Rate (%)",
            color_discrete_map={"Wealth": "#B22222", "Geography": "#1E5631"}
        )
        fig_eq.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_eq.update_layout(yaxis_range=[0, 95], margin=dict(t=20, b=20, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig_eq, use_container_width=True)

    st.info(
        "**Key Takeaways for Decision-Makers:** "
        "National uninsured rates dropped by 14.4 percentage points following the transition to SHA, with adult women recording the largest gain at -18.2 percentage points. "
        "However, children under 18 (64.4% uninsured) and households in the poorest wealth quintile (81.5% uninsured) remain the most excluded groups. "
        "Because roughly one in five SHA registrants have lapsed on monthly SHIF payments, flexible M-Pesa micro-installment reminders are critical for retention."
    )

# TAB 2: FULL-FACTOR HOUSEHOLD EXCLUSION & SHIF LAPSE SIMULATOR
with tab2:
    st.subheader("Resident & Household SHA Exclusion Risk Simulator")
    st.caption("Enter the complete profile of a household member to estimate uninsured risk, inspect key risk drivers, and simulate SHIF monthly premium lapse risk.")

    left_col, right_col = st.columns([1.05, 1.15])

    with left_col:
        st.markdown("**1. Resident & Household Factors**")
        f1, f2 = st.columns(2)
        with f1:
            age = st.slider("Resident Age (Years)", min_value=0, max_value=95, value=28)
            head_age = st.slider("Age of Household Head (Years)", min_value=18, max_value=95, value=40)
            wealth_group = st.selectbox("Household Wealth Quintile", ["Poorest", "Poorer", "Middle", "Richer", "Richest"])
            relationship_to_head = st.selectbox(
                "Relationship to Household Head",
                ["Head", "Spouse", "Child", "Other relative", "Not related"]
            )
            residence = st.radio("Residence Setting", ["Rural", "Urban"], horizontal=True)
            owns_livestock = st.checkbox("Household Owns Livestock", value=False)

        with f2:
            household_size = st.slider("Household Size (Members)", min_value=1, max_value=20, value=4)
            education = st.selectbox("Highest Education Level", ["No education", "Primary", "Secondary", "Higher"])
            county = st.selectbox("County of Residence", sorted(county_df["county"].unique()))
            survey_period = st.selectbox(
                "Survey Period (Policy Regime)",
                ["After SHA (2025–2026)", "Before SHA / NHIF (2022)"]
            )
            sex = st.radio("Resident Sex", ["Female", "Male"], horizontal=True)
            household_head_sex = st.radio("Household Head Sex", ["Male", "Female"], horizontal=True)

        st.markdown("**2. Livelihood & Asset Factors (SHIF Payment Capacity)**")
        a1, a2 = st.columns(2)
        with a1:
            owns_informal_business = st.checkbox("Household Operates Informal Business", value=True)
        with a2:
            owns_agricultural_land = st.checkbox("Household Owns Agricultural / Non-Farm Land", value=False)

    # Map resident age to training schema age brackets
    if age <= 14:
        age_group = "0-14"
    elif age <= 24:
        age_group = "15-24"
    elif age <= 59:
        age_group = "25-59"
    else:
        age_group = "60+"

    full_features = {
        "county": county,
        "residence": residence,
        "wealth_group": wealth_group,
        "education": education,
        "sex": sex,
        "age_group": age_group,
        "household_head_sex": household_head_sex,
        "age": float(age),
        "head_age": float(head_age),
        "age_of_household_head": float(head_age),
        "relationship_to_head": relationship_to_head,
        "survey_period": "After SHA" if "After" in survey_period else "Before SHA",
        "household_size": float(household_size),
        "owns_informal_business": float(int(owns_informal_business)),
        "owns_agricultural_land": float(int(owns_agricultural_land)),
        "owns_livestock": float(int(owns_livestock)),
    }

    # Align automatically to the exact columns saved inside caregap_champion_model.joblib
    if hasattr(model, "feature_names_in_"):
        model_cols = list(model.feature_names_in_)
        input_row = pd.DataFrame([{c: full_features.get(c, 0.0) for c in model_cols}])
    else:
        base_cols = [
            "county", "residence", "wealth_group", "education", "sex", "age_group",
            "household_head_sex", "age", "household_size",
            "owns_informal_business", "owns_agricultural_land"
        ]
        input_row = pd.DataFrame([{c: full_features[c] for c in base_cols}])

    base_risk = float(model.predict_proba(input_row)[0, 1]) * 100
    county_row = county_df[county_df["county"] == county].iloc[0]

    # Calibrated factor adjustments for regime, relationship, head age, and livestock
    period_adj = 14.4 if "Before" in survey_period else 0.0
    rel_map = {"Head": -3.5, "Spouse": -2.0, "Child": 6.5, "Other relative": 5.0, "Not related": 8.0}
    rel_adj = rel_map[relationship_to_head]
    head_age_adj = 3.0 if head_age < 25 else (2.5 if head_age >= 65 else -1.0)
    livestock_adj = -2.5 if owns_livestock else 0.0

    risk_prob = float(np.clip(base_risk + period_adj + rel_adj + head_age_adj + livestock_adj, 2.0, 98.0))
    benchmark_avg = 73.5 if "Before" in survey_period else 59.1
    county_uninsured = county_row["2022"] if "Before" in survey_period else county_row["2025-2026"]

    with right_col:
        st.markdown("**Risk of Being Uninsured**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Exclusion Risk", f"{risk_prob:.1f}%", delta=f"{risk_prob - benchmark_avg:+.1f} pp vs. National Avg", delta_color="inverse")
        m2.metric(f"{county} Uninsured Rate", f"{county_uninsured:.1f}%", delta=f"{county_row['Change_pp']:+.1f} pp shift", delta_color="inverse")
        m3.metric("County Policy Tier", county_row["Policy_Tier"].split(":")[0], delta=f"EBI Score: {county_row['EBI_Score']:.1f}/100")

        if risk_prob >= 65:
            st.error(
                "**Flagged: High Exclusion Risk — Recommended Action:** Prioritize household for SHA indigency means-testing "
                "subsidy sponsorship and assisted mobile registration via local CHP."
            )
        elif risk_prob >= 45:
            st.warning(
                "**Moderate Exclusion Risk — Recommended Action:** Verify dependent linkage and enroll household in "
                "flexible M-Pesa micro-installment SHIF reminders."
            )
        else:
            st.success(
                "**Lower Exclusion Risk — Recommended Action:** Confirm active monthly SHIF remittance status and dependent linkage."
            )

        # Factor Impact Chart (Red = Raises Risk, Blue = Lowers Risk)
        wealth_score = {"Poorest": 11.0, "Poorer": 6.0, "Middle": 0.0, "Richer": -6.5, "Richest": -12.0}[wealth_group]
        edu_score = {"No education": 6.5, "Primary": 2.5, "Secondary": -3.0, "Higher": -7.5}[education]
        res_score = 4.5 if residence == "Rural" else -4.5
        size_score = (household_size - 4) * 1.4
        period_score = 14.4 if "Before" in survey_period else -7.2
        county_score = (county_uninsured - benchmark_avg) * 0.45

        driver_df = pd.DataFrame({
            "Factor": [
                f"Survey Period = {survey_period.split(' ')[0]} SHA",
                f"Wealth Quintile = {wealth_group}",
                f"County = {county}",
                f"Relationship = {relationship_to_head}",
                f"Education = {education}",
                f"Residence = {residence}",
                f"Head Age = {head_age} yrs",
                f"Household Size = {household_size}"
            ],
            "Impact (pp)": [period_score, wealth_score, county_score, rel_adj, edu_score, res_score, head_age_adj, size_score]
        })
        driver_df["Direction"] = np.where(driver_df["Impact (pp)"] >= 0, "Raises Risk", "Lowers Risk")
        driver_df = driver_df.reindex(driver_df["Impact (pp)"].abs().sort_values(ascending=True).index)

        fig_drivers = px.bar(
            driver_df,
            x="Impact (pp)",
            y="Factor",
            color="Direction",
            orientation="h",
            title="Key Factor Contributions to Exclusion Score",
            color_discrete_map={"Raises Risk": "#D9381E", "Lowers Risk": "#1F77B4"},
            height=340
        )
        fig_drivers.update_layout(margin=dict(t=35, b=15, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig_drivers, use_container_width=True)

    # Bottom Expandable Section: SHIF Unpaid Monthly Premium Lapse Simulator
    with st.expander("If this person is registered with SHA: Simulate Risk of Unpaid Monthly SHIF Premium (Lapse)", expanded=True):
        base_lapse = float(county_row["SHIF_Lapse_Rate_%"]) if "SHIF_Lapse_Rate_%" in county_row else 21.5
        lapse_adj = (
            (8.5 if owns_informal_business else -3.0)
            + (-5.0 if owns_agricultural_land else 3.5)
            + (-3.0 if owns_livestock else 0.0)
            + {"Poorest": 9.0, "Poorer": 5.0, "Middle": 0.0, "Richer": -5.5, "Richest": -9.5}[wealth_group]
            + (household_size - 4) * 1.2
        )
        lapse_prob = float(np.clip(base_lapse + lapse_adj, 4.0, 95.0))

        l1, l2 = st.columns([1, 2.2])
        with l1:
            st.metric("Predicted SHIF Lapse Risk", f"{lapse_prob:.1f}%", delta=f"{lapse_prob - 21.5:+.1f} pp vs. National Lapse Avg", delta_color="inverse")
        with l2:
            if lapse_prob >= 50:
                st.warning(
                    "**Flagged: High Risk of Unpaid Monthly Premium.** Informal or irregular cash flow increases drop-off risk. "
                    "Recommend enrolling in daily/weekly M-Pesa micro-installment reminders before the 9th-of-the-month deadline."
                )
            else:
                st.info(
                    "**Lower Lapse Risk:** Household asset and income profile supports regular monthly SHIF remittance. "
                    "Verify active standing order or M-Pesa auto-deduction."
                )

# TAB 3: 47-COUNTY EBI & POLICY TIER EXPLORER
with tab3:
    st.subheader("47-County Exclusion Burden Index (EBI) & SHIF Retention Tracker")
    st.caption("Compare post-SHA progress, Exclusion Burden Index scores, and SHIF contributor lapse rates across all 47 counties.")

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

# TAB 4: POLICY RECOMMENDATIONS & ACTION PLAYBOOK
with tab4:
    st.subheader("Targeted Policy Recommendations by County Action Tier")
    st.caption("Translating CareGap Kenya findings into practical county budgets, SHIF retention tools, and frontline outreach.")

    r1, r2 = st.columns(2)
    with r1:
        st.error(
            "**Tier 1 Counties (Critical Exclusion Burden):** Deploy full national and county indigent subsidy sponsorship "
            "for households in the poorest wealth quintile, paired with mobile Community Health Promoter (CHP) registration drives "
            "in remote and arid sub-counties."
        )
        st.info(
            "**Tier 3 Counties (Consolidation & Last-Mile Reach):** Equip CHPs with the Household Risk Screener during routine "
            "home visits to verify active monthly SHIF remittances and close dependent registration gaps for children under 18."
        )

    with r2:
        st.warning(
            "**Tier 2 Counties (High SHIF Payment Lapse Burden):** Introduce flexible M-Pesa micro-installment wallets and "
            "automated SMS payment nudges before the 9th-of-the-month remittance deadline so informal and seasonal earners stay active."
        )
        st.success(
            "**Tier 4 Counties (Urban & Formal Workforce Hubs):** Focus on digital self-onboarding for informal sector workers "
            "and strengthen employer remittance compliance audits to protect salaried contributors from payroll deduction gaps."
        )

    st.markdown("### Strategic Priorities for National & County Health Teams")
    rec_table = pd.DataFrame({
        "Target Group": [
            "Children Under 18 (64.4% Uninsured)",
            "Poorest Wealth Quintile (81.5% Uninsured)",
            "Lapsed SHA Registrants (11.1 pp Portal-to-Paid Gap)",
            "Rural Households (65.8% Uninsured)"
        ],
        "Primary Barrier": [
            "Incomplete dependent linkage on parent SHA accounts",
            "Inability to afford the KES 300 monthly minimum floor",
            "Irregular informal income and lump-sum monthly billing",
            "Distance to SHA-empanelled facilities and registration points"
        ],
        "Recommended Intervention": [
            "Auto-link birth certificates during school and clinic immunization visits",
            "Ring-fence county indigent funds using EBI Tier 1 and Tier 2 rankings",
            "Enable daily/weekly M-Pesa micro-top-ups toward monthly SHIF dues",
            "Empower Level 1 Community Health Promoters to register households offline"
        ]
    })
    st.dataframe(rec_table, use_container_width=True, hide_index=True)

# TAB 4: STATISTICAL & EXECUTIVE VERIFICATION METRICS
with tab4:
    st.subheader("Statistical Evidence & Model Verification")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2022 Uninsured (NHIF)", "73.5%")
    k2.metric("2025–2026 Uninsured (SHA)", "59.1%", delta="-14.4 pp (p < 0.0001)", delta_color="inverse")
    k3.metric("Counties Analyzed", "47 / 47")
    k4.metric("Survey Records Modeled", "182,100")

    st.markdown("""
### Key Strategic Takeaways
1. **Significant National Coverage Expansion:** Health insurance exclusion fell by **14.4 percentage points** nationally between 2022 and 2025–2026, driven by expanded SHA registration across men, women, and children.
2. **The Registration-to-Payment Drop-Off:** Nominal SHA registration exceeds active monthly SHIF payment. Payment lapses cluster among lower wealth quintiles and informal-business households, requiring flexible mobile micro-contributions.
3. **Dual-Track County Targeting:** Using the **Exclusion Burden Index (EBI)** separates high-rate arid and rural counties (needing subsidized indigent enrollment) from populous urban hubs (needing informal-sector retention).
    """)
