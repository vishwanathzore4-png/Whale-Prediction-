import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Whale Conversion Predictor",
    page_icon="🎮",
    layout="centered",
)

MODEL_PATH = "whale_conversion_model.pkl"


@st.cache_resource
def load_model():
    """Load the trained scikit-learn Pipeline (preprocessing + model)."""
    return joblib.load("models/whale_prediction_model.pkl")


# --------------------------------------------------------------------------
# Load model (with error handling)
# --------------------------------------------------------------------------
try:
    model = load_model()
    model_load_error = None
except FileNotFoundError:
    model = None
    model_load_error = (
        f"Could not find '{MODEL_PATH}'. Make sure the model file is in the "
        "same directory as this app."
    )
except Exception as e:
    model = None
    model_load_error = f"Failed to load model: {e}"

# --------------------------------------------------------------------------
# Sidebar - project / model info
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("About this project")
    st.markdown(
        """
**Task:** Binary classification

**Target:** `converted_to_payer`
(1 = player converts to a paying user, 0 = stays free-to-play)

**Model:** Logistic Regression, selected via 5-fold
Stratified Cross-Validation on ROC-AUC among Logistic Regression,
Decision Tree, KNN, and Random Forest candidates.

**Preprocessing (inside the pipeline):**
- Numeric features: median imputation + standard scaling
- Categorical features: most-frequent imputation + one-hot encoding

**Held-out test performance:**
- ROC-AUC: ≈ 0.73
- The dataset is imbalanced (~13% converters), so accuracy alone is
  not a reliable indicator — this app shows the predicted
  **conversion probability**, which is more useful for ranking and
  prioritizing players than the raw 0/1 label.
        """
    )

# --------------------------------------------------------------------------
# Main content
# --------------------------------------------------------------------------
st.title("🎮 Mobile Game Whale Conversion Predictor")
st.markdown(
    "Predict whether a free-to-play mobile game player is likely to "
    "**convert into a paying customer**, based on their early in-game "
    "behavior. Enter a player's stats below and click **Predict**."
)

if model_load_error:
    st.error(model_load_error)
    st.stop()

st.divider()

# --------------------------------------------------------------------------
# Input widgets
# --------------------------------------------------------------------------
st.subheader("Player Profile")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=13, max_value=80, value=27, step=1)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    country = st.selectbox(
        "Country",
        ["USA", "UK", "Canada", "Germany", "Brazil", "Mexico", "India",
         "Indonesia", "Philippines", "Japan"],
    )
    acquisition_channel = st.selectbox(
        "Acquisition Channel",
        ["organic", "paid_social", "paid_search", "influencer", "referral"],
    )
    device_type = st.selectbox("Device Type", ["Android", "iOS"])
    days_since_install = st.number_input(
        "Days Since Install", min_value=0, max_value=365, value=14, step=1
    )
    sessions_last_7d = st.number_input(
        "Sessions in Last 7 Days", min_value=0, max_value=100, value=7, step=1
    )
    avg_session_length_min = st.number_input(
        "Avg Session Length (min)", min_value=0.0, max_value=200.0, value=10.5, step=0.5
    )
    total_playtime_hours = st.number_input(
        "Total Playtime (hours)", min_value=0.0, max_value=1000.0, value=2.7, step=0.5
    )
    levels_completed = st.number_input(
        "Levels Completed", min_value=0, max_value=500, value=13, step=1
    )

with col2:
    current_level = st.number_input(
        "Current Level", min_value=1, max_value=500, value=14, step=1
    )
    tutorial_completed = st.checkbox("Tutorial Completed", value=True)
    num_friends_connected = st.number_input(
        "Friends Connected", min_value=0, max_value=200, value=2, step=1
    )
    push_notifications_enabled = st.checkbox("Push Notifications Enabled", value=True)
    ad_views = st.number_input("Ad Views", min_value=0, max_value=500, value=6, step=1)
    rewarded_ad_views = st.number_input(
        "Rewarded Ad Views", min_value=0, max_value=200, value=2, step=1
    )
    store_visits = st.number_input("Store Visits", min_value=0, max_value=200, value=2, step=1)
    items_viewed_in_store = st.number_input(
        "Items Viewed in Store", min_value=0, max_value=500, value=4, step=1
    )
    wishlist_items = st.number_input("Wishlist Items", min_value=0, max_value=100, value=1, step=1)
    days_active_last_30 = st.number_input(
        "Days Active in Last 30", min_value=0, max_value=30, value=15, step=1
    )

st.subheader("Engagement Details")
col3, col4 = st.columns(2)
with col3:
    streak_days = st.number_input("Streak Days", min_value=0, max_value=365, value=2, step=1)
    rage_quit_events = st.number_input(
        "Rage Quit Events", min_value=0, max_value=200, value=3, step=1
    )
with col4:
    level_fail_rate = st.slider(
        "Level Fail Rate", min_value=0.0, max_value=1.0, value=0.60, step=0.01
    )
    social_shares = st.number_input("Social Shares", min_value=0, max_value=100, value=0, step=1)

st.divider()

# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
if st.button("Predict", type="primary", use_container_width=True):
    try:
        # Column names/order must match what the pipeline was trained on.
        input_df = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "country": country,
            "acquisition_channel": acquisition_channel,
            "device_type": device_type,
            "days_since_install": days_since_install,
            "sessions_last_7d": sessions_last_7d,
            "avg_session_length_min": avg_session_length_min,
            "total_playtime_hours": total_playtime_hours,
            "levels_completed": levels_completed,
            "current_level": current_level,
            "tutorial_completed": int(tutorial_completed),
            "num_friends_connected": num_friends_connected,
            "push_notifications_enabled": int(push_notifications_enabled),
            "ad_views": ad_views,
            "rewarded_ad_views": rewarded_ad_views,
            "store_visits": store_visits,
            "items_viewed_in_store": items_viewed_in_store,
            "wishlist_items": wishlist_items,
            "days_active_last_30": days_active_last_30,
            "streak_days": streak_days,
            "rage_quit_events": rage_quit_events,
            "level_fail_rate": level_fail_rate,
            "social_shares": social_shares,
        }])

        prediction = model.predict(input_df)[0]
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            if prediction == 1:
                st.success("### Predicted: Likely to Convert 💰")
            else:
                st.info("### Predicted: Unlikely to Convert")

        # Show probability if the model supports it (Logistic Regression does)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)[0]
            conversion_prob = proba[1]
            with result_col2:
                st.metric("Conversion Probability", f"{conversion_prob:.1%}")
            st.progress(min(max(conversion_prob, 0.0), 1.0))
            st.caption(
                "Because converters are rare (~13% of players) and the model "
                "was tuned for ranking (ROC-AUC) rather than a fixed 0/1 cutoff, "
                "the probability score is more informative than the label alone — "
                "use it to rank/prioritize players for targeted offers."
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption(
    "This app is for portfolio/demonstration purposes. Predictions reflect "
    "patterns in historical training data and are not guarantees of future behavior."
)
