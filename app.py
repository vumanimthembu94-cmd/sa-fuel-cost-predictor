import streamlit as st
import pandas as pd
import joblib

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(
    page_title="SA Fuel Cost Predictor",
    page_icon="⛽",
    layout="wide"
)

# -------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------
st.markdown(
    """
    <style>
    /* Entire website background */
    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: #050505;
        color: #ffffff;
    }

    [data-testid="stHeader"] {
        background-color: #050505;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Main heading */
    .header-card {
        background: linear-gradient(
            135deg,
            #111111,
            #064e3b,
            #047857
        );
        padding: 35px;
        border: 1px solid #10b981;
        border-radius: 22px;
        color: white;
        text-align: center;
        box-shadow: 0 12px 35px rgba(16, 185, 129, 0.22);
        margin-bottom: 25px;
    }

    .header-card h1 {
        color: #ffffff;
        font-size: 42px;
        margin-bottom: 8px;
    }

    .header-card p {
        color: #d1fae5;
        font-size: 17px;
        margin-bottom: 0;
    }

    /* Section headings */
    .section-heading {
        color: #34d399;
        font-size: 24px;
        font-weight: 700;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    /* Input labels */
    label,
    [data-testid="stWidgetLabel"] p {
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    /* Input fields */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        color: #ffffff !important;
        background-color: #181818 !important;
        border: 1px solid #3f3f46 !important;
        border-radius: 10px;
    }

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input {
        color: #ffffff !important;
    }

    /* Number input buttons */
    [data-testid="stNumberInput"] button {
        color: white !important;
        background-color: #262626 !important;
    }

    /* Horizontal divider */
    hr {
        border-color: #333333 !important;
    }

    /* Prediction button */
    div.stButton > button {
        width: 100%;
        height: 55px;
        color: white;
        background: linear-gradient(
            90deg,
            #047857,
            #10b981
        );
        border: none;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 700;
        box-shadow: 0 7px 20px rgba(16, 185, 129, 0.25);
        transition: 0.25s;
    }

    div.stButton > button:hover {
        color: white;
        border: none;
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.4);
    }

    /* Machine-learning result card */
    .result-card {
        background: linear-gradient(
            145deg,
            #111827,
            #052e26,
            #064e3b
        );
        color: white;
        padding: 35px;
        border: 2px solid #10b981;
        border-radius: 20px;
        margin-top: 25px;
        box-shadow: 0 12px 35px rgba(16, 185, 129, 0.3);
    }

    .result-title {
        color: #6ee7b7;
        font-size: 18px;
        font-weight: 700;
        text-align: center;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .result-value {
        color: #ffffff;
        font-size: 54px;
        font-weight: 900;
        text-align: center;
        margin: 8px 0 25px 0;
        text-shadow: 0 0 18px rgba(52, 211, 153, 0.55);
    }

    .summary-heading {
        color: #34d399;
        font-size: 20px;
        font-weight: 700;
        border-bottom: 1px solid #39705f;
        padding-bottom: 10px;
        margin-bottom: 15px;
    }

    .summary-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
    }

    .summary-item {
        background-color: rgba(0, 0, 0, 0.35);
        border: 1px solid #285c4d;
        border-radius: 10px;
        padding: 13px;
    }

    .summary-label {
        color: #9ca3af;
        font-size: 12px;
        margin-bottom: 3px;
    }

    .summary-value {
        color: #ffffff;
        font-size: 16px;
        font-weight: 700;
    }

    .footer {
        color: #9ca3af;
        text-align: center;
        font-size: 13px;
        padding-top: 35px;
    }

    @media (max-width: 600px) {
        .header-card h1 {
            font-size: 30px;
        }

        .result-value {
            font-size: 42px;
        }

        .summary-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
@st.cache_resource
def load_model_files():
    loaded_model = joblib.load("fuel_model_compressed.pkl")
    loaded_columns = joblib.load("model_columns.pkl")
    return loaded_model, loaded_columns


try:
    model, model_columns = load_model_files()

except FileNotFoundError:
    st.error(
        "The model files could not be found. Make sure "
        "`fuel_model_compressed.pkl` and `model_columns.pkl` are in the "
        "same folder as `app.py`."
    )
    st.stop()

except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.stop()

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown(
    """
    <div class="header-card">
        <h1>⛽ SA Fuel Cost Predictor</h1>
        <p>
            Estimate the fuel cost of travelling between major
            South African cities.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# CITY LIST
# -------------------------------------------------
cities = [
    "Bloemfontein",
    "Cape Town",
    "Durban",
    "East London",
    "Gqeberha",
    "Johannesburg",
    "Kimberley",
    "Nelspruit",
    "Polokwane",
    "Pretoria"
]

# -------------------------------------------------
# TRIP DETAILS
# -------------------------------------------------
st.markdown(
    '<div class="section-heading">📍 Trip details</div>',
    unsafe_allow_html=True
)

trip_col1, trip_col2 = st.columns(2)

with trip_col1:
    start_city = st.selectbox(
        "Starting city",
        cities,
        index=2
    )

    distance = st.number_input(
        "Distance (km)",
        min_value=1.0,
        max_value=3000.0,
        value=570.0,
        step=10.0
    )

    traffic_level = st.selectbox(
        "Traffic level",
        ["Low", "Medium", "High"],
        index=1
    )

with trip_col2:
    destination_city = st.selectbox(
        "Destination city",
        cities,
        index=5
    )

    average_speed = st.number_input(
        "Average speed (km/h)",
        min_value=1.0,
        max_value=200.0,
        value=80.0,
        step=5.0
    )

    weather = st.selectbox(
        "Weather condition",
        ["Cloudy", "Rainy", "Sunny", "Windy"],
        index=2
    )

st.divider()

# -------------------------------------------------
# VEHICLE AND FUEL DETAILS
# -------------------------------------------------
st.markdown(
    '<div class="section-heading">🚗 Vehicle and fuel details</div>',
    unsafe_allow_html=True
)

vehicle_col1, vehicle_col2 = st.columns(2)

with vehicle_col1:
    engine_size = st.number_input(
        "Engine size (litres)",
        min_value=0.5,
        max_value=8.0,
        value=1.0,
        step=0.1
    )

    fuel_efficiency = st.number_input(
        "Fuel efficiency (litres per 100 km)",
        min_value=1.0,
        max_value=40.0,
        value=5.5,
        step=0.1
    )

with vehicle_col2:
    vehicle_weight = st.number_input(
        "Vehicle weight (kg)",
        min_value=500.0,
        max_value=5000.0,
        value=1100.0,
        step=50.0
    )

    fuel_price = st.number_input(
        "Fuel price (R per litre)",
        min_value=1.0,
        max_value=100.0,
        value=26.05,
        step=0.05
    )

st.markdown("<br>", unsafe_allow_html=True)

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
if st.button("Calculate Estimated Fuel Cost"):

    if start_city == destination_city:
        st.warning(
            "⚠️ Please select two different cities."
        )

    else:
        input_data = pd.DataFrame(
            0,
            index=[0],
            columns=model_columns,
            dtype=float
        )

        # Numerical features
        input_data.loc[0, "Distance_km"] = distance
        input_data.loc[0, "Avg_Speed_kmh"] = average_speed
        input_data.loc[0, "Engine_Size_L"] = engine_size
        input_data.loc[0, "Vehicle_Weight_kg"] = vehicle_weight

        input_data.loc[
            0,
            "Fuel_Efficiency_L_per_100km"
        ] = fuel_efficiency

        input_data.loc[
            0,
            "Fuel_Price_R_per_L"
        ] = fuel_price

        # Starting city encoding
        start_column = (
            f"Start_City_{start_city.lower()}"
        )

        if start_column in model_columns:
            input_data.loc[0, start_column] = 1

        # Destination city encoding
        destination_column = (
            f"Destination_City_{destination_city.lower()}"
        )

        if destination_column in model_columns:
            input_data.loc[0, destination_column] = 1

        # Traffic encoding
        traffic_column = (
            f"Traffic_Level_{traffic_level.lower()}"
        )

        if traffic_column in model_columns:
            input_data.loc[0, traffic_column] = 1

        # Weather encoding
        weather_column = (
            f"Weather_{weather.lower()}"
        )

        if weather_column in model_columns:
            input_data.loc[0, weather_column] = 1
        try:
            prediction = model.predict(input_data)[0]

            st.markdown(
                f"""
                <div class="result-card">
                    <h3>Total Fuel Cost</h3>
                    <h1><b>R{prediction:,.2f}</b></h1>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Built with Streamlit and a Random Forest regression model
        <br>
        Fuel Cost Prediction Project • South Africa
    </div>
    """,
    unsafe_allow_html=True
)

        
