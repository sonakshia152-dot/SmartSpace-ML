#SmartSpace – Intelligent Room Occupancy Estimation and Energy Management Using Machine Learning
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="SmartSpace",
    page_icon="🏠",
    layout="wide"
)

# Loading trained model and dataset
model = joblib.load("smartspace_model.pkl")
feature_names = joblib.load("feature_names.pkl")
df = pd.read_csv("Occupancy_Estimation.csv")

# Loading evaluation results
results = pd.read_csv("model_results.csv")
time_results = pd.read_csv("chronological_results.csv")

# Sidebar navigation
st.sidebar.title("🏠 SmartSpace")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Occupancy Prediction",
        "Data Analysis",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Project")
st.sidebar.caption("Smart Energy Management System")

# Main heading
st.title("🏠 SmartSpace")
st.caption(
    "Intelligent Room Occupancy Estimation and Energy Management"
)
st.divider()


# PAGE 1: HOME

if page == "Home":

    st.header("Welcome to SmartSpace")

    st.write(
        "SmartSpace uses machine learning and environmental "
        "sensor data to estimate room occupancy and support "
        "intelligent energy management."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dataset Records", f"{len(df):,}")
    col2.metric("Sensor Features", len(feature_names))
    col3.metric("Occupancy Classes", 4)
    col4.metric("Stratified Test Accuracy", "99.61%")

    st.divider()

    st.subheader("System Overview")

    st.write("**Selected Model:** Tuned Decision Tree")
    st.write("**Chronological Accuracy:** 95.06%")
    st.write("**Occupancy Range:** 0 to 3 people")

    st.subheader("How SmartSpace Works")

    st.info(
        "Sensor Data → Machine Learning Model → "
        "Occupancy Prediction → Energy Recommendations"
    )

    st.subheader("Environmental Sensors")

    a, b, c, d, e = st.columns(5)

    a.info("🌡️ Temperature")
    b.info("💡 Light")
    c.info("🔊 Sound")
    d.info("🌿 CO2")
    e.info("🚶 Motion")

    st.success("Machine Learning model loaded successfully!")

    st.caption(
        "Academic prototype using recorded sensor data. "
        "Energy recommendations are simulated."
    )


# PAGE 2: OCCUPANCY PREDICTION

elif page == "Occupancy Prediction":

    st.header("Room Occupancy Prediction")

    st.write(
        "Use recorded sensor readings or manually enter "
        "sensor values to estimate room occupancy."
    )

    mode = st.radio(
        "Select Input Method",
        ["Dataset Sample", "Manual Input"]
    )

    if mode == "Dataset Sample":

        occupancy = st.selectbox(
            "Select a sample occupancy scenario",
            [0, 1, 2, 3]
        )

        sample = df[
            df["Room_Occupancy_Count"] == occupancy
        ].iloc[0]

        st.caption(
            "Sensor values are loaded from a recorded dataset sample."
        )

    else:

        sample = df.iloc[0]

    st.subheader("Environmental Sensor Readings")

    inputs = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        column = col1 if i % 2 == 0 else col2

        with column:

            if feature in ["S6_PIR", "S7_PIR"]:

                inputs[feature] = st.selectbox(
                    feature,
                    [0, 1],
                    index=int(sample[feature]),
                    key=f"{mode}_{sample.name}_{feature}"
                )

            else:

                inputs[feature] = st.number_input(
                    feature,
                    value=float(sample[feature]),
                    format="%.4f",
                    key=f"{mode}_{sample.name}_{feature}"
                )

    if st.button("Predict Occupancy", type="primary"):

        input_data = pd.DataFrame(
            [inputs],
            columns=feature_names
        )

        prediction = int(model.predict(input_data)[0])

        st.divider()
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric("Predicted Occupancy", prediction)

        if prediction == 0:

            col2.metric("Room Status", "Unoccupied")

            st.warning("The room is predicted to be empty.")

            st.subheader("Energy Recommendations")

            st.write("💡 Switch off unnecessary lights.")
            st.write("🔌 Turn off unused electrical appliances.")
            st.write("❄️ Consider reducing unnecessary cooling.")

        else:

            col2.metric("Room Status", "Occupied")

            st.success(
                f"The room is predicted to contain "
                f"{prediction} person(s)."
            )

            st.subheader("Energy Recommendations")

            st.write("💡 Use lighting according to requirements.")
            st.write("🌡️ Maintain comfortable room temperature.")
            st.write("🌿 Maintain adequate ventilation.")

        st.caption(
            "These are simulated recommendations. "
            "Actual energy savings have not been measured. "
            "Maintain safe ventilation regardless of prediction."
        )

    st.caption(
        "Dataset samples were used during final model training "
        "and are intended for demonstration only."
    )


# PAGE 3: DATA ANALYSIS

elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Room Occupancy Distribution")

    occupancy_counts = df[
        "Room_Occupancy_Count"
    ].value_counts().sort_index()

    st.bar_chart(occupancy_counts)

    st.subheader("Sensor Analysis")

    selected_feature = st.selectbox(
        "Select Sensor Feature",
        feature_names
    )

    st.write("Average sensor reading for each occupancy class")

    sensor_average = df.groupby(
        "Room_Occupancy_Count"
    )[selected_feature].mean()

    st.bar_chart(sensor_average)

    st.subheader("Sensor Correlation with Occupancy")

    correlation = df[
        feature_names + ["Room_Occupancy_Count"]
    ].corr()["Room_Occupancy_Count"]

    correlation = correlation.drop(
        "Room_Occupancy_Count"
    ).sort_values(ascending=False)

    st.bar_chart(correlation)

    st.subheader("Statistical Summary")

    st.dataframe(
        df[feature_names].describe(),
        use_container_width=True
    )


# PAGE 4: MODEL PERFORMANCE

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected Model", "Decision Tree")
    col2.metric("Stratified Accuracy", "99.61%")
    col3.metric("Chronological Accuracy", "95.06%")

    st.subheader("Model Comparison")

    st.dataframe(
        results.round(4),
        use_container_width=True
    )

    st.subheader("Accuracy Comparison")

    st.bar_chart(
        results.set_index("Model")["Accuracy"] * 100
    )

    st.subheader("F1-Score Comparison")

    st.bar_chart(
        results.set_index("Model")["F1 Score"] * 100
    )

    st.subheader("Chronological Validation")

    st.dataframe(
        time_results.round(4),
        use_container_width=True
    )

    st.bar_chart(
        time_results.set_index("Model")[
            ["Accuracy", "Macro F1"]
        ] * 100
    )

    st.subheader("Final Model Selection")

    st.success("Selected Model: Tuned Decision Tree")

    st.write(
        "The Tuned Decision Tree was selected because it "
        "achieved the highest chronological macro F1-score "
        "among the three evaluated models."
    )

    st.write("**Maximum Depth:** 8")
    st.write("**Minimum Samples Split:** 5")
    st.write("**Minimum Samples Leaf:** 1")

    st.subheader("Feature Importance")

    importance = pd.Series(
        model.feature_importances_,
        index=feature_names
    ).sort_values(ascending=False)

    st.bar_chart(importance)

    st.caption(
        "Chronological macro F1 was calculated using classes "
        "0, 2 and 3 because class 1 was absent from that test set. "
        "Evaluation scores are from earlier experiments, "
        "before the final model was trained on all records."
    )


# PAGE 5: ABOUT PROJECT

elif page == "About Project":

    st.header("About SmartSpace")

    st.subheader("Problem Statement")

    st.write(
        "Electrical appliances are often left running in "
        "unoccupied rooms, resulting in unnecessary energy "
        "consumption. SmartSpace estimates room occupancy "
        "using environmental sensor data to support better "
        "energy management decisions."
    )

    st.subheader("Project Objectives")

    st.write("- Predict the number of people inside a room.")
    st.write("- Analyse environmental sensor readings.")
    st.write("- Compare different machine learning models.")
    st.write("- Provide occupancy-based energy recommendations.")

    st.subheader("Machine Learning Techniques Used")

    st.write("- Logistic Regression")
    st.write("- L1 and L2 Regularization")
    st.write("- Standardization")
    st.write("- K-Means Clustering")
    st.write("- Principal Component Analysis")
    st.write("- Decision Tree")
    st.write("- Random Forest")
    st.write("- Hyperparameter Tuning")

    st.subheader("Technologies Used")

    st.write(
        "Python, Pandas, NumPy, Scikit-learn, "
        "Matplotlib, Seaborn, Joblib and Streamlit."
    )

    st.subheader("Dataset Source")

    st.write("UCI Machine Learning Repository")
    st.write("Room Occupancy Estimation Dataset")

    st.markdown(
        "[View Original Dataset]"
        "(https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation)"
    )

    st.subheader("Project Limitations")

    st.write("- Occupancy prediction is limited to 0–3 people.")
    st.write("- Dataset was collected in a controlled room.")
    st.write("- No physical sensors are connected.")
    st.write("- Actual electricity savings have not been measured.")
    st.write("- Further validation in different rooms is required.")

    st.subheader("Future Scope")

    st.write("- Integration with real-time IoT sensors.")
    st.write("- Automated lighting and cooling control.")
    st.write("- Occupancy prediction for larger spaces.")
    st.write("- Real-time electricity consumption monitoring.")

    st.info("SmartSpace is an academic machine learning prototype.")
