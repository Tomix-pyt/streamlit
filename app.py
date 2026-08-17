import streamlit as st
from ann_model import MATLABANN

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Structural ANN Predictor",
    page_icon="🏛️",
    layout="wide"
)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    return MATLABANN(model_path="ann_model_export.mat")

model = load_model()

# ============================================================
# HEADER
# ============================================================
st.title("🏛️ Structural Response ANN")
st.caption("Interface for predicting structural responses using a trained artificial neural network.")

# ============================================================
# INPUTS
# ============================================================
with st.form(key="prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Structural Parameters")
        struct_type = st.selectbox(
            "Structure type",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "2-Span Cont. Beam",
                2: "3-Span Cont. Beam",
                3: "Portal Frame",
                4: "Multi-bay Frame"
            }[x],
            help="Type of structural system"
        )
        span_m = st.number_input(
            "Span length (m)",
            min_value=4.0,
            max_value=8.0,
            value=6.0,
            step=0.1,
            help="Typical span length"
        )
        num_spans = st.selectbox(
            "Number of spans",
            [2, 3],
            help="Total number of spans in the continuous beam"
        )
        settlement_mm = st.number_input(
            "Settlement magnitude (mm)",
            min_value=0.0,
            max_value=50.0,
            value=10.0,
            step=1.0,
            help="Maximum support settlement"
        )
        settlement_location = st.selectbox(
            "Settlement location",
            [0, 1, 2, 3, 4],
            format_func=lambda x: {
                0: "None",
                1: "End Support A",
                2: "Interior Support B",
                3: "Interior Supports B & C",
                4: "Multiple Supports"
            }[x],
            help="Which support(s) settle"
        )
        settlement_type = st.selectbox(
            "Settlement type",
            [0, 1, 2],
            format_func=lambda x: {
                0: "None",
                1: "Uniform",
                2: "Differential"
            }[x],
            help="Pattern of settlement"
        )

    with col2:
        st.subheader("Environment & Loading")
        temperature_c = st.number_input(
            "Temperature (°C)",
            min_value=25.0,
            max_value=55.0,
            value=35.0,
            step=1.0,
            help="Ambient temperature"
        )
        temp_load_type = st.selectbox(
            "Temperature load type",
            [1, 2],
            format_func=lambda x: {
                1: "Uniform",
                2: "Differential"
            }[x],
            help="Thermal loading pattern"
        )
        soil_type = st.selectbox(
            "Soil type",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Clay (Expansive)",
                2: "Sandy Clay",
                3: "Laterite",
                4: "Dense Sand"
            }[x],
            help="Soil classification"
        )
        subgrade_mod = st.selectbox(
            "Subgrade modulus (kN/m³)",
            [12000, 18000, 30000, 50000, 78125],
            help="Modulus of subgrade reaction"
        )
        load_combo = st.selectbox(
            "Load combination",
            [1, 2, 3],
            format_func=lambda x: {
                1: "1.35DL+1.5LL+T+S",
                2: "EC2_ULS_COMPLETE",
                3: "1.0DL+1.0LL+T+S"
            }[x],
            help="Design load combination"
        )

    # Submit button
    submitted = st.form_submit_button("Predict", type="primary")

# ============================================================
# PREDICTION & RESULTS
# ============================================================
if submitted:
    # Prepare input vector (exactly 11 features)
    x = [
        struct_type,
        span_m,
        num_spans,
        settlement_mm,
        settlement_location,
        settlement_type,
        temperature_c,
        temp_load_type,
        soil_type,
        subgrade_mod,
        load_combo
    ]

    try:
        r = model.predict_dict(x)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    # ---------- Custom CSS for results cards ----------
    st.markdown("""
    <style>
    .results-section {
        background: linear-gradient(135deg, #0b1f33 0%, #123b5d 55%, #176b87 100%);
        padding: 2rem;
        border-radius: 22px;
        margin-top: 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 15px 35px rgba(11, 31, 51, 0.18);
    }
    .results-title {
        color: white;
        font-size: 1.7rem;
        font-weight: 800;
        margin-bottom: 0.25rem;
    }
    .results-subtitle {
        color: rgba(255,255,255,0.72);
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
    }
    .metric-box {
        background: rgba(255,255,255,0.97);
        border-radius: 15px;
        padding: 1.2rem;
        min-height: 115px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.12);
        text-align: center;
    }
    .metric-label {
        color: #667085;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        color: #0b1f33;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: 0.45rem;
    }
    .metric-unit {
        color: #98a2b3;
        font-size: 0.75rem;
        margin-top: 0.15rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # ---------- Results Header ----------
    st.markdown("""
    <div class="results-section">
        <div class="results-title"> Prediction Results</div>
        <div class="results-subtitle">
           Structural responses predicted by the trained ANN model based on the provided inputs.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------- Metrics Grid ----------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Max BM — Midspan</div>
            <div class="metric-value">{r['BM_midspan_kNm']:.2f}</div>
            <div class="metric-unit">kN·m</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Max BM — Support</div>
            <div class="metric-value">{r['BM_support_kNm']:.2f}</div>
            <div class="metric-unit">kN·m</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Max Shear Force</div>
            <div class="metric-value">{r['Shear_kN']:.2f}</div>
            <div class="metric-unit">kN</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)  # spacing

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Max Deflection — Midspan</div>
            <div class="metric-value">{r['Deflection_mm']:.3f}</div>
            <div class="metric-unit">mm</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Axial Stress</div>
            <div class="metric-value">{r['AxialStress_MPa']:.4f}</div>
            <div class="metric-unit">MPa</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Shear Stress</div>
            <div class="metric-value">{r['ShearStress_MPa']:.4f}</div>
            <div class="metric-unit">MPa</div>
        </div>
        """, unsafe_allow_html=True)