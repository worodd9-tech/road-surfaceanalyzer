
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import hashlib

from scipy.ndimage import gaussian_filter
from io import BytesIO


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Road Surface Analysis & Reliability Engine",
    page_icon="🛣️",
    layout="wide"
)

st.title("🛣️ Road Surface Analysis & Reliability Engine")

st.write(
    """
    An engineering tool for 3D road surface geometry,
    curvature analysis, numerical reliability assessment,
    and multi-criteria surface screening.
    """
)

st.info(
    """
    This application analyzes a measured road surface represented by
    Z = f(X,Y). Its screening indicators are not certified AASHTO
    design checks, vehicle friction calculations, or drainage audits.
    """
)


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def make_sample_template_df():

    """Create a regularly spaced XYZ sample grid in metres."""

    x_vals = np.linspace(0.0, 40.0, 9)
    y_vals = np.linspace(-3.0, 3.0, 5)

    X, Y = np.meshgrid(x_vals, y_vals)

    Z = (
        100.0
        + 0.03 * X
        + 0.015 * (Y ** 2)
        - 0.15 * np.sin(X / 8.0)
    )

    return pd.DataFrame({
        "X": X.ravel(),
        "Y": Y.ravel(),
        "Z": np.round(Z.ravel(), 4)
    })


def gaussian_smooth(data, sigma):

    if sigma <= 0:
        return data.copy()

    return gaussian_filter(
        data,
        sigma=sigma,
        mode="nearest"
    )


def calculate_surface(x, y, Z):

    dx = float(np.mean(np.diff(x)))
    dy = float(np.mean(np.diff(y)))

    if dx <= 0 or dy <= 0:
        raise ValueError(
            "X and Y coordinates must be increasing."
        )

    zy, zx = np.gradient(
        Z,
        dy,
        dx,
        edge_order=2
    )

    zyy, zyx = np.gradient(
        zy,
        dy,
        dx,
        edge_order=2
    )

    zxy, zxx = np.gradient(
        zx,
        dy,
        dx,
        edge_order=2
    )

    zxy = (zxy + zyx) / 2

    p = zx
    q = zy

    r = zxx
    s = zxy
    t = zyy

    W = 1 + p**2 + q**2

    # Gaussian curvature
    K = (r * t - s**2) / W**2

    # Mean curvature
    H = (
        (1 + q**2) * r
        - 2 * p * q * s
        + (1 + p**2) * t
    ) / (2 * W**1.5)

    # Principal curvatures
    discriminant = np.maximum(
        H**2 - K,
        0
    )

    k1 = H + np.sqrt(discriminant)
    k2 = H - np.sqrt(discriminant)

    # Slopes
    longitudinal_grade = p * 100
    cross_slope = q * 100

    slope_magnitude = (
        np.sqrt(p**2 + q**2) * 100
    )

    # Directional normal curvature
    longitudinal_curvature = (
        r / (np.sqrt(W) * (1 + p**2))
    )

    transverse_curvature = (
        t / (np.sqrt(W) * (1 + q**2))
    )

    return {

        "zx": p,
        "zy": q,

        "zxx": r,
        "zyy": t,
        "zxy": s,

        "K": K,
        "H": H,

        "k1": k1,
        "k2": k2,

        "longitudinal_grade": longitudinal_grade,
        "cross_slope": cross_slope,
        "slope_magnitude": slope_magnitude,

        "longitudinal_curvature": longitudinal_curvature,
        "transverse_curvature": transverse_curvature

    }


def curvature_statistics(values):

    values = np.asarray(values)

    values = values[np.isfinite(values)]

    if values.size == 0:

        return {

            "Minimum": np.nan,
            "Maximum": np.nan,
            "Mean": np.nan,
            "Standard Deviation": np.nan

        }

    return {

        "Minimum": np.min(values),
        "Maximum": np.max(values),
        "Mean": np.mean(values),
        "Standard Deviation": np.std(values)

    }


def stability_score(reference, comparison):

    difference = reference - comparison

    rms_difference = np.sqrt(
        np.nanmean(difference**2)
    )

    reference_scale = np.sqrt(
        np.nanmean(reference**2)
    )

    if reference_scale < 1e-12:

        if rms_difference < 1e-12:
            return 100.0, rms_difference

        return 0.0, rms_difference

    relative_difference = (
        rms_difference / reference_scale
    )

    score = 100 / (1 + relative_difference)

    return score, rms_difference


def calculate_surface_screening(
    results,
    max_grade,
    max_cross_slope,
    max_long_curvature,
    max_trans_curvature
):

    criteria = {}

    criteria["Grade_Exceedance"] = (
        np.abs(results["longitudinal_grade"]) > max_grade
        if max_grade > 0
        else np.zeros_like(
            results["longitudinal_grade"],
            dtype=bool
        )
    )

    criteria["Cross_Slope_Exceedance"] = (
        np.abs(results["cross_slope"]) > max_cross_slope
        if max_cross_slope > 0
        else np.zeros_like(
            results["cross_slope"],
            dtype=bool
        )
    )

    criteria["Longitudinal_Curvature_Exceedance"] = (
        np.abs(results["longitudinal_curvature"])
        > max_long_curvature
        if max_long_curvature > 0
        else np.zeros_like(
            results["longitudinal_curvature"],
            dtype=bool
        )
    )

    criteria["Transverse_Curvature_Exceedance"] = (
        np.abs(results["transverse_curvature"])
        > max_trans_curvature
        if max_trans_curvature > 0
        else np.zeros_like(
            results["transverse_curvature"],
            dtype=bool
        )
    )

    active_criteria = sum([
        max_grade > 0,
        max_cross_slope > 0,
        max_long_curvature > 0,
        max_trans_curvature > 0
    ])

    risk_count = np.zeros(
        results["K"].shape,
        dtype=np.uint8
    )

    for mask in criteria.values():

        risk_count += mask.astype(np.uint8)

    if active_criteria > 0:

        risk_score = (
            risk_count.astype(float)
            / active_criteria
            * 100
        )

    else:

        risk_score = np.full(
            results["K"].shape,
            np.nan
        )

    return {

        "criteria": criteria,
        "risk_count": risk_count,
        "risk_score": risk_score,
        "active_criteria": active_criteria

    }


def make_surface_plot(x, y, Z, title):

    X, Y = np.meshgrid(x, y)

    fig = go.Figure(
        data=[
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                colorscale="Viridis",
                colorbar=dict(
                    title="Elevation (m)"
                )
            )
        ]
    )

    fig.update_layout(

        title=title,

        scene=dict(

            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Elevation Z (m)",

            aspectmode="data"

        ),

        height=650

    )

    return fig


def make_heatmap(
    x,
    y,
    values,
    title,
    colorbar_title,
    colorscale="RdYlBu_r",
    highlight_point=None
):

    fig = go.Figure(

        data=go.Heatmap(

            x=x,
            y=y,
            z=values,

            colorscale=colorscale,

            colorbar=dict(
                title=colorbar_title
            )

        )

    )

    if highlight_point is not None:

        hx, hy = highlight_point

        fig.add_trace(

            go.Scatter(

                x=[hx],
                y=[hy],

                mode="markers",

                name="Selected Point",

                marker=dict(

                    size=13,
                    color="#00FFAA",
                    symbol="x-thin",

                    line=dict(
                        color="#111111",
                        width=2.5
                    )

                ),

                hovertemplate=(

                    "Selected Point<br>"
                    "X: %{x:.3f} m<br>"
                    "Y: %{y:.3f} m"
                    "<extra></extra>"

                )

            )

        )

    fig.update_layout(

        title=title,

        xaxis_title="X (m)",
        yaxis_title="Y (m)",

        height=450

    )

    return fig


def make_simulation_signature(
    x,
    y,
    Z,
    noise_level,
    number_of_trials
):

    """
    Identify the exact surface and simulation settings.
    """

    digest = hashlib.sha256()

    digest.update(
        np.asarray(x).tobytes()
    )

    digest.update(
        np.asarray(y).tobytes()
    )

    digest.update(
        np.asarray(Z).tobytes()
    )

    digest.update(
        str(float(noise_level)).encode()
    )

    digest.update(
        str(int(number_of_trials)).encode()
    )

    return digest.hexdigest()


def online_uncertainty_simulation(
    x,
    y,
    Z,
    noise_level,
    number_of_trials,
    seed=42
):

    """
    Calculate simulation standard deviation using Welford's
    online algorithm.

    This avoids storing every simulation result in memory.
    """

    parameters = [

        "K",
        "H",
        "longitudinal_curvature",
        "transverse_curvature"

    ]

    means = {

        parameter: np.zeros_like(
            Z,
            dtype=float
        )

        for parameter in parameters

    }

    M2 = {

        parameter: np.zeros_like(
            Z,
            dtype=float
        )

        for parameter in parameters

    }

    rng = np.random.default_rng(seed)

    with st.spinner(
        "Running elevation uncertainty simulations..."
    ):

        for trial in range(1, number_of_trials + 1):

            noise = rng.normal(

                loc=0,
                scale=noise_level,
                size=Z.shape

            )

            Z_perturbed = Z + noise

            perturbed_results = calculate_surface(
                x,
                y,
                Z_perturbed
            )

            for parameter in parameters:

                values = perturbed_results[parameter]

                delta = values - means[parameter]

                means[parameter] += (
                    delta / trial
                )

                delta2 = values - means[parameter]

                M2[parameter] += (
                    delta * delta2
                )

    uncertainty_maps = {}

    uncertainty_summary = []

    for parameter in parameters:

        standard_deviation_map = np.sqrt(
            M2[parameter] / number_of_trials
        )

        uncertainty_maps[parameter] = (
            standard_deviation_map
        )

        uncertainty_summary.append({

            "Parameter": parameter,

            "Mean Simulation Standard Deviation":
                float(
                    np.mean(standard_deviation_map)
                ),

            "Maximum Simulation Standard Deviation":
                float(
                    np.max(standard_deviation_map)
                )

        })

    uncertainty_df = pd.DataFrame(
        uncertainty_summary
    )

    return {

        "maps": uncertainty_maps,

        "summary": uncertainty_df,

        "parameters": parameters,

        "noise_level": noise_level,

        "number_of_trials": number_of_trials,

        "random_seed": seed

    }


# =========================================================
# 3. SESSION STATE INITIALIZATION
# =========================================================

if "uncertainty_data" not in st.session_state:

    st.session_state.uncertainty_data = None


if "uncertainty_signature" not in st.session_state:

    st.session_state.uncertainty_signature = None


if "point_story_x" not in st.session_state:

    st.session_state.point_story_x = None


if "point_story_y" not in st.session_state:

    st.session_state.point_story_y = None


# =========================================================
# 4. SIDEBAR - SCREENING PARAMETERS
# =========================================================

with st.sidebar:

    st.header("Surface Screening Parameters")

    st.write(
        """
        Enter the maximum acceptable values for your
        selected screening criteria.

        Set a value to zero to disable that criterion.
        """
    )

    max_grade = st.number_input(

        "Maximum longitudinal grade (%)",

        min_value=0.0,
        value=0.0,
        step=0.5

    )

    max_cross_slope = st.number_input(

        "Maximum cross slope (%)",

        min_value=0.0,
        value=0.0,
        step=0.5

    )

    max_long_curvature = st.number_input(

        "Maximum longitudinal curvature (1/m)",

        min_value=0.0,
        value=0.0,
        step=0.001,
        format="%.4f"

    )

    max_trans_curvature = st.number_input(

        "Maximum transverse curvature (1/m)",

        min_value=0.0,
        value=0.0,
        step=0.001,
        format="%.4f"

    )


# =========================================================
# 5. FILE UPLOAD
# =========================================================

st.header("1. Upload Road Surface Data")

uploaded_file = st.file_uploader(

    "Upload a CSV or Excel file",

    type=["csv", "xlsx"]

)


if uploaded_file is None:

    st.info(
        """
        Upload a file containing X, Y and Z coordinates to begin,
        or download the sample CSV template below to test the app.
        """
    )

    template_df = make_sample_template_df()

    st.download_button(

        label="Download Sample CSV Template",

        data=template_df.to_csv(
            index=False
        ).encode("utf-8-sig"),

        file_name="road_surface_template.csv",

        mime="text/csv"

    )

    st.stop()


try:

    if uploaded_file.name.lower().endswith(".csv"):

        df = pd.read_csv(uploaded_file)

    else:

        df = pd.read_excel(uploaded_file)

except Exception as error:

    st.error(
        f"Could not read the file: {error}"
    )

    st.stop()


if df.empty:

    st.error(
        "The uploaded file is empty."
    )

    st.stop()


st.subheader("Original Data Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)


# =========================================================
# 6. COORDINATE CONFIGURATION
# =========================================================

st.header("2. Coordinate Configuration")

columns = list(df.columns)

if len(columns) < 3:

    st.error(
        "The file must contain at least three columns."
    )

    st.stop()


col1, col2, col3 = st.columns(3)


with col1:

    x_column = st.selectbox(
        "X coordinate column",
        columns
    )


with col2:

    y_options = [
        c for c in columns
        if c != x_column
    ]

    y_column = st.selectbox(
        "Y coordinate column",
        y_options
    )


with col3:

    z_options = [
        c for c in columns
        if c not in [x_column, y_column]
    ]

    z_column = st.selectbox(
        "Z elevation column",
        z_options
    )


data = df[
    [x_column, y_column, z_column]
].copy()


for column in [x_column, y_column, z_column]:

    data[column] = pd.to_numeric(

        data[column],

        errors="coerce"

    )


data = data.replace(
    [np.inf, -np.inf],
    np.nan
).dropna()


if len(data) < 9:

    st.error(
        "At least 9 valid XYZ points are required."
    )

    st.stop()


data = (

    data.groupby(
        [x_column, y_column],
        as_index=False
    )[z_column]

    .mean()

)


x_values = np.sort(
    data[x_column].unique()
)

y_values = np.sort(
    data[y_column].unique()
)


if len(x_values) < 3 or len(y_values) < 3:

    st.error(
        "At least 3 unique X and 3 unique Y coordinates are required."
    )

    st.stop()


if len(x_values) * len(y_values) > 250000:

    st.error(
        "The grid exceeds the maximum supported size of 250,000 cells."
    )

    st.stop()


dx_values = np.diff(x_values)
dy_values = np.diff(y_values)

dx = float(np.mean(dx_values))
dy = float(np.mean(dy_values))


if not np.allclose(
    dx_values,
    dx,
    rtol=1e-3,
    atol=1e-8
):

    st.error(
        "X coordinates must form a regularly spaced grid."
    )

    st.stop()


if not np.allclose(
    dy_values,
    dy,
    rtol=1e-3,
    atol=1e-8
):

    st.error(
        "Y coordinates must form a regularly spaced grid."
    )

    st.stop()


grid = data.pivot(

    index=y_column,

    columns=x_column,

    values=z_column

).reindex(

    index=y_values,

    columns=x_values

)


if grid.isna().any().any():

    st.error(
        """
        The XYZ data do not form a complete rectangular grid.
        Missing grid cells were detected.

        Please provide a complete regularly spaced surface grid.
        """
    )

    st.stop()


Z = grid.to_numpy(dtype=float)


if not np.all(np.isfinite(Z)):

    st.error(
        "The elevation grid contains invalid values."
    )

    st.stop()


st.success(
    f"Valid surface grid: {len(x_values)} × {len(y_values)} points."
)

st.write(
    f"""
    **Grid spacing:**

    - ΔX = {dx:.4f} m
    - ΔY = {dy:.4f} m
    """
)


# =========================================================
# 7. POINT SELECTION INITIALIZATION
# =========================================================

# Initialize the point before drawing any heatmaps.
# This ensures the marker and Point Story use the same location.

if (
    st.session_state.point_story_x is None
    or st.session_state.point_story_x not in x_values
):

    st.session_state.point_story_x = float(
        x_values[len(x_values) // 2]
    )


if (
    st.session_state.point_story_y is None
    or st.session_state.point_story_y not in y_values
):

    st.session_state.point_story_y = float(
        y_values[len(y_values) // 2]
    )


highlight_pt = (

    float(st.session_state.point_story_x),

    float(st.session_state.point_story_y)

)


# =========================================================
# 8. ORIGINAL ROAD SURFACE
# =========================================================

st.header("3. Three-Dimensional Road Surface")

st.plotly_chart(

    make_surface_plot(

        x_values,
        y_values,
        Z,

        "Original Road Surface"

    ),

    use_container_width=True

)


m1, m2, m3 = st.columns(3)


m1.metric(
    "Minimum Elevation",
    f"{np.min(Z):.3f} m"
)

m2.metric(
    "Maximum Elevation",
    f"{np.max(Z):.3f} m"
)

m3.metric(
    "Elevation Range",
    f"{np.ptp(Z):.3f} m"
)


# =========================================================
# 9. SURFACE GEOMETRY
# =========================================================

st.header("4. Surface Geometry Calculations")

results = calculate_surface(
    x_values,
    y_values,
    Z
)


geometry_names = {

    "longitudinal_grade":
        "Longitudinal Grade (%)",

    "cross_slope":
        "Cross Slope (%)",

    "slope_magnitude":
        "Total Slope Magnitude (%)",

    "longitudinal_curvature":
        "Longitudinal Directional Curvature (1/m)",

    "transverse_curvature":
        "Transverse Directional Curvature (1/m)",

    "K":
        "Gaussian Curvature (1/m²)",

    "H":
        "Mean Curvature (1/m)",

    "k1":
        "Principal Curvature 1 (1/m)",

    "k2":
        "Principal Curvature 2 (1/m)"

}


for key, title in geometry_names.items():

    st.subheader(title)

    st.plotly_chart(

        make_heatmap(

            x_values,
            y_values,

            results[key],

            title,
            title,

            highlight_point=highlight_pt

        ),

        use_container_width=True

    )


# =========================================================
# 10. COMPOUND SURFACE SCREENING
# =========================================================

st.header("5. Compound Surface Screening")

st.write(
    """
    This module checks whether multiple user-defined geometric
    thresholds are exceeded at the same surface location.

    The score represents the percentage of active criteria
    exceeded at a grid cell. It is not a probability of an accident
    or a certified road safety rating.
    """
)


screening = calculate_surface_screening(

    results,

    max_grade,
    max_cross_slope,
    max_long_curvature,
    max_trans_curvature

)


criteria = screening["criteria"]

risk_count = screening["risk_count"]

risk_score = screening["risk_score"]

active_criteria = screening["active_criteria"]


criterion_names = {

    "Grade_Exceedance":
        "Longitudinal Grade",

    "Cross_Slope_Exceedance":
        "Cross Slope",

    "Longitudinal_Curvature_Exceedance":
        "Longitudinal Curvature",

    "Transverse_Curvature_Exceedance":
        "Transverse Curvature"

}


threshold_values = {

    "Grade_Exceedance": max_grade,

    "Cross_Slope_Exceedance": max_cross_slope,

    "Longitudinal_Curvature_Exceedance":
        max_long_curvature,

    "Transverse_Curvature_Exceedance":
        max_trans_curvature

}


threshold_units = {

    "Grade_Exceedance": "%",

    "Cross_Slope_Exceedance": "%",

    "Longitudinal_Curvature_Exceedance": "1/m",

    "Transverse_Curvature_Exceedance": "1/m"

}


criterion_summary = []


for key, title in criterion_names.items():

    threshold = threshold_values[key]

    enabled = threshold > 0

    criterion_summary.append({

        "Criterion": title,

        "Threshold": threshold,

        "Threshold Unit": threshold_units[key],

        "Status": (
            "Enabled" if enabled else "Disabled"
        ),

        "Exceeded Cells": int(
            np.count_nonzero(criteria[key])
        ),

        "Exceeded Percentage (%)": (

            float(
                np.mean(criteria[key]) * 100
            )

            if enabled

            else np.nan

        )

    })


screening_summary_df = pd.DataFrame(
    criterion_summary
)


if active_criteria == 0:

    st.warning(
        """
        No screening criteria are active.

        Enter one or more thresholds in the sidebar to perform
        the compound surface screening.
        """
    )

else:

    s1, s2, s3 = st.columns(3)

    s1.metric(
        "Active Criteria",
        active_criteria
    )

    s2.metric(
        "Cells with at Least One Exceedance",
        f"{np.count_nonzero(risk_count > 0):,}"
    )

    s3.metric(
        "Maximum Simultaneous Exceedances",
        f"{np.max(risk_count)} / {active_criteria}"
    )

    st.subheader("Compound Screening Map")

    st.plotly_chart(

        make_heatmap(

            x_values,
            y_values,

            risk_score,

            "Compound Surface Screening Score",

            "Exceeded criteria (%)",

            colorscale="Inferno",

            highlight_point=highlight_pt

        ),

        use_container_width=True

    )

    st.subheader("Individual Screening Maps")

    for key, title in criterion_names.items():

        if np.any(criteria[key]):

            st.plotly_chart(

                make_heatmap(

                    x_values,
                    y_values,

                    criteria[key].astype(float),

                    title + " Exceedance",

                    "Flag (0 or 1)",

                    colorscale="Inferno",

                    highlight_point=highlight_pt

                ),

                use_container_width=True

            )


st.subheader("Screening Criteria and Thresholds")

st.dataframe(

    screening_summary_df.round(4),

    use_container_width=True,

    hide_index=True

)


st.caption(
    """
    Threshold = 0 means Disabled.
    A disabled criterion is excluded from the compound score.
    A zero flag does not establish that a location is safe or compliant.
    """
)


# =========================================================
# 11. GEOMETRIC STATISTICS
# =========================================================

st.header("6. Geometric Statistics")

summary = []


for key, title in geometry_names.items():

    stats = curvature_statistics(
        results[key]
    )

    summary.append({

        "Parameter": title,

        **stats

    })


summary_df = pd.DataFrame(summary)


st.dataframe(

    summary_df.round(6),

    use_container_width=True

)


# =========================================================
# 12. RELIABILITY ENGINE
# =========================================================

st.header("7. Road Surface Reliability & Uncertainty Engine")


# ---------------------------------------------------------
# A. MULTI-SCALE STABILITY
# ---------------------------------------------------------

st.subheader("A. Multi-Scale Stability Analysis")

st.write(
    """
    The same measured surface is analyzed using two different
    Gaussian smoothing scales.

    Large differences between the resulting curvature maps
    indicate sensitivity to the selected smoothing scale.
    """
)


scale_col1, scale_col2 = st.columns(2)


with scale_col1:

    sigma_1 = st.number_input(

        "First smoothing scale (grid cells)",

        min_value=0.0,
        max_value=5.0,
        value=1.0,
        step=0.5

    )


with scale_col2:

    sigma_2 = st.number_input(

        "Second smoothing scale (grid cells)",

        min_value=0.0,
        max_value=5.0,
        value=2.0,
        step=0.5

    )


scale_df = pd.DataFrame()


if sigma_1 == sigma_2:

    st.warning(
        "Choose two different smoothing scales to compare results."
    )

else:

    Z_scale_1 = gaussian_smooth(
        Z,
        sigma_1
    )

    Z_scale_2 = gaussian_smooth(
        Z,
        sigma_2
    )

    result_scale_1 = calculate_surface(

        x_values,
        y_values,

        Z_scale_1

    )

    result_scale_2 = calculate_surface(

        x_values,
        y_values,

        Z_scale_2

    )

    scale_comparisons = []

    parameters_to_compare = [

        "K",
        "H",
        "longitudinal_curvature",
        "transverse_curvature"

    ]

    for parameter in parameters_to_compare:

        score, difference = stability_score(

            result_scale_1[parameter],

            result_scale_2[parameter]

        )

        scale_comparisons.append({

            "Parameter": geometry_names[parameter],

            "Stability Score (%)": score,

            "RMS Difference": difference

        })

    scale_df = pd.DataFrame(
        scale_comparisons
    )

    st.dataframe(

        scale_df.round(6),

        use_container_width=True

    )

    st.caption(
        """
        Higher stability means the two selected smoothing scales
        produced more similar results. It does not prove absolute accuracy.
        """
    )


# ---------------------------------------------------------
# B. ELEVATION UNCERTAINTY SIMULATION
# ---------------------------------------------------------

st.subheader("B. Elevation Measurement Uncertainty")

st.write(
    """
    This simulation introduces random errors into the measured
    elevation values.

    It evaluates how much the calculated curvatures change
    under the assumed elevation measurement noise.
    """
)


noise_col1, noise_col2 = st.columns(2)


with noise_col1:

    noise_level = st.number_input(

        "Assumed elevation noise standard deviation (m)",

        min_value=0.0,
        max_value=1.0,
        value=0.005,
        step=0.001,
        format="%.4f"

    )


with noise_col2:

    number_of_trials = st.slider(

        "Number of simulation trials",

        min_value=5,
        max_value=50,
        value=20

    )


current_signature = make_simulation_signature(

    x_values,
    y_values,
    Z,

    noise_level,
    number_of_trials

)


# Invalidate outdated simulation results.
if (

    st.session_state.uncertainty_signature is not None

    and st.session_state.uncertainty_signature
    != current_signature

):

    st.session_state.uncertainty_data = None

    st.session_state.uncertainty_signature = None


if st.button(
    "Run Reliability Test",
    type="primary"
):

    if noise_level <= 0:

        st.warning(
            "Enter a noise standard deviation greater than zero."
        )

    else:

        simulation_result = online_uncertainty_simulation(

            x_values,
            y_values,
            Z,

            noise_level,
            number_of_trials,

            seed=42

        )

        st.session_state.uncertainty_data = (
            simulation_result
        )

        st.session_state.uncertainty_signature = (
            current_signature
        )

        st.success(
            "Elevation uncertainty simulation completed and saved."
        )


# ---------------------------------------------------------
# DISPLAY SAVED SIMULATION RESULTS
# ---------------------------------------------------------

saved_uncertainty = st.session_state.uncertainty_data


if (

    saved_uncertainty is not None

    and st.session_state.uncertainty_signature
    == current_signature

):

    st.subheader("Saved Simulation Results")

    st.caption(
        "These results remain available when you change the selected point."
    )

    st.dataframe(

        saved_uncertainty["summary"].round(8),

        use_container_width=True

    )

    st.subheader("Spatial Uncertainty Maps")

    for parameter in saved_uncertainty["parameters"]:

        st.plotly_chart(

            make_heatmap(

                x_values,
                y_values,

                saved_uncertainty["maps"][parameter],

                "Uncertainty: " + geometry_names[parameter],

                "Simulation standard deviation",

                colorscale="Inferno",

                highlight_point=highlight_pt

            ),

            use_container_width=True

        )

    st.caption(
        """
        The maps show the standard deviation of simulated curvature
        values at each grid cell. They are conditional on the assumed
        elevation noise and the simulation setup.
        """
    )

else:

    st.info(
        "Run the Reliability Test to generate and save uncertainty maps."
    )


# =========================================================
# 13. POINT STORY
# =========================================================

st.header("8. Point-Based Engineering Inspection")

st.write(
    """
    Select a specific road surface location to inspect its
    elevation, slope, curvature and screening results.
    """
)


point_col1, point_col2 = st.columns(2)


with point_col1:

    selected_x = st.selectbox(

        "Select X coordinate (m)",

        x_values,

        key="point_story_x"

    )


with point_col2:

    selected_y = st.selectbox(

        "Select Y coordinate (m)",

        y_values,

        key="point_story_y"

    )


ix = int(
    np.argmin(
        np.abs(x_values - selected_x)
    )
)

iy = int(
    np.argmin(
        np.abs(y_values - selected_y)
    )
)


# The selected point used in every map.
highlight_pt = (

    float(x_values[ix]),

    float(y_values[iy])

)


point_results = {

    "X (m)": x_values[ix],

    "Y (m)": y_values[iy],

    "Elevation Z (m)": Z[iy, ix]

}


for key, title in geometry_names.items():

    point_results[title] = results[key][iy, ix]


if active_criteria > 0:

    point_results["Compound Screening Score (%)"] = (
        risk_score[iy, ix]
    )

    point_results["Number of Exceedances"] = (
        int(risk_count[iy, ix])
    )


point_df = pd.DataFrame(

    list(point_results.items()),

    columns=["Parameter", "Value"]

)


st.subheader("Selected Point Results")

st.dataframe(

    point_df.round(6),

    use_container_width=True,

    hide_index=True

)


# ---------------------------------------------------------
# POINT UNCERTAINTY RESULTS
# ---------------------------------------------------------

st.subheader("Uncertainty at Selected Point")

saved_uncertainty = st.session_state.uncertainty_data

uncertainty_point_rows = []


if (

    saved_uncertainty is not None

    and st.session_state.uncertainty_signature
    == current_signature

):

    st.write(
        f"""
        **Assumed elevation noise standard deviation:**
        ±{saved_uncertainty['noise_level']:.6f} m

        **Number of simulation trials:**
        {saved_uncertainty['number_of_trials']}
        """
    )

    for parameter in saved_uncertainty["parameters"]:

        base_value = float(
            results[parameter][iy, ix]
        )

        sigma_value = float(
            saved_uncertainty["maps"][parameter][iy, ix]
        )

        uncertainty_point_rows.append({

            "Parameter": geometry_names[parameter],

            "Calculated Value": base_value,

            "Simulation Standard Deviation (σ)": sigma_value,

            "Lower Value (Value - σ)": (
                base_value - sigma_value
            ),

            "Upper Value (Value + σ)": (
                base_value + sigma_value
            )

        })


    uncertainty_point_df = pd.DataFrame(
        uncertainty_point_rows
    )

    st.dataframe(

        uncertainty_point_df.round(8),

        use_container_width=True,

        hide_index=True

    )

    st.caption(
        """
        Value ± σ is a one-standard-deviation descriptive interval
        around the calculated value. It is not automatically a
        confidence interval or a guaranteed measurement range.
        """
    )

else:

    st.info(
        """
        No current uncertainty simulation is available.
        Run the Reliability Test above to inspect uncertainty at this point.
        """
    )


# ---------------------------------------------------------
# POINT INTERPRETATION
# ---------------------------------------------------------

point_grade = float(
    results["longitudinal_grade"][iy, ix]
)

point_cross = float(
    results["cross_slope"][iy, ix]
)


if point_grade > 0:

    grade_description = (
        "The surface rises in the positive X direction."
    )

elif point_grade < 0:

    grade_description = (
        "The surface falls in the positive X direction."
    )

else:

    grade_description = (
        "The longitudinal grade is approximately zero."
    )


if point_cross > 0:

    cross_description = (
        "The surface rises in the positive Y direction."
    )

elif point_cross < 0:

    cross_description = (
        "The surface falls in the positive Y direction."
    )

else:

    cross_description = (
        "The cross slope is approximately zero."
    )


point_flags = []


for key, title in {

    "Grade_Exceedance": "Longitudinal grade",

    "Cross_Slope_Exceedance": "Cross slope",

    "Longitudinal_Curvature_Exceedance":
        "Longitudinal curvature",

    "Transverse_Curvature_Exceedance":
        "Transverse curvature"

}.items():

    if criteria[key][iy, ix]:

        point_flags.append(title)


if active_criteria == 0:

    screening_story = (
        "Screening has not been performed because no criteria are active."
    )

elif point_flags:

    screening_story = (
        "Exceeded criteria: " + ", ".join(point_flags)
    )

else:

    screening_story = (
        "No active screening thresholds were exceeded at this point."
    )


point_story_text = (

    f"Point Story ({x_values[ix]:.3f} m, "
    f"{y_values[iy]:.3f} m)\n\n"

    f"- Elevation: {Z[iy, ix]:.3f} m\n"

    f"- Longitudinal behaviour: {grade_description}\n"

    f"- Transverse behaviour: {cross_description}\n"

    f"- {screening_story}"

)


st.info(point_story_text)


# =========================================================
# 14. EXPORT RESULTS
# =========================================================

st.header("9. Export Engineering Results")


X_grid, Y_grid = np.meshgrid(
    x_values,
    y_values
)


output_data = {

    "X_m": X_grid.ravel(),

    "Y_m": Y_grid.ravel(),

    "Z_m": Z.ravel(),

    "Longitudinal_Grade_percent":
        results["longitudinal_grade"].ravel(),

    "Cross_Slope_percent":
        results["cross_slope"].ravel(),

    "Total_Slope_percent":
        results["slope_magnitude"].ravel(),

    "Longitudinal_Curvature_1_per_m":
        results["longitudinal_curvature"].ravel(),

    "Transverse_Curvature_1_per_m":
        results["transverse_curvature"].ravel(),

    "Gaussian_Curvature_1_per_m2":
        results["K"].ravel(),

    "Mean_Curvature_1_per_m":
        results["H"].ravel(),

    "Principal_Curvature_1_1_per_m":
        results["k1"].ravel(),

    "Principal_Curvature_2_1_per_m":
        results["k2"].ravel()

}


for key in criteria:

    output_data[key] = (
        criteria[key].astype(int).ravel()
    )


output_data["Compound_Risk_Count"] = (
    risk_count.ravel()
)

output_data["Compound_Screening_Score_percent"] = (
    risk_score.ravel()
)


# Include uncertainty maps in the full grid export.
if (

    saved_uncertainty is not None

    and st.session_state.uncertainty_signature
    == current_signature

):

    for parameter in saved_uncertainty["parameters"]:

        output_column = (
            "Uncertainty_SD_" + parameter
        )

        output_data[output_column] = (
            saved_uncertainty["maps"][parameter].ravel()
        )


output = pd.DataFrame(output_data)


# ---------------------------------------------------------
# CSV EXPORT
# ---------------------------------------------------------

csv_data = output.to_csv(
    index=False
).encode("utf-8-sig")


st.download_button(

    label="Download Surface Analysis CSV",

    data=csv_data,

    file_name="road_surface_analysis.csv",

    mime="text/csv"

)


# ---------------------------------------------------------
# EXCEL EXPORT
# ---------------------------------------------------------

excel_buffer = BytesIO()


with pd.ExcelWriter(

    excel_buffer,

    engine="openpyxl"

) as writer:

    # Surface results
    output.to_excel(

        writer,

        sheet_name="Surface Results",

        index=False

    )

    # Geometry summary
    summary_df.to_excel(

        writer,

        sheet_name="Geometry Summary",

        index=False

    )

    # Scale stability
    if not scale_df.empty:

        scale_df.to_excel(

            writer,

            sheet_name="Scale Stability",

            index=False

        )

    # Screening thresholds and status
    screening_summary_df.to_excel(

        writer,

        sheet_name="Surface Screening",

        index=False

    )

    # Selected point inspection
    point_df.to_excel(

        writer,

        sheet_name="Point Inspection",

        index=False

    )

    # Point uncertainty
    if uncertainty_point_rows:

        uncertainty_point_df.to_excel(

            writer,

            sheet_name="Point Uncertainty",

            index=False

        )

    # Uncertainty summary and simulation settings
    if (

        saved_uncertainty is not None

        and st.session_state.uncertainty_signature
        == current_signature

    ):

        saved_uncertainty["summary"].to_excel(

            writer,

            sheet_name="Uncertainty Summary",

            index=False

        )

        simulation_info_df = pd.DataFrame({

            "Setting": [

                "Assumed Elevation Noise Standard Deviation",

                "Number of Simulation Trials",

                "Random Seed"

            ],

            "Value": [

                saved_uncertainty["noise_level"],

                saved_uncertainty["number_of_trials"],

                saved_uncertainty["random_seed"]

            ],

            "Unit": [

                "m",

                "trials",

                "dimensionless"

            ]

        })

        simulation_info_df.to_excel(

            writer,

            sheet_name="Simulation Settings",

            index=False

        )


st.download_button(

    label="Download Engineering Excel Report",

    data=excel_buffer.getvalue(),

    file_name="road_surface_engineering_report.xlsx",

    mime=(
        "application/vnd.openxmlformats-officedocument."
        "spreadsheetml.sheet"
    )

)


# =========================================================
# 15. ENGINEERING INTERPRETATION
# =========================================================

st.header("10. Engineering Interpretation")


st.markdown(
    """
    ### Main capabilities

    - 3D road surface visualization.
    - Longitudinal and transverse slope analysis.
    - Gaussian and Mean curvature.
    - Principal surface curvatures.
    - Directional normal curvature.
    - Multi-criteria geometric screening.
    - Multi-scale numerical stability analysis.
    - Elevation measurement noise simulation.
    - Online uncertainty calculation.
    - Saved spatial uncertainty maps.
    - Point-based engineering inspection.
    - Point-level uncertainty reporting.
    - CSV and multi-sheet Excel export.

    ### Engineering limitations

    - Input data must form a complete, regularly spaced XYZ grid.
    - X, Y and Z must all use metres.
    - The longitudinal direction is assumed to be the positive X direction.
    - The transverse direction is assumed to be the positive Y direction.
    - Screening thresholds are user-defined and are not automatically AASHTO limits.
    - Numerical stability does not prove measurement accuracy.
    - Simulated elevation noise is an assumed condition, not a measured instrument error.
    - Surface curvature is not equivalent to horizontal alignment curvature.
    - The application does not independently calculate vehicle friction demand.
    - The application does not certify drainage performance or road safety compliance.
    """
)


st.success(
    "Road Surface Analysis completed."
)


# =========================================================
# 16. FOOTER
# =========================================================

st.caption(
    "© 2027 worodd9-tech. All Rights Reserved. | Prototype"
)
