
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# ROAD SURFACE CURVATURE ANALYZER
# Preliminary engineering analysis prototype
# ============================================================

st.set_page_config(
    page_title="Road Surface Curvature Analyzer",
    page_icon="🛣️",
    layout="wide",
)

MAX_FILE_MB = 20
MAX_ROWS = 100_000
MAX_GRID_CELLS = 250_000


# ============================================================
# 1. PAGE HEADER
# ============================================================

st.title("Road Surface Curvature Analyzer")

st.caption(
    "Interactive 3D road surface visualization "
    "and preliminary geometric analysis"
)

st.warning(
    "ENGINEERING NOTICE: This application is a research prototype. "
    "Its outputs are numerical estimates and are not a certified road "
    "safety assessment, design approval, or substitute for engineering review."
)


# ============================================================
# 2. SAMPLE DATA
# ============================================================

def make_sample_data():

    x = np.linspace(0.0, 100.0, 41)
    y = np.linspace(0.0, 12.0, 13)

    X, Y = np.meshgrid(x, y)

    Z = (
        1.5 * np.sin(X / 18.0)
        + 0.018 * (Y - 6.0) ** 2
    )

    return pd.DataFrame({
        "X": X.ravel(),
        "Y": Y.ravel(),
        "Z": Z.ravel(),
    })


# ============================================================
# 3. FILE READING
# ============================================================

def read_uploaded_file(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):

        raw = uploaded_file.getvalue()

        last_error = None

        for encoding in (
            "utf-8-sig",
            "utf-8",
            "cp1256",
            "latin1",
        ):

            try:
                return pd.read_csv(
                    io.BytesIO(raw),
                    encoding=encoding,
                )

            except UnicodeDecodeError as exc:
                last_error = exc

        raise ValueError(
            f"Could not decode CSV file: {last_error}"
        )

    if filename.endswith(".xlsx"):

        return pd.read_excel(
            uploaded_file,
            engine="openpyxl",
        )

    raise ValueError(
        "Please upload a CSV or XLSX file."
    )


# ============================================================
# 4. DATA VALIDATION AND GRID PREPARATION
# ============================================================

def prepare_grid(data):

    if data.empty:
        raise ValueError("The uploaded file is empty.")

    if len(data) > MAX_ROWS:
        raise ValueError(
            f"File contains more than {MAX_ROWS:,} rows."
        )

    normalized = {
        str(c).strip().lower(): c
        for c in data.columns
    }

    missing = [
        name
        for name in ("x", "y", "z")
        if name not in normalized
    ]

    if missing:
        raise ValueError(
            "Required columns are X, Y, Z. Missing: "
            + ", ".join(missing).upper()
        )

    df = data[
        [
            normalized["x"],
            normalized["y"],
            normalized["z"],
        ]
    ].copy()

    df.columns = ["X", "Y", "Z"]

    for col in ("X", "Y", "Z"):

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    original_count = len(df)

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    removed_rows = original_count - len(df)

    if len(df) < 9:
        raise ValueError(
            "At least 9 valid XYZ points are required."
        )

    x_values = np.sort(df["X"].unique())
    y_values = np.sort(df["Y"].unique())

    if len(x_values) < 3 or len(y_values) < 3:
        raise ValueError(
            "At least 3 unique X and 3 unique Y values are required."
        )

    grid_cells = len(x_values) * len(y_values)

    if grid_cells > MAX_GRID_CELLS:
        raise ValueError(
            f"Grid is too large: {grid_cells:,} cells. "
            f"Maximum allowed: {MAX_GRID_CELLS:,}."
        )

    duplicate_rows = int(
        df.duplicated(
            subset=["X", "Y"]
        ).sum()
    )

    table = df.pivot_table(
        index="Y",
        columns="X",
        values="Z",
        aggfunc="mean",
    ).sort_index().sort_index(axis=1)

    if table.isna().any().any():

        missing_cells = int(
            table.isna().sum().sum()
        )

        raise ValueError(
            f"The rectangular grid has {missing_cells} missing cells. "
            "Missing elevations are not automatically interpolated."
        )

    x = table.columns.to_numpy(dtype=float)
    y = table.index.to_numpy(dtype=float)
    z = table.to_numpy(dtype=float)

    if not (
        np.all(np.diff(x) > 0)
        and np.all(np.diff(y) > 0)
    ):
        raise ValueError(
            "X and Y must be strictly increasing."
        )

    if not np.isfinite(z).all():
        raise ValueError(
            "Invalid elevation values were found."
        )

    return x, y, z, {
        "valid_rows": len(df),
        "removed_rows": removed_rows,
        "duplicate_rows": duplicate_rows,
        "grid_rows": len(y),
        "grid_columns": len(x),
        "grid_cells": grid_cells,
    }


# ============================================================
# 5. ENGINEERING CALCULATIONS
# ============================================================

def calculate_surface(x, y, z):

    if z.shape != (len(y), len(x)):
        raise ValueError(
            "Surface dimensions do not match coordinate dimensions."
        )

    if len(x) < 3 or len(y) < 3:
        raise ValueError(
            "At least 3 rows and 3 columns are needed."
        )

    if not (
        np.all(np.diff(x) > 0)
        and np.all(np.diff(y) > 0)
    ):
        raise ValueError(
            "Coordinate arrays must be strictly increasing."
        )

    # First derivatives
    z_y, z_x = np.gradient(
        z,
        y,
        x,
        edge_order=2,
    )

    # Second derivatives
    z_yy = np.gradient(
        z_y,
        y,
        axis=0,
        edge_order=2,
    )

    z_xx = np.gradient(
        z_x,
        x,
        axis=1,
        edge_order=2,
    )

    # Mixed derivative, averaged from both calculation paths
    z_xy_a = np.gradient(
        z_x,
        y,
        axis=0,
        edge_order=2,
    )

    z_xy_b = np.gradient(
        z_y,
        x,
        axis=1,
        edge_order=2,
    )

    z_xy = 0.5 * (z_xy_a + z_xy_b)

    # First fundamental expression denominator
    denominator = (
        1.0
        + z_x**2
        + z_y**2
    )

    # Gaussian curvature
    gaussian_k = (
        z_xx * z_yy - z_xy**2
    ) / denominator**2

    # Mean curvature
    mean_h = (
        (1.0 + z_y**2) * z_xx
        - 2.0 * z_x * z_y * z_xy
        + (1.0 + z_x**2) * z_yy
    ) / (2.0 * denominator**1.5)

    # Principal curvatures
    discriminant_raw = mean_h**2 - gaussian_k

    negative_count = int(
        np.count_nonzero(discriminant_raw < -1e-10)
    )

    discriminant = np.maximum(
        discriminant_raw,
        0.0,
    )

    principal_1 = (
        mean_h + np.sqrt(discriminant)
    )

    principal_2 = (
        mean_h - np.sqrt(discriminant)
    )

    # Total gradient magnitude expressed as percentage
    slope_percent = (
        np.sqrt(z_x**2 + z_y**2) * 100.0
    )

    results = {
        "Gaussian Curvature (K)": gaussian_k,
        "Mean Curvature (H)": mean_h,
        "Principal Curvature k1": principal_1,
        "Principal Curvature k2": principal_2,
        "Slope Magnitude (%)": slope_percent,
    }

    for name, arr in results.items():

        if not np.isfinite(arr).all():
            raise ValueError(
                f"Non-finite results found in {name}."
            )

    return results, negative_count


# ============================================================
# 6. MATHEMATICAL VALIDATION TESTS
# ============================================================

def run_math_checks():

    test_x = np.linspace(-2.0, 2.0, 41)
    test_y = np.linspace(-2.0, 2.0, 41)

    X, Y = np.meshgrid(test_x, test_y)

    # Test 1: Flat plane
    plane = 2.0 * X - 3.0 * Y + 5.0

    plane_results, _ = calculate_surface(
        test_x,
        test_y,
        plane,
    )

    center = (20, 20)

    plane_ok = (
        abs(plane_results["Gaussian Curvature (K)"][center]) < 1e-8
        and abs(plane_results["Mean Curvature (H)"][center]) < 1e-8
    )

    # Test 2: Paraboloid z = a(x²+y²)
    a = 0.1

    paraboloid = a * (X**2 + Y**2)

    paraboloid_results, _ = calculate_surface(
        test_x,
        test_y,
        paraboloid,
    )

    paraboloid_k = paraboloid_results[
        "Gaussian Curvature (K)"
    ][center]

    paraboloid_h = paraboloid_results[
        "Mean Curvature (H)"
    ][center]

    paraboloid_k1 = paraboloid_results[
        "Principal Curvature k1"
    ][center]

    paraboloid_k2 = paraboloid_results[
        "Principal Curvature k2"
    ][center]

    paraboloid_ok = (
        abs(paraboloid_k - 4 * a**2) < 1e-7
        and abs(paraboloid_h - 2 * a) < 1e-7
        and abs(paraboloid_k1 - 2 * a) < 1e-7
        and abs(paraboloid_k2 - 2 * a) < 1e-7
    )

    return plane_ok, paraboloid_ok


# ============================================================
# 7. MAXIMUM ABSOLUTE VALUE AND LOCATION
# ============================================================

def maximum_absolute_location(values, x, y):

    row, col = np.unravel_index(
        np.argmax(np.abs(values)),
        values.shape,
    )

    signed_value = float(values[row, col])

    return {
        "absolute": abs(signed_value),
        "signed": signed_value,
        "x": float(x[col]),
        "y": float(y[row]),
    }


# ============================================================
# 8. INTERACTIVE 3D SURFACE
# ============================================================

def build_3d_surface(x, y, z, unit):

    fig = go.Figure(
        data=[
            go.Surface(
                x=x,
                y=y,
                z=z,
                colorscale="Viridis",
                colorbar={
                    "title": f"Elevation ({unit})"
                },
                hovertemplate=(
                    "X: %{x:.3f}<br>"
                    "Y: %{y:.3f}<br>"
                    "Elevation: %{z:.4f}"
                    f" {unit}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    fig.update_layout(
        title="Interactive 3D Road Surface",
        height=600,
        margin={
            "l": 10,
            "r": 10,
            "t": 50,
            "b": 10,
        },
        scene={
            "xaxis_title": f"X ({unit})",
            "yaxis_title": f"Y ({unit})",
            "zaxis_title": f"Elevation ({unit})",
            "aspectmode": "data",
        },
    )

    return fig


# ============================================================
# 9. INTERACTIVE ANALYSIS MAPS
# ============================================================

def build_heatmap(
    x,
    y,
    z,
    values,
    title,
    metric_unit,
    coordinate_unit,
    colorscale,
):

    fig = go.Figure(
        data=[
            go.Heatmap(
                x=x,
                y=y,
                z=values,
                customdata=z,
                colorscale=colorscale,
                colorbar={
                    "title": metric_unit
                },
                hovertemplate=(
                    f"{title}: %{{z:.6g}} {metric_unit}<br>"
                    f"X: %{{x:.4f}} {coordinate_unit}<br>"
                    f"Y: %{{y:.4f}} {coordinate_unit}<br>"
                    f"Elevation: %{{customdata:.4f}} "
                    f"{coordinate_unit}"
                    "<extra></extra>"
                ),
                connectgaps=False,
            )
        ]
    )

    fig.update_layout(
        title=title,
        height=430,
        margin={
            "l": 40,
            "r": 20,
            "t": 50,
            "b": 40,
        },
        xaxis_title=f"X ({coordinate_unit})",
        yaxis_title=f"Y ({coordinate_unit})",
    )

    return fig


# ============================================================
# 10. INPUT INTERFACE
# ============================================================

with st.sidebar:

    st.header("Input Data")

    uploaded_file = st.file_uploader(
        "Upload road surface data",
        type=["csv", "xlsx"],
        help="Required columns: X, Y, Z.",
    )

    st.download_button(
        "Download Sample CSV",
        data=make_sample_data().to_csv(index=False).encode("utf-8"),
        file_name="road_surface_sample.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()

    unit = st.selectbox(
        "Coordinate and elevation unit",
        ["metres (m)", "feet (ft)"],
    )

    st.caption(
        "Select the unit already used by your input data. "
        "This setting changes labels only; it does not convert coordinates."
    )


# ============================================================
# 11. LOAD DATA
# ============================================================

try:

    if uploaded_file is not None:

        if uploaded_file.size > MAX_FILE_MB * 1024 * 1024:
            raise ValueError(
                f"File exceeds the {MAX_FILE_MB} MB upload limit."
            )

        input_df = read_uploaded_file(uploaded_file)

        source = uploaded_file.name

    else:

        input_df = make_sample_data()

        source = "Built-in example surface"

    x, y, z, data_info = prepare_grid(input_df)

except Exception as exc:

    st.error(
        f"Data processing failed: {exc}"
    )

    st.stop()


unit_short = (
    "m"
    if unit.startswith("metres")
    else "ft"
)

st.success(
    f"Data loaded successfully: {source}"
)


# ============================================================
# 12. DATA QUALITY INFORMATION
# ============================================================

if data_info["removed_rows"]:

    st.warning(
        f"{data_info['removed_rows']} invalid row(s) were removed."
    )

if data_info["duplicate_rows"]:

    st.warning(
        f"{data_info['duplicate_rows']} duplicate X-Y rows "
        "were averaged."
    )


st.subheader("1. Data Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Grid rows",
    f"{data_info['grid_rows']:,}",
)

c2.metric(
    "Grid columns",
    f"{data_info['grid_columns']:,}",
)

c3.metric(
    "Grid cells",
    f"{data_info['grid_cells']:,}",
)

c4.metric(
    "Elevation range",
    f"{np.ptp(z):.4f} {unit_short}",
)


with st.expander("Preview elevation grid"):

    preview = pd.DataFrame(
        z,
        index=y,
        columns=x,
    )

    st.dataframe(
        preview.round(5),
        use_container_width=True,
    )


# ============================================================
# 13. CALCULATIONS
# ============================================================

try:

    results, negative_count = calculate_surface(
        x,
        y,
        z,
    )

except Exception as exc:

    st.error(
        f"Calculation failed: {exc}"
    )

    st.stop()


if negative_count:

    st.warning(
        f"H² − K was below the numerical tolerance at "
        f"{negative_count} cells. These values were clipped "
        "to zero when calculating principal curvatures. "
        "Inspect the input and numerical resolution."
    )


# ============================================================
# 14. MATHEMATICAL SELF-TESTS
# ============================================================

st.subheader("2. Mathematical Formula Checks")

try:

    plane_ok, paraboloid_ok = run_math_checks()

    if plane_ok and paraboloid_ok:

        st.success(
            "Both analytical reference-surface checks passed."
        )

    else:

        st.error(
            "At least one analytical reference-surface check failed. "
            "Do not rely on the curvature outputs until investigated."
        )

    with st.expander("What do these tests check?"):

        st.write(
            "Flat plane: Gaussian and mean curvature should be zero."
        )

        st.write(
            "Paraboloid z = 0.1(x² + y²): "
            "at its center, both principal curvatures should be 0.2, "
            "Gaussian curvature 0.04, and mean curvature 0.2."
        )

except Exception as exc:

    st.error(
        f"Mathematical checks could not run: {exc}"
    )


# ============================================================
# 15. INTERACTIVE 3D SURFACE
# ============================================================

st.subheader("3. Three-Dimensional Road Surface")

st.plotly_chart(
    build_3d_surface(
        x,
        y,
        z,
        unit_short,
    ),
    use_container_width=True,
    config={
        "displaylogo": False,
        "scrollZoom": True,
        "responsive": True,
    },
)

st.caption(
    "Rotate the surface by dragging. Zoom using the chart controls "
    "or supported touch gestures. Hover over a point to inspect X, Y, and Z."
)


# ============================================================
# 16. ANALYSIS MAPS
# ============================================================

st.subheader("4. Surface Analysis Maps")

st.caption(
    "Hover over the maps to inspect the coordinates, elevation, "
    "and calculated value at a grid location."
)

map_items = [

    (
        "Gaussian Curvature (K)",
        results["Gaussian Curvature (K)"],
        f"1/{unit_short}²",
        "RdBu",
    ),

    (
        "Mean Curvature (H)",
        results["Mean Curvature (H)"],
        f"1/{unit_short}",
        "RdBu",
    ),

    (
        "Principal Curvature k1",
        results["Principal Curvature k1"],
        f"1/{unit_short}",
        "RdBu",
    ),

    (
        "Principal Curvature k2",
        results["Principal Curvature k2"],
        f"1/{unit_short}",
        "RdBu",
    ),

    (
        "Slope Magnitude",
        results["Slope Magnitude (%)"],
        "%",
        "Viridis",
    ),

]


for start in range(0, len(map_items), 2):

    columns = st.columns(2)

    for col, item in zip(
        columns,
        map_items[start:start + 2],
    ):

        title, values, metric_unit, colorscale = item

        with col:

            fig = build_heatmap(
                x,
                y,
                z,
                values,
                title,
                metric_unit,
                unit_short,
                colorscale,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "displaylogo": False,
                    "responsive": True,
                },
            )


# ============================================================
# 17. KEY RESULTS
# ============================================================

st.subheader("5. Key Numerical Results")

minimum_index = np.unravel_index(
    np.argmin(z),
    z.shape,
)

maximum_index = np.unravel_index(
    np.argmax(z),
    z.shape,
)

st.write(
    f"**Minimum elevation:** "
    f"{z[minimum_index]:.6f} {unit_short} "
    f"at X = {x[minimum_index[1]]:.4f}, "
    f"Y = {y[minimum_index[0]]:.4f}"
)

st.write(
    f"**Maximum elevation:** "
    f"{z[maximum_index]:.6f} {unit_short} "
    f"at X = {x[maximum_index[1]]:.4f}, "
    f"Y = {y[maximum_index[0]]:.4f}"
)


summary_rows = []

for name, values in results.items():

    loc = maximum_absolute_location(
        values,
        x,
        y,
    )

    if name == "Gaussian Curvature (K)":

        value_unit = f"1/{unit_short}²"

    elif name == "Slope Magnitude (%)":

        value_unit = "%"

    else:

        value_unit = f"1/{unit_short}"

    summary_rows.append({

        "Parameter": name,

        "Maximum absolute magnitude": loc["absolute"],

        "Signed value at location": loc["signed"],

        "X location": loc["x"],

        "Y location": loc["y"],

        "Unit": value_unit,

    })


summary_df = pd.DataFrame(summary_rows)

st.dataframe(
    summary_df.round(8),
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# 18. EXPORT RESULTS
# ============================================================

st.subheader("6. Download Results")

summary_csv = summary_df.to_csv(
    index=False,
).encode("utf-8-sig")


st.download_button(
    "Download Analysis Summary",
    data=summary_csv,
    file_name="road_surface_analysis_summary.csv",
    mime="text/csv",
    use_container_width=True,
)


X, Y = np.meshgrid(x, y)

grid_export = pd.DataFrame({

    "X": X.ravel(),

    "Y": Y.ravel(),

    "Z": z.ravel(),

    "Gaussian_K": results["Gaussian Curvature (K)"].ravel(),

    "Mean_H": results["Mean Curvature (H)"].ravel(),

    "Principal_k1": results["Principal Curvature k1"].ravel(),

    "Principal_k2": results["Principal Curvature k2"].ravel(),

    "Slope_percent": results["Slope Magnitude (%)"].ravel(),

})


grid_csv = grid_export.to_csv(
    index=False,
).encode("utf-8-sig")


st.download_button(
    "Download Full Grid Results",
    data=grid_csv,
    file_name="road_surface_full_grid_results.csv",
    mime="text/csv",
    use_container_width=True,
)


# ============================================================
# 19. ENGINEERING NOTES
# ============================================================

st.subheader("7. Engineering Notes")

with st.expander("Read calculation definitions and limitations"):

    st.markdown(
        """
        **Gaussian Curvature (K)**

        Product of the two principal curvatures.

        **Mean Curvature (H)**

        Average of the two principal curvatures under the
        sign convention used in this implementation.

        **Principal Curvatures (k1 and k2)**

        The two principal normal curvatures at a surface point.

        **Slope Magnitude**

        Combined gradient magnitude expressed as a percentage.
        It is not a separate longitudinal grade or crossfall report.

        **Input assumptions**

        - The surface is represented as Z = f(X, Y).
        - X, Y, and Z must use the same linear unit.
        - Coordinates must be in a suitable projected coordinate system.
        - The input must form a complete rectangular grid.
        - Duplicate X-Y points are averaged.
        - Missing grid cells are not interpolated.

        **Numerical limitations**

        - Derivatives are estimated numerically.
        - Coarse grids and noisy survey measurements can affect results.
        - Boundary derivatives may be less reliable.
        - The software does not automatically denoise survey data.
        - It does not certify pavement condition or road safety.
        """
    )


st.warning(
    "Do not use this prototype as the sole basis for road design, "
    "maintenance, or safety decisions. Validate results against "
    "independent analytical and surveyed reference data."
)


# ============================================================
# 20. FOOTER
# ============================================================

st.caption(
    "© 2026 worodd9-tech. All Rights Reserved. | Prototype"
)
