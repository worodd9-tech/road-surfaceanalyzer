import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Vertical Curve Solver by Woroood",
    page_icon="📐",
    layout="wide"
)

st.title("📐 Vertical Curve Solver")
st.caption("By Woroood | CE 443 – Vertical Curves")

st.write(
    """
    This application analyzes **Equal Tangent Vertical Curves**.
    Enter the curve data to calculate the curve geometry, elevations,
    station values, and vertical profile.
    """
)


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def parse_student_number(raw_text: str) -> float:
    """
    Convert student input into a Python float.

    Supports:
    - English digits: 239.86
    - Arabic digits: ٢٣٩٫٨٦
    - Persian digits: ۲۳۹٫۸۶
    - Decimal comma: 239,86 or ٢٣٩،٨٦
    - Extra spaces
    """

    cleaned = str(raw_text).strip()

    digit_translation = str.maketrans(
        "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
        "01234567890123456789"
    )

    cleaned = cleaned.translate(digit_translation)

    cleaned = (
        cleaned
        .replace("٫", ".")
        .replace("،", ".")
        .replace(",", ".")
        .replace(" ", "")
    )

    return float(cleaned)


def format_number(value, decimals=3):
    """Format a number without unnecessary trailing zeros."""

    return f"{value:,.{decimals}f}".rstrip("0").rstrip(".")


def calculate_elevation(vpi_elev, grade_percent, L, is_vpc):
    """
    Calculate VPC or VPT elevation using the course equations.
    """

    grade_decimal = grade_percent / 100.0
    half_length = L / 2.0

    if is_vpc:
        return vpi_elev - grade_decimal * half_length

    return vpi_elev + grade_decimal * half_length


def show_elevation_solution(
    point_name,
    vpi_elev,
    grade,
    L,
    is_vpc,
    unit_label
):
    """
    Display the detailed calculation for VPC or VPT.
    """

    grade_decimal = grade / 100.0
    half_length = L / 2.0

    if is_vpc:
        operation = "-"
        result = vpi_elev - grade_decimal * half_length
        formula = "h_VPC = h_VPI - (G1 / 100) × (L / 2)"
    else:
        operation = "+"
        result = vpi_elev + grade_decimal * half_length
        formula = "h_VPT = h_VPI + (G2 / 100) × (L / 2)"

    st.markdown(f"#### Detailed {point_name} Calculation")

    st.markdown("**Step 1 – Formula**")
    st.latex(formula)

    st.markdown("**Step 2 – Convert the grade percentage**")
    st.write(
        f"G = {grade:.4f}%"
    )
    st.latex(
        rf"\frac{{G}}{{100}} = \frac{{{grade:.4f}}}{{100}}"
        rf" = {grade_decimal:.6f}"
    )

    st.markdown("**Step 3 – Calculate half of the curve length**")
    st.latex(
        rf"\frac{{L}}{{2}} = \frac{{{L:.3f}}}{{2}}"
        rf" = {half_length:.3f}"
    )

    st.markdown("**Step 4 – Substitute into the equation**")

    st.latex(
        rf"h_{{{point_name}}} = "
        rf"{vpi_elev:.3f} {operation} "
        rf"({grade_decimal:.6f} \times {half_length:.3f})"
    )

    change = abs(grade_decimal * half_length)

    st.markdown("**Step 5 – Calculate the elevation change**")
    st.latex(
        rf"\Delta h = {abs(grade_decimal):.6f}"
        rf"\times {half_length:.3f}"
        rf" = {change:.3f}"
    )

    st.markdown("**Step 6 – Final answer**")

    st.success(
        f"{point_name} Elevation = "
        f"{result:.3f} {unit_label}"
    )

    return result


def diagnose_student_answer(
    student_value,
    correct_value,
    vpi_elev,
    grade,
    L,
    is_vpc,
    tolerance
):
    """
    Identify common possible mistakes.
    This is a hint, not a definitive diagnosis.
    """

    if abs(student_value - correct_value) <= tolerance:
        return None

    half_length = L / 2.0
    grade_decimal = grade / 100.0

    # Possible reversed sign around VPI
    reversed_sign_value = 2.0 * vpi_elev - correct_value

    if abs(student_value - reversed_sign_value) <= tolerance:
        return (
            "Possible sign mistake: you may have used the opposite "
            "sign when calculating the elevation from the VPI."
        )

    # Possible omission of division by 100
    if is_vpc:
        missing_percent_value = (
            vpi_elev - grade * half_length
        )
    else:
        missing_percent_value = (
            vpi_elev + grade * half_length
        )

    if abs(student_value - missing_percent_value) <= tolerance:
        return (
            "Possible percentage conversion mistake: "
            "remember to divide the grade by 100 before using it."
        )

    return (
        "Your answer does not match the reference value. "
        "Check the formula, grade sign, percentage conversion, "
        "and substitution."
    )


# =========================================================
# 3. INPUT SECTION
# =========================================================

st.header("1. Enter Curve Data")

col1, col2 = st.columns(2)

with col1:
    unit = st.selectbox(
        "Unit System",
        ["Metric (m)", "Imperial (ft)"]
    )

    G1 = st.number_input(
        "Incoming Grade G1 (%)",
        value=5.2,
        step=0.1,
        format="%.4f"
    )

    G2 = st.number_input(
        "Outgoing Grade G2 (%)",
        value=0.8,
        step=0.1,
        format="%.4f"
    )

    VPI_station = st.number_input(
        "VPI Station",
        value=7340.0,
        step=1.0,
        format="%.3f"
    )

with col2:
    VPI_elevation = st.number_input(
        "VPI Elevation",
        value=254.16,
        step=0.01,
        format="%.3f"
    )

    L = st.number_input(
        "Curve Length L",
        min_value=0.001,
        value=550.0,
        step=10.0,
        format="%.3f"
    )

    interval = st.number_input(
        "Table Interval",
        min_value=0.001,
        value=25.0,
        step=5.0,
        format="%.3f"
    )

unit_label = "m" if unit == "Metric (m)" else "ft"

st.info(
    "Important: The selected unit changes the displayed labels only. "
    "Make sure all entered values use one consistent unit system."
)

st.caption(
    "Station values and curve length L must use the same distance unit."
)


# =========================================================
# 4. INPUT VALIDATION AND CALCULATION
# =========================================================

current_inputs = (
    unit,
    G1,
    G2,
    VPI_station,
    VPI_elevation,
    L,
    interval
)

if "vc_result" not in st.session_state:
    st.session_state.vc_result = None

if "check_result" not in st.session_state:
    st.session_state.check_result = None

if "calculated_inputs" not in st.session_state:
    st.session_state.calculated_inputs = None


calculate_button = st.button(
    "Calculate Vertical Curve",
    type="primary",
    use_container_width=True
)


if calculate_button:

    if L <= 0:
        st.error("Curve length L must be greater than zero.")

    elif interval <= 0:
        st.error("Table interval must be greater than zero.")

    else:

        delta_G = G2 - G1

        if abs(delta_G) < 1e-12:
            curve_type = "No Vertical Grade Change"
        elif delta_G < 0:
            curve_type = "Crest Curve"
        else:
            curve_type = "Sag Curve"

        A = abs(delta_G)

        VPC_station = VPI_station - L / 2.0
        VPT_station = VPI_station + L / 2.0

        VPC_elevation = calculate_elevation(
            VPI_elevation,
            G1,
            L,
            is_vpc=True
        )

        VPT_elevation = calculate_elevation(
            VPI_elevation,
            G2,
            L,
            is_vpc=False
        )

        # Quadratic equation:
        # Z(x) = a*x^2 + b*x + c

        a = delta_G / (200.0 * L)
        b = G1 / 100.0
        c = VPC_elevation

        # Extreme point
        if abs(delta_G) > 1e-12:
            x_extreme = -G1 * L / delta_G
        else:
            x_extreme = None

        if (
            x_extreme is not None
            and 0.0 <= x_extreme <= L
        ):
            extreme_elevation = (
                a * x_extreme**2
                + b * x_extreme
                + c
            )
            extreme_station = VPC_station + x_extreme
        else:
            extreme_elevation = None
            extreme_station = None

        # Build station list
        x_values = list(
            np.arange(0.0, L, interval)
        )

        x_values.extend([0.0, L / 2.0, L])

        if (
            x_extreme is not None
            and 0.0 <= x_extreme <= L
        ):
            x_values.append(x_extreme)

        x_values = sorted(
            set(round(float(x), 8) for x in x_values)
        )

        table_rows = []

        for x in x_values:

            elevation = (
                a * x**2
                + b * x
                + c
            )

            station = VPC_station + x

            table_rows.append({
                "x from VPC": x,
                "Station": station,
                "Elevation": elevation
            })

        station_table = pd.DataFrame(table_rows)

        # Save all results
        st.session_state.vc_result = {
            "delta_G": delta_G,
            "A": A,
            "curve_type": curve_type,
            "VPC_station": VPC_station,
            "VPT_station": VPT_station,
            "VPC_elevation": VPC_elevation,
            "VPT_elevation": VPT_elevation,
            "a": a,
            "b": b,
            "c": c,
            "x_extreme": x_extreme,
            "extreme_station": extreme_station,
            "extreme_elevation": extreme_elevation,
            "table": station_table
        }

        st.session_state.calculated_inputs = current_inputs

        # Reset previous checking results and student answers
        st.session_state.check_result = None
        st.session_state.student_vpc = ""
        st.session_state.student_vpt = ""
        st.session_state.show_vpc_steps = False
        st.session_state.show_vpt_steps = False


# =========================================================
# 5. DISPLAY RESULTS
# =========================================================

result = st.session_state.vc_result

if result is not None:

    inputs_changed = (
        st.session_state.calculated_inputs != current_inputs
    )

    if inputs_changed:
        st.warning(
            "The input values have changed. "
            "Press Calculate Vertical Curve to update the results."
        )

    else:

        st.divider()
        st.header("2. Calculation Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Curve Type",
            result["curve_type"]
        )

        col2.metric(
            "Algebraic Grade Difference (A)",
            f"{result['A']:.3f}%"
        )

        col3.metric(
            "K Value",
            (
                f"{L / result['A']:.3f}"
                if result["A"] > 1e-12
                else "Undefined"
            )
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("VPC")

            st.metric(
                "VPC Station",
                f"{result['VPC_station']:.3f}"
            )

            st.metric(
                "VPC Elevation",
                f"{result['VPC_elevation']:.3f} {unit_label}"
            )

        with col2:
            st.subheader("VPT")

            st.metric(
                "VPT Station",
                f"{result['VPT_station']:.3f}"
            )

            st.metric(
                "VPT Elevation",
                f"{result['VPT_elevation']:.3f} {unit_label}"
            )

        st.divider()


        # =================================================
        # 6. VERTICAL CURVE EQUATION
        # =================================================

        st.header("3. Vertical Curve Equation")

        st.write(
            "The general parabolic equation is:"
        )

        st.latex(
            r"Z(x) = ax^2 + bx + c"
        )

        st.write("Where:")

        st.latex(
            rf"a = \frac{{G_2-G_1}}{{200L}}"
            rf" = \frac{{{G2:.4f}-{G1:.4f}}}"
            rf"{{200 \times {L:.3f}}}"
            rf" = {result['a']:.8f}"
        )

        st.latex(
            rf"b = \frac{{G_1}}{{100}}"
            rf" = \frac{{{G1:.4f}}}{{100}}"
            rf" = {result['b']:.8f}"
        )

        st.latex(
            rf"c = h_{{VPC}}"
            rf" = {result['c']:.3f}"
        )

        st.success(
            f"Z(x) = {result['a']:.8f}x² "
            f"+ ({result['b']:.8f})x "
            f"+ {result['c']:.3f}"
        )

        st.caption(
            "Here, x is the horizontal distance measured from VPC, "
            "using the same distance unit as L."
        )


        # =================================================
        # 7. EXTREME POINT
        # =================================================

        st.divider()
        st.header("4. Extreme Point")

        st.write(
            "The extreme point is found by setting the first "
            "derivative equal to zero."
        )

        st.latex(
            r"x_{extreme} = -\frac{G_1 L}{G_2-G_1}"
        )

        if result["extreme_station"] is not None:

            st.success(
                "An extreme point exists within the curve."
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Distance from VPC",
                f"{result['x_extreme']:.3f}"
            )

            col2.metric(
                "Extreme Station",
                f"{result['extreme_station']:.3f}"
            )

            col3.metric(
                "Extreme Elevation",
                f"{result['extreme_elevation']:.3f} {unit_label}"
            )

        else:

            st.info(
                "There is no internal extreme point "
                "within the vertical curve."
            )


        # =================================================
        # 8. STATION AND ELEVATION TABLE
        # =================================================

        st.divider()
        st.header("5. Station and Elevation Table")

        display_table = result["table"].copy()

        display_table["x from VPC"] = (
            display_table["x from VPC"].round(3)
        )

        display_table["Station"] = (
            display_table["Station"].round(3)
        )

        display_table["Elevation"] = (
            display_table["Elevation"].round(3)
        )

        st.dataframe(
            display_table,
            use_container_width=True,
            hide_index=True
        )

        csv_data = display_table.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Download Table as CSV",
            data=csv_data,
            file_name="vertical_curve_table.csv",
            mime="text/csv",
            use_container_width=True
        )


        # =================================================
        # 9. VERTICAL PROFILE PLOT
        # =================================================

        st.divider()
        st.header("6. Vertical Profile")

        x_plot = np.linspace(0.0, L, 300)

        curve_elevations = (
            result["a"] * x_plot**2
            + result["b"] * x_plot
            + result["c"]
        )

        incoming_tangent = (
            result["VPC_elevation"]
            + (G1 / 100.0) * x_plot
        )

        outgoing_tangent = (
            result["VPT_elevation"]
            - (G2 / 100.0) * (L - x_plot)
        )

        station_plot = (
            result["VPC_station"] + x_plot
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=station_plot,
                y=curve_elevations,
                mode="lines",
                name="Vertical Curve",
                line=dict(width=4)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=station_plot,
                y=incoming_tangent,
                mode="lines",
                name="Incoming Tangent",
                line=dict(dash="dash")
            )
        )

        fig.add_trace(
            go.Scatter(
                x=station_plot,
                y=outgoing_tangent,
                mode="lines",
                name="Outgoing Tangent",
                line=dict(dash="dash")
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[
                    result["VPC_station"],
                    VPI_station,
                    result["VPT_station"]
                ],
                y=[
                    result["VPC_elevation"],
                    VPI_elevation,
                    result["VPT_elevation"]
                ],
                mode="markers+text",
                name="Key Points",
                text=["VPC", "VPI", "VPT"],
                textposition="top center",
                marker=dict(size=10)
            )
        )

        if result["extreme_station"] is not None:

            fig.add_trace(
                go.Scatter(
                    x=[result["extreme_station"]],
                    y=[result["extreme_elevation"]],
                    mode="markers+text",
                    name="Extreme Point",
                    text=["Extreme Point"],
                    textposition="bottom center",
                    marker=dict(size=11, symbol="diamond")
                )
            )

        fig.update_layout(
            xaxis_title="Station",
            yaxis_title=f"Elevation ({unit_label})",
            hovermode="x unified",
            height=600,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


        # =================================================
        # 10. SOLUTION CHECKER
        # =================================================

        st.divider()
        st.header("7. Check My Solution")

        st.write(
            """
            Enter your calculated VPC and VPT elevations.
            The application will compare your answers with the
            calculated reference values.
            """
        )

        with st.expander(
            "Optional: Check My Solution",
            expanded=False
        ):

            st.write(
                "Enter your answers below:"
            )

            student_vpc = st.text_input(
                "Your VPC Elevation",
                key="student_vpc",
                placeholder="Example: 239.86"
            )

            student_vpt = st.text_input(
                "Your VPT Elevation",
                key="student_vpt",
                placeholder="Example: 256.36"
            )

            verify_button = st.button(
                "Verify My Elevations",
                use_container_width=True
            )

            if verify_button:

                try:

                    if (
                        not student_vpc.strip()
                        or not student_vpt.strip()
                    ):
                        raise ValueError(
                            "Please enter both VPC and VPT elevations."
                        )

                    student_vpc_value = parse_student_number(
                        student_vpc
                    )

                    student_vpt_value = parse_student_number(
                        student_vpt
                    )

                    tolerance = 0.05

                    vpc_correct = (
                        abs(
                            student_vpc_value
                            - result["VPC_elevation"]
                        ) <= tolerance
                    )

                    vpt_correct = (
                        abs(
                            student_vpt_value
                            - result["VPT_elevation"]
                        ) <= tolerance
                    )

                    st.session_state.check_result = {
                        "error": None,
                        "vpc_correct": vpc_correct,
                        "vpt_correct": vpt_correct,
                        "student_vpc": student_vpc_value,
                        "student_vpt": student_vpt_value
                    }

                except ValueError:

                    st.session_state.check_result = {
                        "error": (
                            "Invalid input. Please enter valid numbers, "
                            "such as 239.86 or 239,86."
                        )
                    }


            # ---------------------------------------------
            # DISPLAY CHECK RESULTS
            # ---------------------------------------------

            check = st.session_state.check_result

            if check is not None:

                if check["error"] is not None:

                    st.error(check["error"])

                else:

                    st.subheader("Your Results")

                    col1, col2 = st.columns(2)

                    with col1:

                        if check["vpc_correct"]:
                            st.success("VPC: Correct!")
                        else:
                            st.error("VPC: Incorrect")

                        st.write(
                            f"Your answer: "
                            f"{check['student_vpc']:.3f}"
                        )

                        st.write(
                            f"Reference answer: "
                            f"{result['VPC_elevation']:.3f}"
                        )

                    with col2:

                        if check["vpt_correct"]:
                            st.success("VPT: Correct!")
                        else:
                            st.error("VPT: Incorrect")

                        st.write(
                            f"Your answer: "
                            f"{check['student_vpt']:.3f}"
                        )

                        st.write(
                            f"Reference answer: "
                            f"{result['VPT_elevation']:.3f}"
                        )

                    if (
                        check["vpc_correct"]
                        and check["vpt_correct"]
                    ):
                        st.balloons()
                        st.success(
                            "Excellent! Both elevations are correct."
                        )

                    else:

                        st.warning(
                            "At least one answer is incorrect. "
                            "Review the diagnostic hints and detailed solution."
                        )

                        # ---------------------------------
                        # VPC DIAGNOSTIC AND SOLUTION
                        # ---------------------------------

                        if not check["vpc_correct"]:

                            st.markdown("### VPC Feedback")

                            vpc_hint = diagnose_student_answer(
                                check["student_vpc"],
                                result["VPC_elevation"],
                                VPI_elevation,
                                G1,
                                L,
                                is_vpc=True,
                                tolerance=0.05
                            )

                            st.info(vpc_hint)

                            if st.checkbox(
                                "Show Detailed VPC Solution",
                                key="show_vpc_steps"
                            ):

                                show_elevation_solution(
                                    point_name="VPC",
                                    vpi_elev=VPI_elevation,
                                    grade=G1,
                                    L=L,
                                    is_vpc=True,
                                    unit_label=unit_label
                                )


                        # ---------------------------------
                        # VPT DIAGNOSTIC AND SOLUTION
                        # ---------------------------------

                        if not check["vpt_correct"]:

                            st.markdown("### VPT Feedback")

                            vpt_hint = diagnose_student_answer(
                                check["student_vpt"],
                                result["VPT_elevation"],
                                VPI_elevation,
                                G2,
                                L,
                                is_vpc=False,
                                tolerance=0.05
                            )

                            st.info(vpt_hint)

                            if st.checkbox(
                                "Show Detailed VPT Solution",
                                key="show_vpt_steps"
                            ):

                                show_elevation_solution(
                                    point_name="VPT",
                                    vpi_elev=VPI_elevation,
                                    grade=G2,
                                    L=L,
                                    is_vpc=False,
                                    unit_label=unit_label
                                )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.caption(
    "Vertical Curve Solver by Woroood | "
    "CE 443 | Equal Tangent Vertical Curves"
)
