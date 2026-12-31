
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Road Surface Analyzer",
    page_icon="🛣️",
    layout="wide"
)

st.title("🛣️ Road Surface Curvature Analyzer")

st.write(
    "A preliminary engineering tool for analyzing "
    "three-dimensional road surfaces."
)

st.info(
    "Prototype version: currently using a simulated road surface."
)

st.sidebar.header("Road Settings")

road_length = st.sidebar.slider(
    "Road Length (m)", 10, 100, 30
)

road_width = st.sidebar.slider(
    "Road Width (m)", 4, 20, 10
)

height_factor = st.sidebar.slider(
    "Surface Variation", 0.1, 4.0, 2.0
)

st.header("1. Road Surface Model")

x = np.linspace(0, road_length, 50)
y = np.linspace(-road_width / 2, road_width / 2, 20)

X, Y = np.meshgrid(x, y)

Z = height_factor * np.sin(X / 5) + 0.02 * Y**2

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X, Y, Z,
    cmap="viridis"
)

ax.set_xlabel("Road Length (m)")
ax.set_ylabel("Road Width (m)")
ax.set_zlabel("Elevation (m)")

ax.set_title("3D Road Surface")

st.pyplot(fig)
plt.close(fig)

st.header("2. Surface Curvature Analysis")

Z_y, Z_x = np.gradient(Z, y, x)

Z_yy = np.gradient(Z_y, y, axis=0)
Z_xx = np.gradient(Z_x, x, axis=1)

Z_xy_a = np.gradient(Z_x, y, axis=0)
Z_xy_b = np.gradient(Z_y, x, axis=1)

Z_xy = (Z_xy_a + Z_xy_b) / 2

denominator = 1 + Z_x**2 + Z_y**2

K = (Z_xx * Z_yy - Z_xy**2) / denominator**2

H = (
    (1 + Z_y**2) * Z_xx
    - 2 * Z_x * Z_y * Z_xy
    + (1 + Z_x**2) * Z_yy
) / (2 * denominator**1.5)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Gaussian Curvature")
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    image1 = ax1.imshow(
        K,
        extent=[x.min(), x.max(), y.min(), y.max()],
        origin="lower",
        aspect="auto",
        cmap="coolwarm"
    )
    ax1.set_xlabel("Road Length (m)")
    ax1.set_ylabel("Road Width (m)")
    fig1.colorbar(image1, ax=ax1)
    st.pyplot(fig1)
    plt.close(fig1)

with col2:
    st.subheader("Mean Curvature")
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    image2 = ax2.imshow(
        H,
        extent=[x.min(), x.max(), y.min(), y.max()],
        origin="lower",
        aspect="auto",
        cmap="viridis"
    )
    ax2.set_xlabel("Road Length (m)")
    ax2.set_ylabel("Road Width (m)")
    fig2.colorbar(image2, ax=ax2)
    st.pyplot(fig2)
    plt.close(fig2)

st.header("3. Preliminary Results")

st.metric(
    "Maximum Absolute Gaussian Curvature",
    f"{np.max(np.abs(K)):.6f} 1/m²"
)

st.metric(
    "Maximum Absolute Mean Curvature",
    f"{np.max(np.abs(H)):.6f} 1/m"
)

st.warning(
    "These results describe a simulated mathematical surface. "
    "They are not a road safety assessment."
)

st.caption("Road Surface Curvature Analyzer | Prototype")
