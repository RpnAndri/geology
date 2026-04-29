import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# =========================
# 1. LOAD CSV
# =========================
file_path = "exportfilename.csv"  # <-- CHANGE THIS

df = pd.read_csv(file_path, header=None)

# First column = specimen ID
ids = df.iloc[:, 0]

# Select specimens
selected_ids = [1, 6, 10]
df = df[ids.isin(selected_ids)]

# =========================
# 2. CONVERT TO (24,2)
# =========================
def row_to_landmarks(row):
    coords = row.iloc[1:].values.astype(float)
    return coords.reshape(24, 2)

shapes = {}
for _, row in df.iterrows():
    specimen_id = int(row.iloc[0])
    shapes[specimen_id] = row_to_landmarks(row)

spec1 = shapes[1]
spec6 = shapes[6]
spec10 = shapes[10]

# =========================
# 3. MEAN SHAPE (REFERENCE)
# =========================
mean_shape = (spec1 + spec6 + spec10) / 3

# =========================
# 4. TPS CORE FUNCTIONS
# =========================
def U(r):
    return r**2 * np.log(r**2 + 1e-8)

def tps_fit(source, target):
    n = source.shape[0]

    # K matrix
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            r = np.linalg.norm(source[i] - source[j])
            K[i, j] = U(r)

    # P matrix
    P = np.hstack((np.ones((n, 1)), source))

    # L matrix
    O = np.zeros((3, 3))
    L = np.block([
        [K, P],
        [P.T, O]
    ])

    # Target
    Y = np.vstack((target, np.zeros((3, 2))))

    params = np.linalg.solve(L, Y)
    return params

def tps_transform(points, source, params):
    n = source.shape[0]

    w = params[:n]
    a = params[n:]

    transformed = []

    for p in points:
        r = np.linalg.norm(source - p, axis=1)
        val = np.sum(w * U(r)[:, None], axis=0)
        val += a[0] + a[1]*p[0] + a[2]*p[1]
        transformed.append(val)

    return np.array(transformed)

# =========================
# 5. CLEAN 2D TPS (STANDARD)
# =========================
def plot_tps_2d(source, target, title="TPS 2D"):
    params = tps_fit(source, target)

    xmin, xmax = source[:,0].min(), source[:,0].max()
    ymin, ymax = source[:,1].min(), source[:,1].max()

    padding = 0.05

    grid_x, grid_y = np.meshgrid(
        np.linspace(xmin - padding, xmax + padding, 25),
        np.linspace(ymin - padding, ymax + padding, 25)
    )

    grid = np.vstack([grid_x.ravel(), grid_y.ravel()]).T
    warped = tps_transform(grid, source, params)

    warped_x = warped[:,0].reshape(grid_x.shape)
    warped_y = warped[:,1].reshape(grid_y.shape)

    plt.figure(figsize=(6,6))

    # grid lines
    for i in range(grid_x.shape[0]):
        plt.plot(warped_x[i, :], warped_y[i, :], linewidth=0.7)
    for j in range(grid_x.shape[1]):
        plt.plot(warped_x[:, j], warped_y[:, j], linewidth=0.7)

    # subtle landmarks
    plt.scatter(target[:,0], target[:,1], s=10)

    plt.title(title)
    plt.axis("equal")
    plt.axis("off")
    plt.show()

# =========================
# 6. 3D TPS (ROTATABLE VIEW)
# =========================
def plot_tps_3d(source, target, title="TPS 3D", elev=45, azim=120):
    params = tps_fit(source, target)

    xmin, xmax = source[:,0].min(), source[:,0].max()
    ymin, ymax = source[:,1].min(), source[:,1].max()

    padding = 0.05

    grid_x, grid_y = np.meshgrid(
        np.linspace(xmin - padding, xmax + padding, 40),
        np.linspace(ymin - padding, ymax + padding, 40)
    )

    grid = np.vstack([grid_x.ravel(), grid_y.ravel()]).T
    warped_grid = tps_transform(grid, source, params)

    # deformation magnitude as height
    grid_z = np.linalg.norm(warped_grid - grid, axis=1).reshape(grid_x.shape)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    # =========================
    # 🔷 WARPED GRID (wireframe only)
    # =========================
    for i in range(grid_x.shape[0]):
        ax.plot(grid_x[i, :], grid_y[i, :], grid_z[i, :],
                color='gray', linewidth=0.6, alpha=0.8)

    for j in range(grid_x.shape[1]):
        ax.plot(grid_x[:, j], grid_y[:, j], grid_z[:, j],
                color='gray', linewidth=0.6, alpha=0.8)

    # =========================
    # 🔵 SOURCE LANDMARKS (mean shape)
    # =========================
    src_z = np.zeros(len(source))
    ax.scatter(source[:,0], source[:,1], src_z,
               color='blue', s=25, label="Source (Mean)")

    # =========================
    # 🟠 TARGET LANDMARKS (specimen)
    # =========================
    warped_target = tps_transform(target, source, params)
    tgt_z = np.linalg.norm(warped_target - target, axis=1)

    ax.scatter(target[:,0], target[:,1], tgt_z,
               color='orange', s=25, label="Target")

    # =========================
    # STYLE
    # =========================
    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)
    ax.legend()

    plt.show()
# =========================
# 7. RUN EVERYTHING
# =========================

# --- 2D (for your friend / thesis)
plot_tps_2d(mean_shape, spec1, "Mean → Specimen 1")
plot_tps_2d(mean_shape, spec6, "Mean → Specimen 6")
plot_tps_2d(mean_shape, spec10, "Mean → Specimen 10")

# --- 3D (for you / visualization)
plot_tps_3d(mean_shape, spec1, "3D TPS: Mean → Specimen 1", elev=90, azim=0)
plot_tps_3d(mean_shape, spec6, "3D TPS: Mean → Specimen 6", elev=30, azim=60)
plot_tps_3d(mean_shape, spec10, "3D TPS: Mean → Specimen 10", elev=20, azim=150)