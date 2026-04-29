import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# =========================
# 1. LOAD CSV
# =========================
file_path = "exportfilename.csv"  # <-- CHANGE THIS

df = pd.read_csv(file_path, header=None)

# =========================
# 2. CLEAN ID COLUMN
# =========================
# Remove rows where ID is not numeric
df = df[pd.to_numeric(df.iloc[:, 0], errors='coerce').notna()]

# Convert IDs to int
df.iloc[:, 0] = df.iloc[:, 0].astype(int)

# =========================
# 3. CONVERT ROW TO LANDMARKS (SAFE)
# =========================
def row_to_landmarks(row):
    coords = pd.to_numeric(row.iloc[1:], errors='coerce')

    # Skip rows with invalid coordinates
    if coords.isna().any():
        print(f"Skipping specimen {row.iloc[0]} due to invalid values")
        return None

    return coords.values.reshape(24, 2)

# =========================
# 4. LOAD ALL VALID SHAPES
# =========================
all_shapes = []
valid_ids = []

for _, row in df.iterrows():
    shape = row_to_landmarks(row)
    if shape is not None:
        all_shapes.append(shape)
        valid_ids.append(row.iloc[0])

all_shapes = np.array(all_shapes)

print("Total valid specimens:", len(all_shapes))

# =========================
# 5. GLOBAL MEAN SHAPE
# =========================
mean_shape = np.mean(all_shapes, axis=0)

# =========================
# 6. SELECT SPECIMENS
# =========================
selected_ids = [1, 6, 10]

shapes = {}

for _, row in df.iterrows():
    specimen_id = row.iloc[0]

    if specimen_id in selected_ids:
        shape = row_to_landmarks(row)
        if shape is not None:
            shapes[specimen_id] = shape

# Safety check
for sid in selected_ids:
    if sid not in shapes:
        print(f"Warning: Specimen {sid} not available or invalid")

spec1 = shapes.get(1)
spec6 = shapes.get(6)
spec10 = shapes.get(10)

# =========================
# 7. TPS CORE FUNCTIONS
# =========================
def U(r):
    return r**2 * np.log(r**2 + 1e-8)

def tps_fit(source, target):
    n = source.shape[0]

    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            r = np.linalg.norm(source[i] - source[j])
            K[i, j] = U(r)

    P = np.hstack((np.ones((n, 1)), source))

    O = np.zeros((3, 3))
    L = np.block([
        [K, P],
        [P.T, O]
    ])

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
# 8. 2D TPS
# =========================
def plot_tps_2d(source, target, title="TPS 2D"):
    if target is None:
        return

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

    for i in range(grid_x.shape[0]):
        plt.plot(warped_x[i, :], warped_y[i, :], linewidth=0.7)
    for j in range(grid_x.shape[1]):
        plt.plot(warped_x[:, j], warped_y[:, j], linewidth=0.7)

    plt.scatter(target[:,0], target[:,1], s=15, color='orange')

    plt.title(title)
    plt.axis("equal")
    plt.axis("off")
    plt.show()

# =========================
# 9. 3D TPS (WIRE + TARGET)
# =========================
def plot_tps_3d(source, target, title="TPS 3D", elev=45, azim=120):
    if target is None:
        return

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

    grid_z = np.linalg.norm(warped_grid - grid, axis=1).reshape(grid_x.shape)

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    # wireframe grid
    for i in range(grid_x.shape[0]):
        ax.plot(grid_x[i, :], grid_y[i, :], grid_z[i, :],
                color='gray', linewidth=0.6, alpha=0.8)

    for j in range(grid_x.shape[1]):
        ax.plot(grid_x[:, j], grid_y[:, j], grid_z[:, j],
                color='gray', linewidth=0.6, alpha=0.8)

    # target points only
    warped_target = tps_transform(target, source, params)
    target_z = np.linalg.norm(warped_target - target, axis=1)

    ax.scatter(target[:,0], target[:,1], target_z,
               color='orange', s=25)

    ax.set_title(title)
    ax.view_init(elev=elev, azim=azim)

    plt.show()

# =========================
# 10. RUN
# =========================
plot_tps_2d(mean_shape, spec1, "Mean → Specimen 1")
plot_tps_2d(mean_shape, spec6, "Mean → Specimen 6")
plot_tps_2d(mean_shape, spec10, "Mean → Specimen 10")

plot_tps_3d(mean_shape, spec1, "3D TPS: Mean → Specimen 1", elev=90, azim=0)
plot_tps_3d(mean_shape, spec6, "3D TPS: Mean → Specimen 6", elev=30, azim=60)
plot_tps_3d(mean_shape, spec10, "3D TPS: Mean → Specimen 10", elev=20, azim=150)