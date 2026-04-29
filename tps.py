import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. LOAD CSV
# =========================
file_path = "exportfilename.csv"  # <-- change this

df = pd.read_csv(file_path, header=None)

# First column = specimen ID
ids = df.iloc[:, 0]

# Filter only samples 1, 6, 10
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
# 3. TPS FUNCTIONS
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

    # Assemble L matrix
    O = np.zeros((3, 3))
    L = np.block([
        [K, P],
        [P.T, O]
    ])

    # Target
    Y = np.vstack((target, np.zeros((3, 2))))

    # Solve system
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
# 4. PLOT FUNCTION (GRID STYLE)
# =========================
def plot_tps(source, target, title="TPS"):
    params = tps_fit(source, target)

    # Grid
    grid_x, grid_y = np.meshgrid(
        np.linspace(min(source[:,0])-0.1, max(source[:,0])+0.1, 20),
        np.linspace(min(source[:,1])-0.1, max(source[:,1])+0.1, 20)
    )

    grid = np.vstack([grid_x.ravel(), grid_y.ravel()]).T
    warped = tps_transform(grid, source, params)

    warped_x = warped[:,0].reshape(grid_x.shape)
    warped_y = warped[:,1].reshape(grid_y.shape)

    plt.figure(figsize=(6,6))

    # Draw grid lines
    for i in range(grid_x.shape[0]):
        plt.plot(warped_x[i, :], warped_y[i, :], linewidth=0.5)
    for j in range(grid_x.shape[1]):
        plt.plot(warped_x[:, j], warped_y[:, j], linewidth=0.5)

    # Landmarks
    plt.scatter(source[:,0], source[:,1], label="Source", s=20)
    plt.scatter(target[:,0], target[:,1], label="Target", s=20)

    plt.title(title)
    plt.axis("equal")
    plt.legend()
    plt.show()

# =========================
# 5. RUN TPS COMPARISONS
# =========================

mean_shape = (spec1 + spec6 + spec10) / 3
plot_tps(mean_shape, spec1, "Mean → Specimen 1")
plot_tps(mean_shape, spec6, "Mean → Specimen 6")
plot_tps(mean_shape, spec10, "Mean → Specimen 10")