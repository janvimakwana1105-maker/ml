"""
============================================================
  Gradient Descent for Minimizing Prediction Error
  in a Machine Learning Model — Linear Regression
  Vector Calculus Project | 4th Semester
============================================================

This app trains a Linear Regression model ENTIRELY from scratch
using Gradient Descent — no sklearn, no shortcuts.

Model:  y_pred = w * x + b
Loss:   MSE = (1/n) * Σ (y_pred - y_actual)²
Update: w ← w - α * (∂Loss/∂w)
        b ← b - α * (∂Loss/∂b)
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os


st.set_page_config(
    page_title="Gradient Descent — Student Marks Predictor",
    page_icon="🎓",
    layout="wide",
)


st.markdown("""
<style>
    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'Georgia', serif;
    }
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] * {
        color: #c9d1d9 !important;
    }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 16px;
    }
    [data-testid="stMetricLabel"]  { color: #8b949e !important; font-size: 13px; }
    [data-testid="stMetricValue"]  { color: #58a6ff !important; font-size: 26px; }
    [data-testid="stMetricDelta"]  { color: #3fb950 !important; }

    /* ── Divider ── */
    hr { border-color: #21262d; }

    /* ── Section headers ── */
    h1 { color: #58a6ff !important; letter-spacing: -0.5px; }
    h2 { color: #79c0ff !important; }
    h3 { color: #a5d6ff !important; }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] { border: 1px solid #21262d; border-radius: 8px; }

    /* ── Info / success boxes ── */
    .info-box {
        background: #1c2a3a;
        border-left: 4px solid #58a6ff;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 14px;
        color: #c9d1d9;
    }
    .formula-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 14px 20px;
        font-family: 'Courier New', monospace;
        font-size: 13px;
        color: #79c0ff;
        line-height: 1.8;
        margin: 10px 0;
    }
    .badge {
        display: inline-block;
        background: #1f4e79;
        color: #58a6ff;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: bold;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)



def load_data(path: str = "student_scores.csv") -> pd.DataFrame:
    """
    Load the student dataset from CSV.
    Falls back to a synthetic dataset if the file is missing,
    so the app always works during development/demo.
    """
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        np.random.seed(42)
        hours = np.round(np.random.uniform(1, 10, 40), 1)
        noise = np.random.normal(0, 4, 40)
        marks = np.clip(7.5 * hours + 20 + noise, 20, 100).round(1)
        df = pd.DataFrame({"Hours": hours, "Marks": marks})
        st.warning(
            "⚠️  **student_scores.csv** not found — "
            "using a synthetic demo dataset. "
            "Place `student_scores.csv` in the same folder as `app.py` "
            "to use your real data.",
            icon="📂",
        )
    return df


def preprocess(df: pd.DataFrame):
    """
    Extracts feature (Hours) and target (Marks) as float arrays.

    Data preparation steps:
    1. X_raw: actual hours values used for display/visualization.
    2. X_norm: normalized feature used for training (zero mean, unit variance).
    3. Y: target values for model fitting.
    4. mu, sigma: normalization statistics reused for prediction.

    Normalization is necessary for iterative optimizers like gradient descent
    so parameter updates are stable and converge faster.
    """
    X_raw = df["Hours"].values.astype(float)
    Y     = df["Marks"].values.astype(float)

    mu    = X_raw.mean()
    sigma = X_raw.std()

    if sigma == 0:
        st.warning(
            "⚠️ Feature standard deviation is zero; using sigma=1 to avoid division by zero."
        )
        sigma = 1.0

    # Normalize features to zero mean and unit variance for stable gradient descent.
    X_norm = (X_raw - mu) / sigma

    return X_raw, X_norm, Y, mu, sigma



def predict(X: np.ndarray, w: float, b: float) -> np.ndarray:
    """
    Linear model forward pass.
    y_pred = w * X + b
    """
    return w * X + b


def mean_squared_error(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    # MSE measures average squared prediction error, penalizing large mistakes.
    """
    Mean Squared Error loss:
        MSE = (1/n) * Σ (y_pred_i - y_true_i)²

    MSE penalises large errors more than small ones (squared term),
    and is differentiable everywhere — perfect for gradient descent.
    """
    n = len(y_true)
    return (1 / n) * np.sum((y_pred - y_true) ** 2)


def compute_gradients(X: np.ndarray,
                      y_pred: np.ndarray,
                      y_true: np.ndarray) -> tuple[float, float]:
    # Gradients are partial derivatives of loss w.r.t. parameters, guiding updates.
    """
    Partial derivatives of MSE with respect to w and b.

    Calculus derivation:
        ∂MSE/∂w = (2/n) * Σ (y_pred - y_true) * x
        ∂MSE/∂b = (2/n) * Σ (y_pred - y_true)

    These gradients point in the direction of STEEPEST ASCENT.
    We subtract them to descend toward the minimum.

    - dw is slope sensitivity (how w should change)
    - db is intercept sensitivity (how b should change)
    """
    n = len(y_true)
    error = y_pred - y_true           # residual vector (pred - actual)

    dw = (2 / n) * np.dot(error, X)  # gradient for w
    db = (2 / n) * np.sum(error)     # gradient for b

    return dw, db


def gradient_descent(X: np.ndarray,
                     Y: np.ndarray,
                     learning_rate: float,
                     iterations: int) -> dict:
    """
    Full gradient descent training loop for Linear Regression.

    Algorithm (each iteration i):
        1. Forward pass  : y_pred = w·X + b
        2. Compute loss  : L = MSE(y_pred, Y)
        3. Backprop      : ∂L/∂w, ∂L/∂b
        4. Weight update : w ← w − α·(∂L/∂w)
                          b ← b − α·(∂L/∂b)

    WHY LOSS DECREASES:
        By moving w and b opposite to the gradient, we walk down
        the loss surface.  For a convex function (like MSE on a
        linear model) this is guaranteed to reach the global minimum.

    Returns final parameters and a history dictionary for visualization.
    """
    w, b = 0.0, 0.0

    history = {
        "w":    [w],
        "b":    [b],
        "loss": [mean_squared_error(predict(X, w, b), Y)],
    }

    for i in range(iterations):
        y_pred = predict(X, w, b)

        dw, db = compute_gradients(X, y_pred, Y)

        # Update weights using gradient descent: move opposite to gradient for minimization.
        w = w - learning_rate * dw
        b = b - learning_rate * db

        current_loss = mean_squared_error(predict(X, w, b), Y)
        history["w"].append(w)
        history["b"].append(b)
        history["loss"].append(current_loss)

    return w, b, history



DARK_BG   = "#0d1117"
PANEL_BG  = "#161b22"
GRID_COL  = "#21262d"
BLUE      = "#58a6ff"
GREEN     = "#3fb950"
ORANGE    = "#f78166"
PURPLE    = "#bc8cff"
TEAL      = "#39d0d8"
TEXT_MUTED = "#8b949e"

def apply_dark_style(ax):
    """Apply consistent dark-theme styling to a matplotlib axis."""
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.7, alpha=0.9)


def plot_regression(X_raw, Y, X_norm, w_final, b_final, mu, sigma):
    """
    Plot 1 — Scatter of actual data + fitted regression line.

    The line is drawn in the ORIGINAL (Hours) space by inverting
    the normalisation: x_original = x_norm * σ + μ
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark_style(ax)

    ax.scatter(X_raw, Y, color=TEAL, s=55, alpha=0.85,
               edgecolors="white", linewidths=0.4, zorder=5,
               label="Actual Student Data")

    x_norm_grid = np.linspace(X_norm.min() - 0.2, X_norm.max() + 0.2, 200)
    y_pred_grid  = predict(x_norm_grid, w_final, b_final)
    x_raw_grid   = x_norm_grid * sigma + mu          # inverse normalise

    ax.plot(x_raw_grid, y_pred_grid, color=ORANGE, linewidth=2.5,
            label=f"Fitted Line: Marks = {w_final:.2f}·X̃ + {b_final:.2f}", zorder=6)

    ax.set_xlabel("Study Hours", fontsize=11)
    ax.set_ylabel("Marks (%)", fontsize=11)
    ax.set_title("📊 Actual Data vs Regression Line", fontsize=13, pad=12)
    ax.legend(facecolor=PANEL_BG, labelcolor="white", fontsize=9,
              edgecolor=GRID_COL)
    plt.tight_layout()
    return fig


def plot_loss_curve(loss_history):
    """
    Plot 2 — MSE loss across training iterations.

    A healthy loss curve: steep early drop → gradual flattening.
    If it explodes upward, the learning rate is too large.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark_style(ax)

    iters = list(range(len(loss_history)))

    ax.plot(iters, loss_history, color=PURPLE, linewidth=2.5, zorder=5)
    ax.fill_between(iters, loss_history, alpha=0.12, color=PURPLE)
    ax.scatter(iters, loss_history, color=BLUE, s=18, zorder=6, alpha=0.7)

    ax.annotate(f"Start\nMSE={loss_history[0]:.1f}",
                xy=(0, loss_history[0]),
                xytext=(len(iters)*0.08, loss_history[0]*0.92),
                color=ORANGE, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1))
    ax.annotate(f"End\nMSE={loss_history[-1]:.1f}",
                xy=(iters[-1], loss_history[-1]),
                xytext=(iters[-1]*0.75, loss_history[-1] + loss_history[0]*0.1),
                color=GREEN, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1))

    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Mean Squared Error (MSE)", fontsize=11)
    ax.set_title("📉 Loss vs Iterations — Gradient Descent Convergence", fontsize=13, pad=12)
    ax.legend(handles=[
        plt.Line2D([0], [0], color=PURPLE, linewidth=2, label="MSE Loss"),
    ], facecolor=PANEL_BG, labelcolor="white", fontsize=9, edgecolor=GRID_COL)
    plt.tight_layout()
    return fig


def plot_weight_evolution(history):
    """
    Plot 3 — How w and b change over iterations.

    Watching both weights converge shows the optimiser finding
    the best-fit line step by step.
    """
    fig, (ax_w, ax_b) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor(DARK_BG)

    iters = list(range(len(history["w"])))

    for ax, key, color, label in [
        (ax_w, "w", BLUE,   "Weight  w  (slope)"),
        (ax_b, "b", GREEN,  "Bias  b  (intercept)"),
    ]:
        apply_dark_style(ax)
        ax.plot(iters, history[key], color=color, linewidth=2.2, zorder=5)
        ax.fill_between(iters, history[key], alpha=0.10, color=color)
        ax.scatter(iters, history[key], color=color, s=15, zorder=6, alpha=0.65)
        ax.set_xlabel("Iteration", fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(f"Evolution of  {key}  over Training", fontsize=12, pad=10)
        ax.legend(handles=[
            plt.Line2D([0], [0], color=color, linewidth=2, label=label)
        ], facecolor=PANEL_BG, labelcolor="white", fontsize=8, edgecolor=GRID_COL)

    plt.tight_layout()
    return fig



st.sidebar.image(
    "https://img.icons8.com/external-flaticons-flat-flat-icons/64/external-machine-learning-"
    "data-analytics-flaticons-flat-flat-icons-2.png",
    width=60,
)
st.sidebar.title("⚙️  Model Parameters")
st.sidebar.markdown("---")

learning_rate = st.sidebar.slider(
    "📐 Learning Rate (α)",
    min_value=0.001, max_value=0.99,
    value=0.1, step=0.001,
    help="Controls how large each gradient descent step is. "
         "Too large → diverges. Too small → slow convergence.",
)

iterations = st.sidebar.slider(
    "🔁 Iterations",
    min_value=10, max_value=150,
    value=30, step=10,
    help="Number of times the weight update rule is applied.",
)

table_rows = st.sidebar.slider(
    "📋 Rows in Iteration Table",
    min_value=5, max_value=50,
    value=20, step=5,
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div class='formula-box'>
<b>Model</b><br>
ŷ = w·x + b<br><br>
<b>Loss (MSE)</b><br>
L = (1/n) Σ(ŷ - y)²<br><br>
<b>Gradients</b><br>
∂L/∂w = (2/n) Σ(ŷ-y)·x<br>
∂L/∂b = (2/n) Σ(ŷ-y)<br><br>
<b>Update Rule</b><br>
w ← w − α·(∂L/∂w)<br>
b ← b − α·(∂L/∂b)
</div>
""", unsafe_allow_html=True)



st.markdown("""
<h1 style='margin-bottom:2px'>
    🎓 Gradient Descent — Student Marks Predictor
</h1>
<p style='color:#8b949e; font-size:15px; margin-top:0'>
    <span class='badge'>Vector Calculus</span>
    <span class='badge'>4th Semester Project</span>
    &nbsp; Linear Regression trained entirely from scratch using Gradient Descent
</p>
""", unsafe_allow_html=True)

st.markdown("""

The goal is to predict student exam marks from study hours using a linear model. We fit the model by minimising the prediction error (Mean Squared Error) using gradient descent. This demonstrates how iterative optimization helps machine learning models improve prediction accuracy in a reproducible way.
""", unsafe_allow_html=True)

st.markdown("---")


df = load_data("student_scores.csv")
X_raw, X_norm, Y, mu, sigma = preprocess(df)

with st.expander("📂  Preview Dataset  (click to expand)", expanded=False):
    col_l, col_r = st.columns([2, 3])
    with col_l:
        st.dataframe(df.head(20), use_container_width=True)
    with col_r:
        st.markdown(f"""
        <div class='info-box'>
        <b>Dataset Summary</b><br><br>
        🔢 Rows &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; : <b>{len(df)}</b><br>
        📚 Feature &nbsp;&nbsp; : Hours studied (X)<br>
        🎯 Target &nbsp;&nbsp;&nbsp; : Marks scored (Y)<br>
        📊 X̄ Hours &nbsp;&nbsp; : <b>{df['Hours'].mean():.2f}</b><br>
        📊 Ȳ Marks &nbsp;&nbsp; : <b>{df['Marks'].mean():.2f}</b><br>
        📐 X std &nbsp;&nbsp;&nbsp;&nbsp; : <b>{df['Hours'].std():.2f}</b><br>
        📐 Y std &nbsp;&nbsp;&nbsp;&nbsp; : <b>{df['Marks'].std():.2f}</b>
        </div>
        <div class='info-box'>
        Feature normalisation is applied before training:<br>
        x̃ = (x − μ) / σ<br>
        This ensures gradient descent converges efficiently
        regardless of the scale of the input feature.
        </div>
        """, unsafe_allow_html=True)

st.markdown("""

Feature normalization rescales the input feature to mean 0 and standard deviation 1:

- x̃ = (x - μ) / σ
- μ is the mean of Hours
- σ is the standard deviation of Hours

This ensures gradient updates have consistent scale, converges faster, and avoids unstable large updates when scales differ.
""", unsafe_allow_html=True)

st.markdown("""

- Model: ŷ = w·x + b
- Loss: MSE = (1/n) Σ(ŷ - y)²
- Gradients:
  - ∂L/∂w = (2/n) Σ (ŷ - y) · x
  - ∂L/∂b = (2/n) Σ (ŷ - y)
- Update rule:
  - w ← w − α·∂L/∂w
  - b ← b − α·∂L/∂b
""", unsafe_allow_html=True)

st.markdown("""

The model is trained using normalized input (x̃) for numerical stability and faster convergence. However, the equation ŷ = w·x + b is shown in terms of original input (x) for interpretability. Visualizations and predictions are displayed in the original scale.
""", unsafe_allow_html=True)

st.markdown("""

Gradient descent minimizes the loss function by following the direction of the steepest decrease, determined by the gradient (vector of partial derivatives). This iterative process is a fundamental application of vector calculus, where derivatives guide optimization toward the minimum.
""", unsafe_allow_html=True)

st.markdown("---")


with st.spinner("⚙️  Running gradient descent…"):
    w_final, b_final, history = gradient_descent(
        X_norm, Y, learning_rate, iterations
    )

st.write("Current Loss:", history["loss"][-1])


initial_loss  = history["loss"][0]
final_loss    = history["loss"][-1]
loss_reduction = initial_loss - final_loss
pct_reduction  = (loss_reduction / initial_loss * 100) if initial_loss > 0 else 0

st.markdown("### 📊 Training Results")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("🔴 Initial MSE",  f"{initial_loss:.4f}")
m2.metric("🟢 Final MSE",   f"{final_loss:.4f}",
          delta=f"−{loss_reduction:.4f}", delta_color="normal")
m3.metric("📉 Loss Reduced", f"{pct_reduction:.1f}%")
m4.metric("⚖️  Final Weight w", f"{w_final:.4f}")
m5.metric("📌 Final Bias b",   f"{b_final:.4f}")

st.markdown("---")


if final_loss > initial_loss:
    st.error(
        "🚨 **Loss INCREASED** — the learning rate is too large. "
        "The optimiser is overshooting the minimum. "
        "Try reducing α in the sidebar.",
        icon="⚠️",
    )
elif pct_reduction < 5:
    st.warning(
        "⚡ **Minimal loss reduction** — try increasing the number of "
        "iterations or the learning rate.",
        icon="💡",
    )
else:
    st.success(
        f"✅ **Gradient descent converged well!** "
        f"MSE dropped by {pct_reduction:.1f}% "
        f"from {initial_loss:.2f} → {final_loss:.2f}.",
        icon="🎉",
    )


st.markdown("### 📈 Visualisations")

tab1, tab2, tab3 = st.tabs([
    "  📊 Regression Line  ",
    "  📉 Loss Curve  ",
    "  ⚖️  Weight Evolution  ",
])

with tab1:
    st.markdown("""
    <div class='info-box'>
    The <b>teal dots</b> are actual student records.
    The <b>orange line</b> is the linear regression line the model has learned:
    it minimises the total squared distance between predictions and actual marks.
    </div>
    """, unsafe_allow_html=True)
    fig1 = plot_regression(X_raw, Y, X_norm, w_final, b_final, mu, sigma)
    st.pyplot(fig1, use_container_width=True)

with tab2:
    st.markdown("""
    <div class='info-box'>
    Each point on this curve is the MSE after one weight update.
    The steep early drop shows gradient descent making large corrections;
    the curve flattens as the model approaches the optimal weights.
    <b>A smoothly decreasing curve confirms the learning rate is appropriate.</b>
    </div>
    """, unsafe_allow_html=True)
    fig2 = plot_loss_curve(history["loss"])
    st.pyplot(fig2, use_container_width=True)

with tab3:
    st.markdown("""
    <div class='info-box'>
    Watch how <b>w</b> (slope) and <b>b</b> (intercept) evolve from 0
    toward their optimal values.  Both converge as the model learns the
    best-fit linear relationship between study hours and marks.
    </div>
    """, unsafe_allow_html=True)
    fig3 = plot_weight_evolution(history)
    st.pyplot(fig3, use_container_width=True)

st.markdown("---")


st.markdown("### 🔁 Before vs After Training")

initial_predictions = predict(X_norm, 0.0, 0.0)
final_predictions = predict(X_norm, w_final, b_final)

before_after_df = pd.DataFrame({
    "Hours": X_raw,
    "Actual Marks": Y,
    "Predicted (Before)": np.round(initial_predictions, 2),
    "Predicted (After)": np.round(final_predictions, 2),
})

initial_mse = mean_squared_error(initial_predictions, Y)
final_mse = mean_squared_error(final_predictions, Y)

st.markdown(f"""
<div class='info-box'>
- Initial MSE (starting model): **{initial_mse:.3f}**
- Final MSE (trained model): **{final_mse:.3f}**
- Reduction: **{initial_mse - final_mse:.3f}**
</div>
""", unsafe_allow_html=True)

st.dataframe(before_after_df.head(20), use_container_width=True)

st.markdown("""
<div class='info-box'>
Initially, weights are zero (w=0, b=0), so the model predicts 0 for all inputs. This represents the untrained state. As gradient descent updates the weights iteratively, predictions become closer to actual values, demonstrating the learning process.
</div>
""", unsafe_allow_html=True)

st.markdown("---")


st.markdown("### 📋 Step-by-Step Iteration Log")
st.markdown("""
<div class='info-box'>
This table shows how <b>w</b>, <b>b</b>, and <b>MSE loss</b> change
with each gradient descent iteration.  Notice the loss column decreasing
monotonically (for a valid learning rate) — this is gradient descent working.
</div>
""", unsafe_allow_html=True)

n_rows = min(table_rows + 1, len(history["loss"]))
log_df = pd.DataFrame({
    "Iteration": list(range(n_rows)),
    "Weight  w": [round(v, 6) for v in history["w"][:n_rows]],
    "Bias  b":   [round(v, 6) for v in history["b"][:n_rows]],
    "MSE Loss":  [round(v, 6) for v in history["loss"][:n_rows]],
    "Δ Loss":    [0.0] + [
        round(history["loss"][i] - history["loss"][i-1], 6)
        for i in range(1, n_rows)
    ],
})

st.dataframe(
    log_df.style
        .background_gradient(subset=["MSE Loss"], cmap="RdYlGn_r")
        .format(precision=6),
    use_container_width=True,
    height=min(35 * n_rows + 40, 600),
)

st.markdown("---")


st.markdown("### 🔮 Make a Prediction")
st.markdown("""
<div class='info-box'>
Enter any study hours value and the trained model will predict
the expected marks using the learnt weights w and b.
</div>
""", unsafe_allow_html=True)

pred_col, res_col = st.columns([1, 1])
with pred_col:
    hours_input = st.number_input(
        "📚 Study Hours",
        min_value=0.0, max_value=24.0,
        value=5.0, step=0.5,
    )

x_norm_input = (hours_input - mu) / sigma
predicted_marks = predict(x_norm_input, w_final, b_final)
predicted_marks = float(np.clip(predicted_marks, 0, 100))

with res_col:
    st.metric(
        label=f"🎯 Predicted Marks for {hours_input} hours of study",
        value=f"{predicted_marks:.1f} / 100",
    )

st.markdown("---")

st.markdown("### 🧪 Result Analysis")

st.markdown("""
- Loss decreased from the initial to final state, indicating the model learned from data.
- The final regression line visibly fits the student marks distribution better than the initial flat model.
- Gradient descent iteratively adjusted w and b to reduce prediction error and converge toward optimum parameters.
- The monotonic decrease in loss confirms successful convergence of gradient descent toward optimal parameters.
""", unsafe_allow_html=True)

st.markdown("""
### ⚠️ Limitations

- Linear regression assumes a straight-line relationship between study hours and marks; this may not hold in all cases.
- Real-world student performance is influenced by many factors (sleep, teaching quality, prior knowledge), so linear model gives only an approximation.
- Small dataset size reduces model stability for extrapolation and can limit generalisation to unseen patterns.
""", unsafe_allow_html=True)

st.markdown("""
<hr>
<p style='text-align:center; color:#8b949e; font-size:13px'>
    Vector Calculus Project - 4th Semester | 
    Linear Regression via Gradient Descent | 
    Built with Streamlit & NumPy
</p>
""", unsafe_allow_html=True)