import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


st.set_page_config(page_title="Decision Tree Hyperparameter Visualization", layout="wide")

st.title("Decision Tree Hyperparameter Visualization")
st.write(
    "Interactively tune Decision Tree hyperparameters and see how the decision boundary "
    "and tree structure change."
)

# Sidebar controls
st.sidebar.header("Controls")
dataset_name = st.sidebar.selectbox("Dataset", ["moons", "circles", "blobs"])
splitter = st.sidebar.selectbox("splitter", ["best", "random"])
max_depth = st.sidebar.slider("max_depth", min_value=1, max_value=30, value=5, step=1)
min_samples_split = st.sidebar.slider(
    "min_samples_split", min_value=2, max_value=50, value=2, step=1
)
min_samples_leaf = st.sidebar.slider(
    "min_samples_leaf", min_value=1, max_value=50, value=1, step=1
)
max_features = st.sidebar.slider(
    "max_features", min_value=0.1, max_value=1.0, value=1.0, step=0.05
)

use_max_leaf_nodes = st.sidebar.checkbox("Use max_leaf_nodes", value=False)
max_leaf_nodes = st.sidebar.slider(
    "max_leaf_nodes", min_value=2, max_value=200, value=30, step=1
)

min_impurity_decrease = st.sidebar.slider(
    "min_impurity_decrease",
    min_value=0.0,
    max_value=0.5,
    value=0.0,
    step=0.001,
    format="%.3f",
)

# Extra usability controls
st.sidebar.markdown("---")
n_samples = st.sidebar.slider("n_samples", min_value=200, max_value=1500, value=600, step=50)
test_size = st.sidebar.slider("test_size", min_value=0.1, max_value=0.5, value=0.3, step=0.05)
random_state = st.sidebar.number_input("random_state", min_value=0, max_value=9999, value=42, step=1)


def make_dataset(name: str, samples: int, seed: int):
    """Generate a 2D classification dataset for visualization."""
    if name == "moons":
        return make_moons(n_samples=samples, noise=0.35, random_state=seed)
    if name == "circles":
        return make_circles(n_samples=samples, noise=0.35, factor=0.5, random_state=seed)
    return make_blobs(n_samples=samples, centers=3, cluster_std=1.5, random_state=seed)


X, y = make_dataset(dataset_name, n_samples, int(random_state))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=int(random_state),
    stratify=y,
)

clf = DecisionTreeClassifier(
    splitter=splitter,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    max_features=max_features,
    max_leaf_nodes=max_leaf_nodes if use_max_leaf_nodes else None,
    min_impurity_decrease=min_impurity_decrease,
    random_state=int(random_state),
)
clf.fit(X_train, y_train)

train_acc = accuracy_score(y_train, clf.predict(X_train))
test_acc = accuracy_score(y_test, clf.predict(X_test))

# Accuracy metrics
metric_col1, metric_col2 = st.columns(2)
metric_col1.metric("Train Accuracy", f"{train_acc:.3f}")
metric_col2.metric("Test Accuracy", f"{test_acc:.3f}")

# Create mesh for decision boundary
x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300),
)
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Layout for plots
plot_col1, plot_col2 = st.columns([1, 1])

with plot_col1:
    st.subheader("Decision Boundary")
    fig_boundary, ax_boundary = plt.subplots(figsize=(7, 6))
    ax_boundary.contourf(xx, yy, Z, alpha=0.35, cmap=plt.cm.RdYlBu)

    train_scatter = ax_boundary.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train,
        cmap=plt.cm.RdYlBu,
        edgecolors="k",
        s=35,
        label="Train",
    )
    ax_boundary.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=y_test,
        cmap=plt.cm.RdYlBu,
        edgecolors="k",
        s=65,
        marker="^",
        label="Test",
    )

    ax_boundary.set_xlabel("Feature 1")
    ax_boundary.set_ylabel("Feature 2")
    ax_boundary.set_title("Decision Regions with Train/Test Samples")
    ax_boundary.legend(loc="upper right")

    # Only add a colorbar once for class labels
    if len(np.unique(y)) <= 10:
        fig_boundary.colorbar(train_scatter, ax=ax_boundary, label="Class")

    st.pyplot(fig_boundary, use_container_width=True)

with plot_col2:
    st.subheader("Decision Tree Structure")

    # Figure size scales with max_depth to keep labels readable
    tree_fig_height = max(6, min(18, 1.2 * max_depth + 4))
    fig_tree, ax_tree = plt.subplots(figsize=(14, tree_fig_height))
    plot_tree(
        clf,
        filled=True,
        rounded=True,
        feature_names=["Feature 1", "Feature 2"],
        class_names=[str(cls) for cls in clf.classes_],
        ax=ax_tree,
        fontsize=8,
    )
    ax_tree.set_title("Learned Decision Tree")
    st.pyplot(fig_tree, use_container_width=True)

st.caption(
    "Tip: Lower max_depth and higher min_samples_leaf generally produce smoother boundaries "
    "and a less complex tree."
)
