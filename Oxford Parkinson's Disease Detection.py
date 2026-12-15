import os
import glob
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

from sklearn.linear_model import LogisticRegression, SGDClassifier, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, BisectingKMeans
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, f1_score,
                             roc_auc_score, log_loss, ConfusionMatrixDisplay, RocCurveDisplay,
                             precision_recall_curve, silhouette_score, adjusted_rand_score)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

RANDOM_STATE = 42
SKF5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

def load_parkinsons():
    candidates = glob.glob("*parkinson*.csv") + glob.glob("*parkinson*.data") + glob.glob("data/*parkinson*.*")
    matches = [f for f in candidates if f.lower().endswith((".csv", ".data"))]
    if matches:
        return pd.read_csv(matches[0])
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
    return pd.read_csv(url)

def scaled(model):
    return make_pipeline(StandardScaler(), model)

section("1. DATASET OVERVIEW & MULTICOLLINEARITY (VIF)")
df_raw = load_parkinsons()
df = df_raw.drop(columns=["name"], errors="ignore").drop_duplicates().reset_index(drop=True)

TARGET = "status"
FEATURES = [c for c in df.columns if c != TARGET]

print("Dataset shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Class balance:", df[TARGET].value_counts(normalize=True).round(3).to_dict())

X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

vif_vals = {}
for col in FEATURES:
    others = [c for c in FEATURES if c != col]
    r2 = LinearRegression().fit(X_train[others], X_train[col]).score(X_train[others], X_train[col])
    vif_vals[col] = 1.0 / max(1.0 - r2, 1e-12)

vif = pd.Series(vif_vals, name="VIF").sort_values(ascending=False)
print("\nTop 10 Features by VIF:")
print(vif.head(10).round(1).to_frame())

section("2. LAB 6: LOGISTIC REGRESSION, SCALING, REGULARIZATION & THRESHOLD TUNING")
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train)

curves = {}
for use_scale in [False, True]:
    sc = StandardScaler().fit(X_fit) if use_scale else None
    A_tr = sc.transform(X_fit) if use_scale else X_fit.to_numpy()
    A_va = sc.transform(X_val) if use_scale else X_val.to_numpy()
    clf = SGDClassifier(loss="log_loss", learning_rate="optimal", random_state=RANDOM_STATE)
    losses = []
    for _ in range(40):
        clf.partial_fit(A_tr, y_fit, classes=[0, 1])
        losses.append(log_loss(y_val, np.clip(clf.predict_proba(A_va)[:, 1], 1e-7, 1 - 1e-7)))
    curves["With StandardScaler" if use_scale else "Without Scaling"] = losses

plt.figure(figsize=(8, 4))
for label, losses in curves.items():
    plt.plot(range(1, 41), losses, marker="o", ms=3, label=label)
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Validation Log-Loss")
plt.title("Lab 6: Effect of Feature Scaling on SGD Logistic Regression")
plt.legend()
plt.tight_layout()
plt.savefig("lab6_sgd_scaling.png", dpi=150)

grid_lr = GridSearchCV(
    scaled(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
    [{"logisticregression__solver": ["lbfgs"], "logisticregression__penalty": ["l2"], "logisticregression__C": np.logspace(-3, 2, 11)},
     {"logisticregression__solver": ["liblinear"], "logisticregression__penalty": ["l1"], "logisticregression__C": np.logspace(-3, 2, 11)}],
    cv=SKF5, scoring="roc_auc", n_jobs=1
).fit(X_train, y_train)

best_lr = grid_lr.best_estimator_
val_lr = clone(best_lr).fit(X_fit, y_fit)
prec, rec, thr = precision_recall_curve(y_val, val_lr.predict_proba(X_val)[:, 1])
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
best_thr = float(thr[np.argmax(f1s)])

lr_variants = {
    "Tuned LR (threshold 0.50)": (best_lr, 0.50),
    f"Tuned LR (optimal val threshold {best_thr:.2f})": (best_lr, best_thr),
    "Balanced LR (class_weight='balanced')": (
        scaled(LogisticRegression(max_iter=5000, class_weight="balanced",
                                  C=grid_lr.best_params_["logisticregression__C"],
                                  random_state=RANDOM_STATE)).fit(X_train, y_train), 0.50
    ),
}

lr_rows = []
for name, (mdl, t) in lr_variants.items():
    p = mdl.predict_proba(X_test)[:, 1]
    yhat = (p >= t).astype(int)
    lr_rows.append({
        "Setting": name,
        "Accuracy": accuracy_score(y_test, yhat),
        "Balanced Acc": balanced_accuracy_score(y_test, yhat),
        "Recall (Sensitivity)": recall_score(y_test, yhat),
        "Specificity": recall_score(y_test, yhat, pos_label=0),
        "F1": f1_score(y_test, yhat),
        "ROC-AUC": roc_auc_score(y_test, p)
    })
print("\nLogistic Regression Variants:")
print(pd.DataFrame(lr_rows).set_index("Setting").round(4))

std_coefs = pd.Series(best_lr.named_steps["logisticregression"].coef_[0], index=FEATURES)
odds_ratios = pd.DataFrame({"Std Log-Odds": std_coefs, "Odds Ratio (per 1 SD)": np.exp(std_coefs)}).sort_values("Odds Ratio (per 1 SD)", ascending=False)
print("\nStandardized Coefficients & Odds Ratios:")
print(odds_ratios.round(4))

section("3. LAB 7: DECISION TREES, PRE/POST-PRUNING & DECISION PATH")
asm_rows = []
for f in FEATURES:
    stump_g = DecisionTreeClassifier(max_depth=1, criterion="gini", random_state=RANDOM_STATE).fit(X_train[[f]], y_train)
    tg = stump_g.tree_
    wg = (tg.n_node_samples[tg.children_left[0]] * tg.impurity[tg.children_left[0]] +
          tg.n_node_samples[tg.children_right[0]] * tg.impurity[tg.children_right[0]]) / tg.n_node_samples[0]
    asm_rows.append({"Feature": f, "Threshold": tg.threshold[0], "Weighted Gini": wg})

asm_df = pd.DataFrame(asm_rows).set_index("Feature")
asm_df["Mutual Info (bits)"] = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE) / np.log(2)
print("\nTop 8 Root Split Features (Gini & Mutual Info):")
print(asm_df.sort_values("Weighted Gini").head(8).round(4))

grid_dt = GridSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5, None],
     "min_samples_leaf": [1, 3, 5, 10], "class_weight": [None, "balanced"]},
    cv=SKF5, scoring="roc_auc", n_jobs=1
).fit(X_train, y_train)

path = DecisionTreeClassifier(random_state=RANDOM_STATE).cost_complexity_pruning_path(X_train, y_train)
alphas = path.ccp_alphas[:-1] if len(path.ccp_alphas) > 1 else path.ccp_alphas
alpha_scores = [cross_val_score(DecisionTreeClassifier(random_state=RANDOM_STATE, ccp_alpha=a), X_train, y_train, cv=SKF5, scoring="roc_auc").mean() for a in alphas]
best_alpha = float(alphas[int(np.argmax(alpha_scores))])

dt_models = {
    "Unpruned Tree": DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_train, y_train),
    "Pre-pruned Tree (GridSearch)": clone(grid_dt.best_estimator_).fit(X_train, y_train),
    f"Post-pruned Tree (ccp_alpha={best_alpha:.4f})": DecisionTreeClassifier(random_state=RANDOM_STATE, ccp_alpha=best_alpha).fit(X_train, y_train),
}

dt_rows = []
for name, m in dt_models.items():
    p = m.predict(X_test)
    proba = m.predict_proba(X_test)[:, 1]
    dt_rows.append({
        "Model": name, "Depth": m.get_depth(), "Leaves": m.get_n_leaves(),
        "Train Acc": m.score(X_train, y_train), "Test Acc": accuracy_score(y_test, p),
        "Test F1": f1_score(y_test, p), "Test ROC-AUC": roc_auc_score(y_test, proba)
    })
print("\nDecision Tree Pruning Comparison:")
print(pd.DataFrame(dt_rows).set_index("Model").round(4))

final_dt = dt_models["Pre-pruned Tree (GridSearch)"]
plt.figure(figsize=(18, 8))
plot_tree(final_dt, feature_names=FEATURES, class_names=["Healthy", "Parkinsons"], filled=True, rounded=True, fontsize=8)
plt.title("Lab 7: Pre-Pruned Decision Tree for Parkinson's Detection")
plt.tight_layout()
plt.savefig("lab7_decision_tree.png", dpi=150)

sample_patient = X_test.iloc[[0]]
t = final_dt.tree_
print(f"\nDecision path for test patient 0 (actual status = {y_test.iloc[0]}):")
for node in final_dt.decision_path(sample_patient).indices:
    if t.children_left[node] == -1:
        counts = t.value[node][0]
        print(f"  LEAF {node}: class counts = {counts.astype(int)} -> predicted = {int(np.argmax(counts))}")
    else:
        feat = FEATURES[t.feature[node]]
        val = sample_patient.iloc[0][feat]
        op = "<=" if val <= t.threshold[node] else ">"
        print(f"  Node {node}: {feat} ({val:.4f}) {op} {t.threshold[node]:.4f}")

section("4. LAB 8: UNSUPERVISED CLUSTERING & KNN CLASSIFICATION")
X_scaled_all = StandardScaler().fit_transform(X)

k_metrics = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_scaled_all)
    k_metrics.append({
        "K": k, "Inertia": km.inertia_,
        "Silhouette": silhouette_score(X_scaled_all, km.labels_),
        "ARI vs True Status": adjusted_rand_score(y, km.labels_)
    })
print("\nK-Means Sweep (K=2..8):")
print(pd.DataFrame(k_metrics).set_index("K").round(4))

cluster_algos = {
    "K-Means (K=2)": KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE),
    "Agglomerative Ward (K=2)": AgglomerativeClustering(n_clusters=2, linkage="ward"),
    "Bisecting K-Means (K=2)": BisectingKMeans(n_clusters=2, random_state=RANDOM_STATE),
    "Gaussian Mixture (K=2)": GaussianMixture(n_components=2, random_state=RANDOM_STATE),
    "DBSCAN (eps=3.5)": DBSCAN(eps=3.5, min_samples=5),
}

clust_rows = []
for name, algo in cluster_algos.items():
    labels = algo.fit_predict(X_scaled_all)
    n_cl = len(set(labels)) - (1 if -1 in labels else 0)
    sil = silhouette_score(X_scaled_all, labels) if n_cl > 1 else np.nan
    clust_rows.append({"Algorithm": name, "Clusters Found": n_cl, "Silhouette": sil, "ARI vs Status": adjusted_rand_score(y, labels)})
print("\nClustering Algorithms Comparison:")
print(pd.DataFrame(clust_rows).set_index("Algorithm").round(4))

pca2 = PCA(n_components=2).fit_transform(X_scaled_all)
km2_labels = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE).fit_predict(X_scaled_all)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(pca2[:, 0], pca2[:, 1], c=km2_labels, cmap="coolwarm", s=35, edgecolors="k")
axes[0].set_title("Lab 8: K-Means Clusters (K=2) in PCA Space")
axes[1].scatter(pca2[:, 0], pca2[:, 1], c=y, cmap="coolwarm", s=35, edgecolors="k")
axes[1].set_title("Lab 8: Actual Parkinson's Status in PCA Space")
plt.tight_layout()
plt.savefig("lab8_pca_clusters.png", dpi=150)

grid_knn = GridSearchCV(
    scaled(KNeighborsClassifier()),
    {"kneighborsclassifier__n_neighbors": list(range(1, 26, 2)),
     "kneighborsclassifier__weights": ["uniform", "distance"],
     "kneighborsclassifier__metric": ["euclidean", "manhattan", "cosine"]},
    cv=SKF5, scoring="roc_auc", n_jobs=1
).fit(X_train, y_train)

knn_sel = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=10)),
                    ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan"))])

knn_comp = []
for name, m in [("KNN (Unscaled, K=5)", KNeighborsClassifier(n_neighbors=5)),
                ("KNN (Tuned, All 22 Features)", grid_knn.best_estimator_),
                ("KNN (Top 10 Selected Features)", knn_sel)]:
    cv_auc = cross_val_score(m, X_train, y_train, cv=SKF5, scoring="roc_auc").mean()
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    knn_comp.append({"Model": name, "CV ROC-AUC": cv_auc, "Test Acc": accuracy_score(y_test, p),
                     "Test F1": f1_score(y_test, p), "Test ROC-AUC": roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])})
print("\nKNN Feature Scaling & Selection Comparison:")
print(pd.DataFrame(knn_comp).set_index("Model").round(4))

section("5. LAB 9: ENSEMBLE LEARNING & FINAL BENCHMARK")
class SimpleMixtureOfExperts(BaseEstimator, ClassifierMixin):
    def __init__(self, n_experts=3, expert=None, gate=None, random_state=0):
        self.n_experts = n_experts
        self.expert = expert
        self.gate = gate
        self.random_state = random_state

    def fit(self, X, y):
        X_arr, y_arr = np.asarray(X, float), np.asarray(y)
        self.scaler_ = StandardScaler().fit(X_arr)
        Z = self.scaler_.transform(X_arr)
        self.partition_ = KMeans(n_clusters=self.n_experts, n_init=10, random_state=self.random_state).fit(Z)
        region = self.partition_.labels_
        base_expert = self.expert if self.expert is not None else LogisticRegression(max_iter=2000)
        base_gate = self.gate if self.gate is not None else MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=self.random_state)
        self.experts_ = []
        for r in range(self.n_experts):
            mask = region == r
            if len(np.unique(y_arr[mask])) < 2:
                self.experts_.append(DummyClassifier(strategy="most_frequent").fit(Z[mask], y_arr[mask]))
            else:
                self.experts_.append(clone(base_expert).fit(Z[mask], y_arr[mask]))
        self.gate_ = clone(base_gate).fit(Z, region)
        self.classes_ = np.unique(y_arr)
        return self

    def expert_probas(self, X):
        Z = self.scaler_.transform(np.asarray(X, float))
        out = []
        for e in self.experts_:
            p = np.zeros((len(Z), len(self.classes_)))
            p[:, np.searchsorted(self.classes_, e.classes_)] = e.predict_proba(Z)
            out.append(p)
        return np.stack(out, axis=1)

    def predict_proba(self, X):
        gate_w = self.gate_.predict_proba(self.scaler_.transform(np.asarray(X, float)))
        return np.einsum("ne,nec->nc", gate_w, self.expert_probas(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

base_learners = [
    ("lr", scaled(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))),
    ("knn", scaled(KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan"))),
    ("tree", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
    ("nb", GaussianNB()),
    ("svm", scaled(SVC(probability=True, random_state=RANDOM_STATE))),
]

preds_hold = {n: clone(m).fit(X_fit, y_fit).predict(X_val) for n, m in base_learners}
disagree = pd.DataFrame([[np.mean(preds_hold[a] != preds_hold[b]) for b in preds_hold] for a in preds_hold],
                        index=list(preds_hold), columns=list(preds_hold))
plt.figure(figsize=(6.5, 5))
sns.heatmap(disagree, annot=True, fmt=".2f", cmap="Oranges")
plt.title("Lab 9: Pairwise Disagreement (Diversity) Among Base Classifiers")
plt.tight_layout()
plt.savefig("lab9_diversity_heatmap.png", dpi=150)

all_models = {
    "Logistic Regression": scaled(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    "KNN (Tuned)": scaled(KNeighborsClassifier(n_neighbors=7, weights="distance", metric="manhattan")),
    "Decision Tree (Pruned)": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "Naive Bayes": GaussianNB(),
    "SVM (RBF)": scaled(SVC(probability=True, random_state=RANDOM_STATE)),
    "Hard Voting": VotingClassifier(base_learners, voting="hard", n_jobs=1),
    "Soft Voting": VotingClassifier(base_learners, voting="soft", n_jobs=1),
    "Bagging (100 Trees)": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, oob_score=True, random_state=RANDOM_STATE, n_jobs=1),
    "Random Forest (200)": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
    "Extra Trees (200)": ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
    "AdaBoost (200 Stumps)": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, learning_rate=0.5, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=False, random_state=RANDOM_STATE),
    "Stacking (KNN+LR+SVM+RF -> LR)": StackingClassifier(
        base_learners + [("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))],
        final_estimator=LogisticRegression(), cv=5, n_jobs=1
    ),
    "Mixture of Experts (3 Experts)": SimpleMixtureOfExperts(n_experts=3, random_state=RANDOM_STATE),
}

final_rows, fitted_models = [], {}
for name, model in all_models.items():
    cv_acc = cross_val_score(clone(model), X_train, y_train, cv=SKF5, scoring="accuracy").mean()
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_t = time.perf_counter() - t0
    fitted_models[name] = model
    pred = model.predict(X_test)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) if hasattr(model, "predict_proba") else np.nan
    final_rows.append({
        "Model": name, "5-Fold CV Acc": cv_acc, "Test Acc": accuracy_score(y_test, pred),
        "Test Balanced Acc": balanced_accuracy_score(y_test, pred), "Test F1": f1_score(y_test, pred),
        "Test ROC-AUC": auc, "Fit Time (s)": fit_t
    })

final_table = pd.DataFrame(final_rows).set_index("Model").sort_values("Test ROC-AUC", ascending=False)
print("\nFinal Model Comparison (Sorted by Test ROC-AUC):")
print(final_table.round(4))

best_model_name = final_table.index[0]
best_model = fitted_models[best_model_name]
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(y_test, best_model.predict(X_test), display_labels=["Healthy", "Parkinsons"], cmap="Blues", ax=axes[0])
axes[0].set_title(f"Best Model: {best_model_name}")
for m_name in dict.fromkeys([best_model_name, "Random Forest (200)", "Gradient Boosting", "Logistic Regression"]):
    RocCurveDisplay.from_predictions(y_test, fitted_models[m_name].predict_proba(X_test)[:, 1], ax=axes[1], name=m_name)
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_title("Lab 9: ROC Curves on Parkinson's Test Set")
plt.tight_layout()
plt.savefig("lab9_roc_confusion.png", dpi=150)

print("\nAll 5 plots saved as PNG files in the current directory.")
plt.show()