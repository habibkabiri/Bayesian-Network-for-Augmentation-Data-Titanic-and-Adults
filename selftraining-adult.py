# -*- coding: utf-8 -*-
"""
Created on Sun Oct 19 23:52:02 2025

@author: ELITE X2

"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# 1) Load Adult dataset
# ----------------------------
adult = fetch_openml(name="adult", version=2, as_frame=True)
df = adult.frame.copy()
print("Loaded Adult dataset:", df.shape)

df = df.dropna()
df["Target_full"] = (df["class"] == ">50K").astype(int)

# ----------------------------
# 2) Feature processing
# ----------------------------
features_num = ["age","hours-per-week","fnlwgt","education-num","capital-gain","capital-loss"]
features_cat = ["workclass","education","marital-status","occupation","relationship","race","sex","native-country"]

for col in features_cat:
    df[col] = LabelEncoder().fit_transform(df[col])

features = features_num + features_cat

# ----------------------------
# 3) Simulate observed target (only 30% observed)
# ----------------------------
np.random.seed(42)
mask = np.random.rand(len(df)) < 0.3
df["Target_observed"] = df["Target_full"].where(mask, np.nan)
print("Observed ratio:", mask.mean())

# labeled / unlabeled split
train_labeled = df.dropna(subset=["Target_observed"])
train_unlabeled = df[df["Target_observed"].isna()]
X_labeled, y_labeled = train_labeled[features], train_labeled["Target_observed"]
X_unlabeled, y_unlabeled_true = train_unlabeled[features], train_unlabeled["Target_full"]  # فقط برای ارزیابی

# ----------------------------
# 4) Self-Training setup
# ----------------------------
base_models = {
    "SVM": SVC(probability=True, kernel="rbf", random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(50,), max_iter=300, random_state=42)
}

thresholds = [0.3,0.4,0.5,0.6,0.7,0.8,0.9]
results_list = []
coverage_results = []

for T in thresholds:
    print(f"\n🔹 Threshold = {T}")
    for name, base in base_models.items():
        # Self-training wrapper
        st_model = SelfTrainingClassifier(base, threshold=T, verbose=False)
        
        # fit on labeled + unlabeled (unlabeled labeled as -1)
        y_combined = pd.concat([
            pd.Series(y_labeled, index=X_labeled.index),
            pd.Series([-1]*len(X_unlabeled), index=X_unlabeled.index)
        ])
        X_combined = pd.concat([X_labeled, X_unlabeled])

        st_model.fit(X_combined, y_combined)

        # get pseudo-labels and confidence
        if hasattr(st_model, "label_iter_"):
            pseudo_indices = st_model.labeled_iter_ >= 0
        else:
            pseudo_indices = np.ones(len(X_unlabeled), dtype=bool)
        
        # Evaluate before & after
        # Phase 1: only real
        base.fit(X_labeled, y_labeled)
        yp1 = base.predict(X_unlabeled)
        acc1 = accuracy_score(y_unlabeled_true, yp1)
        f11 = f1_score(y_unlabeled_true, yp1, average="macro")
        results_list.append({"Threshold":T,"Phase":"RealOnly","Model":name,"Accuracy":acc1,"F1_macro":f11})

        # Phase 2: self-training
        yp2 = st_model.predict(X_unlabeled)
        acc2 = accuracy_score(y_unlabeled_true, yp2)
        f12 = f1_score(y_unlabeled_true, yp2, average="macro")
        results_list.append({"Threshold":T,"Phase":"SelfTraining","Model":name,"Accuracy":acc2,"F1_macro":f12})

        # Approximate coverage (how many unlabeled samples got pseudo-labels confidently)
        proba = st_model.base_estimator_.predict_proba(X_unlabeled)
        max_prob = np.max(proba, axis=1)
        cover_count = np.sum(max_prob >= T)
        correct_count = np.sum((max_prob >= T) & (yp2 == y_unlabeled_true))
        coverage = cover_count / len(X_unlabeled) * 100
        correctness = (correct_count / cover_count * 100) if cover_count > 0 else 0
        combined = (coverage * correctness) / 100
        coverage_results.append({"Threshold":T,"Model":name,
                                 "Coverage(%)":coverage,
                                 "Correctness(%)":correctness,
                                 "Combined(%)":combined})

# ----------------------------
# 5) Save & visualize
# ----------------------------
results_df = pd.DataFrame(results_list)
coverage_df = pd.DataFrame(coverage_results)
results_df.to_excel("adult_selftraining_ML_results.xlsx", index=False)
coverage_df.to_excel("adult_selftraining_coverage_correctness.xlsx", index=False)

print("\n✅ Results saved to Excel files.")
print(results_df.head(12))
print("\nCoverage/Correctness table:")
print(coverage_df.groupby("Threshold")[["Coverage(%)","Correctness(%)","Combined(%)"]].mean())

# --- Plots ---
for metric in ["Accuracy","F1_macro"]:
    plt.figure(figsize=(10,6))
    sns.lineplot(data=results_df, x="Threshold", y=metric, hue="Model", style="Phase", markers=True, dashes=False)
    plt.title(f"{metric} across Thresholds (RealOnly vs SelfTraining)")
    plt.grid(True)
    plt.show()

# Combined score
plt.figure(figsize=(8,5))
sns.lineplot(data=coverage_df, x="Threshold", y="Combined(%)", hue="Model", marker="o")
plt.title("Combined Score (Coverage × Correctness) across Thresholds (Self-Training)")
plt.grid(True)
plt.show()

# Heatmaps
for metric in ["Accuracy","F1_macro"]:
    heat_df = results_df[results_df["Phase"]=="SelfTraining"].pivot(index="Model", columns="Threshold", values=metric)
    plt.figure(figsize=(8,5))
    sns.heatmap(heat_df, annot=True, cmap="YlOrRd", fmt=".3f", cbar_kws={'label': metric})
    plt.title(f"Heatmap of {metric} (SelfTraining) across Models & Thresholds")
    plt.show()
