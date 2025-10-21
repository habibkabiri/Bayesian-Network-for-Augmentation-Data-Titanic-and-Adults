# -*- coding: utf-8 -*-
"""
BN + ML augmentation with Threshold Loop
(Plots: Coverage, Correctness, Combined, Line plots, Heatmaps)
"""
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import KBinsDiscretizer, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from pgmpy.estimators import HillClimbSearch, BicScore, BayesianEstimator
from pgmpy.models import BayesianNetwork
from pgmpy.inference import VariableElimination

# ----------------------------
# 1) Load Titanic dataset
# ----------------------------
titanic = fetch_openml(name="titanic", version=1, as_frame=True)
df = titanic.frame.copy()
print("Loaded Titanic dataset:", df.shape)

df = df[["survived","sex","pclass","age","fare","embarked"]].dropna()
df["Target_full"] = df["survived"].astype(int)

# ----------------------------
# 2) Feature processing
# ----------------------------
features_num = ["age","fare"]
features_cat = ["sex","pclass","embarked"]

for col in features_cat:
    df[col] = LabelEncoder().fit_transform(df[col])

features = features_num + features_cat

# discretize numeric for BN
disc = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
df_disc = df.copy()
df_disc[features_num] = disc.fit_transform(df[features_num]).astype(int)

# ----------------------------
# 3) Simulate observed target (only 10%)
# ----------------------------
np.random.seed(42)
mask = np.random.rand(len(df_disc)) < 0.3
df_disc["Target_observed"] = df_disc["Target_full"].where(mask, np.nan)
print("Observed ratio:", mask.mean())

# ----------------------------
# 4) Train Bayesian Network
# ----------------------------
all_cols = features + ["Target_observed"]
train_df = df_disc.dropna(subset=["Target_observed"])
hc = HillClimbSearch(train_df[all_cols])
best_model = hc.estimate(scoring_method=BicScore(train_df[all_cols]))
model = BayesianNetwork(best_model.edges())
model.fit(train_df[all_cols], estimator=BayesianEstimator, prior_type="BDeu")

# ----------------------------
# 5) BN Inference for missing samples
# ----------------------------
infer = VariableElimination(model)
state_names = model.get_cpds("Target_observed").state_names["Target_observed"]

results_list = []
missing_idx = df_disc[df_disc["Target_observed"].isna()].index
valid_nodes = set(model.nodes())

for idx in missing_idx:
    evidence = {}
    for col in features:
        if col in valid_nodes:
            val = df_disc.loc[idx, col]
            try:
                states = model.get_cpds(col).state_names[col]
            except:
                continue
            if val not in states:
                val = states[0]
            evidence[col] = val
    if not evidence:
        continue
    q = infer.query(variables=["Target_observed"], evidence=evidence, show_progress=False)
    max_prob = q.values.max()
    map_state = state_names[q.values.argmax()]
    map_state = int(float(map_state)) if str(map_state) in ["0","1","0.0","1.0"] else 0
    gt = int(df_disc.loc[idx,"Target_full"])
    results_list.append({"Index": idx, "ProbMax": max_prob, "MAP": map_state, "GroundTruth": gt})

prob_df = pd.DataFrame(results_list).set_index("Index")
print("BN inference done. Missing samples predicted:", len(prob_df))

# ----------------------------
# 6) Threshold Loop
# ----------------------------
thresholds = [0.3,0.4,0.5,0.6,0.7,0.8]  
models = {
    "SVM": SVC(probability=True),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(50,), max_iter=300, random_state=42)
}

all_results = []
coverage_results = []

n_missing = len(prob_df)

for T in thresholds:
    prob_thr = prob_df[prob_df["ProbMax"] >= T]
    df_synth = df_disc.loc[prob_thr.index].copy()
    df_synth["Target_observed"] = prob_thr["MAP"]

    train_real = df_disc.dropna(subset=["Target_observed"])
    X_real, y_real = train_real[features], train_real["Target_observed"]

    test_missing = df_disc[df_disc["Target_observed"].isna()]
    X_missing, y_missing = test_missing[features], test_missing["Target_full"]

    X_train2 = pd.concat([X_real, df_synth[features]])
    y_train2 = pd.concat([y_real, df_synth["Target_observed"]])

    for name, clf in models.items():
        # Phase 1
        clf.fit(X_real, y_real)
        yp1 = clf.predict(X_missing)
        acc1 = accuracy_score(y_missing, yp1)
        f11 = f1_score(y_missing, yp1, average="macro")
        all_results.append({"Threshold":T,"Phase":"RealOnly","Model":name,"Accuracy":acc1,"F1_macro":f11})

        # Phase 2
        clf.fit(X_train2, y_train2)
        yp2 = clf.predict(X_missing)
        acc2 = accuracy_score(y_missing, yp2)
        f12 = f1_score(y_missing, yp2, average="macro")
        all_results.append({"Threshold":T,"Phase":"Real+BNsynth","Model":name,"Accuracy":acc2,"F1_macro":f12})

    # Coverage metrics
    cover_count = (prob_df["ProbMax"] >= T).sum()
    correct_count = ((prob_df["ProbMax"] >= T) & (prob_df["MAP"] == prob_df["GroundTruth"])).sum()
    coverage = cover_count / n_missing * 100
    correctness = (correct_count / cover_count * 100) if cover_count>0 else 0
    combined = (coverage * correctness) / 100
    coverage_results.append({
        "Threshold": T,
        "Coverage(%)": coverage,
        "Correctness(%)": correctness,
        "Combined(%)": combined
    })

# ----------------------------
# 7) Save results
# ----------------------------
results_df = pd.DataFrame(all_results)
coverage_df = pd.DataFrame(coverage_results)

results_df.to_excel("titanic_thresholded_ML_results.xlsx", index=False)
coverage_df.to_excel("titanic_BN_coverage_correctness.xlsx", index=False)

print("\n✅ Results saved to Excel")
print(results_df.head(12))
print("\nCoverage/Correctness table:")
print(coverage_df)

# ----------------------------
# 8) Plot Coverage vs Correctness
# ----------------------------
fig, ax1 = plt.subplots(figsize=(10,6))
ax1.plot(coverage_df["Threshold"], coverage_df["Correctness(%)"], marker='o', color="green", label="Correctness (%)")
ax1.set_ylabel("Correctness (%)", color="green")
ax1.set_xlabel("Threshold")
ax1.tick_params(axis='y', labelcolor="green")

ax2 = ax1.twinx()
ax2.plot(coverage_df["Threshold"], coverage_df["Coverage(%)"], marker='s', color="blue", label="Coverage (%)")
ax2.set_ylabel("Coverage (%)", color="blue")
ax2.tick_params(axis='y', labelcolor="blue")

plt.title("Coverage vs Correctness at different Thresholds (Titanic + BN)")
fig.tight_layout()
plt.show()

# ----------------------------
# 9) Plot Combined score
# ----------------------------
plt.figure(figsize=(8,5))
plt.plot(coverage_df["Threshold"], coverage_df["Combined(%)"], marker='d', color="purple")
plt.xlabel("Threshold")
plt.ylabel("Combined Score (%)")
plt.title("Combined Score (Coverage × Correctness) across Thresholds")
plt.grid(True)
plt.show()

# ----------------------------
# 10) Plot ML Accuracy/F1 vs Threshold (Line charts)
# ----------------------------
for metric in ["Accuracy","F1_macro"]:
    plt.figure(figsize=(10,6))
    sns.lineplot(data=results_df, x="Threshold", y=metric,
                 hue="Model", style="Phase", markers=True, dashes=False)
    plt.title(f"{metric} across Thresholds (Phase1 vs Phase2)")
    plt.grid(True)
    plt.show()

# ----------------------------
# 11) Heatmap for Accuracy and F1
# ----------------------------
for metric in ["Accuracy","F1_macro"]:
    # pivot for Phase2 only (with BN synth augmentation)
    heat_df = results_df[results_df["Phase"]=="Real+BNsynth"].pivot(index="Model", columns="Threshold", values=metric)
    plt.figure(figsize=(8,5))
    sns.heatmap(heat_df, annot=True, cmap="YlGnBu", fmt=".3f", cbar_kws={'label': metric})
    plt.title(f"Heatmap of {metric} (Real+BNsynth) across Models & Thresholds")
    plt.show()