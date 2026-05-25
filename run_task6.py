"""Execute Task 6 end-to-end and generate all outputs."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("=== TASK 6: CUSTOMER SEGMENTATION ===")

df = pd.read_csv("Mall_Customers.csv")
print("[1] Data loaded:", df.shape)
print("    Missing:", df.isnull().sum().sum(), "| Duplicates:", df.duplicated().sum())

data = df.drop("CustomerID", axis=1).copy()
data["Genre"] = LabelEncoder().fit_transform(data["Genre"])
data.columns = ["Genre", "Age", "Annual_Income", "Spending_Score"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data[["Annual_Income", "Spending_Score"]])
print("[2] Preprocessing done: encoded Genre, standardized Income & Spending")

inertias, silhouettes = [], []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(range(2, 11), inertias, "bo-")
axes[0].set_title("Elbow Method")
axes[1].plot(range(2, 11), silhouettes, "go-")
axes[1].set_title("Silhouette Score")
plt.tight_layout()
plt.savefig("elbow_silhouette.png", dpi=150)
plt.close()

optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
data["Cluster"] = kmeans.fit_predict(X_scaled)
sil = silhouette_score(X_scaled, data["Cluster"])
print(f"[3] K-Means applied: k={optimal_k}, silhouette={sil:.3f}")
print(data["Cluster"].value_counts().sort_index())

palette = sns.color_palette("Set2", optimal_k)
fig, ax = plt.subplots(figsize=(10, 7))
for c in sorted(data["Cluster"].unique()):
    m = data["Cluster"] == c
    ax.scatter(
        data.loc[m, "Annual_Income"],
        data.loc[m, "Spending_Score"],
        label=f"Segment {c}",
        s=80,
        alpha=0.75,
        color=palette[c],
    )
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
ax.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    c="black",
    edgecolors="white",
    linewidths=2,
    zorder=5,
)
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("Customer Segments — Income vs Spending Score")
ax.legend()
plt.tight_layout()
plt.savefig("clusters_income_spending.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for i, col, title in [
    (0, "Age", "Age"),
    (1, "Annual_Income", "Income"),
    (2, "Spending_Score", "Spending"),
]:
    sns.boxplot(
        data=data,
        x="Cluster",
        y=col,
        hue="Cluster",
        palette="Set2",
        legend=False,
        ax=axes[i],
    )
    axes[i].set_title(f"{title} by Segment")
plt.tight_layout()
plt.savefig("clusters_boxplots.png", dpi=150)
plt.close()

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
for c in sorted(data["Cluster"].unique()):
    m = data["Cluster"] == c
    ax.scatter(
        data.loc[m, "Age"],
        data.loc[m, "Annual_Income"],
        data.loc[m, "Spending_Score"],
        label=f"Segment {c}",
        s=60,
        alpha=0.7,
        color=palette[c],
    )
ax.set_xlabel("Age")
ax.set_ylabel("Annual Income (k$)")
ax.set_zlabel("Spending Score")
ax.legend()
plt.tight_layout()
plt.savefig("clusters_3d.png", dpi=150)
plt.close()
print("[4] Visualizations saved (4 PNG files)")


def label_segment(row):
    inc, sp = row["Avg_Income"], row["Avg_Spending"]
    if inc >= 70 and sp >= 65:
        return "Premium — High Income, High Spending"
    if inc >= 70 and sp < 40:
        return "Aspirational — High Income, Low Spending"
    if inc < 40 and sp >= 65:
        return "Enthusiasts — Low Income, High Spending"
    if inc < 40 and sp < 40:
        return "Budget-Conscious — Low Income, Low Spending"
    return "Standard — Average Income & Spending"


profile = data.groupby("Cluster").agg(
    Customers=("Cluster", "count"),
    Avg_Age=("Age", "mean"),
    Avg_Income=("Annual_Income", "mean"),
    Avg_Spending=("Spending_Score", "mean"),
    Female_Pct=("Genre", lambda x: (x == 0).mean() * 100),
).round(2)
profile["Segment_Label"] = profile.apply(label_segment, axis=1)

insights = {
    "Premium — High Income, High Spending": "Loyalty programs, VIP events, premium products.",
    "Aspirational — High Income, Low Spending": "Quality campaigns, personalized offers.",
    "Enthusiasts — Low Income, High Spending": "Trends, flash sales, social media.",
    "Budget-Conscious — Low Income, Low Spending": "Discounts, value bundles, essentials.",
    "Standard — Average Income & Spending": "Broad promotions, seasonal and family offers.",
}

print("[5] Customer segments with insights:")
for cid, row in profile.iterrows():
    label = row["Segment_Label"]
    print(f"  Cluster {cid}: {label}")
    print(f"    Size={int(row['Customers'])}, Age={row['Avg_Age']:.0f}, Income={row['Avg_Income']:.0f}k, Spend={row['Avg_Spending']:.0f}")
    print(f"    Strategy: {insights[label]}")

out = df.copy()
out["Cluster"] = data["Cluster"].values
out["Segment"] = out["Cluster"].map(dict(zip(profile.index, profile["Segment_Label"])))
out.to_csv("customer_segments_output.csv", index=False)
print("[6] Output saved: customer_segments_output.csv")
print("=== ALL TASK 6 REQUIREMENTS COMPLETE ===")
