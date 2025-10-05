import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# 1. Load and split dataset
# ---------------------------
np.random.seed(7)

# Load Pima Indians Diabetes dataset
dataset = np.loadtxt("pima-indians-diabetes.csv", delimiter=",")
np.random.shuffle(dataset)

splitratio = 0.8
X_train = dataset[:int(len(dataset) * splitratio), 0:8]
X_val   = dataset[int(len(dataset) * splitratio):, 0:8]
Y_train = dataset[:int(len(dataset) * splitratio), 8]
Y_val   = dataset[int(len(dataset) * splitratio):, 8]

# ---------------------------
# 2. Define KNN functions
# ---------------------------
def distance(one, two):
    """Euclidean distance"""
    return np.linalg.norm(one - two)

def knn_predict(x, X_train, Y_train, K=3):
    """Predict label for a single sample using KNN"""
    distances = [distance(x, xi) for xi in X_train]
    k_indices = np.argsort(distances)[:K]
    k_labels = [Y_train[i] for i in k_indices]
    prediction = max(set(k_labels), key=k_labels.count)
    return prediction

# ---------------------------
# 3. Plot Confusion Matrix
# ---------------------------
def plot_confusion_matrix(TN, FP, FN, TP, K):
    cm = np.array([[TN, FP],
                   [FN, TP]])
    labels = np.array([["TN", "FP"],
                       ["FN", "TP"]])

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap="Blues")

    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{labels[i, j]}\n{cm[i, j]}",
                    ha="center", va="center", color="black", fontsize=12)

    # Title and axis labels
    ax.set_title(f"Confusion Matrix (K={K})")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    # Tick labels
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0 (Not Diabetic)", "1 (Diabetic)"])
    ax.set_yticklabels(["0 (Not Diabetic)", "1 (Diabetic)"])

    plt.colorbar(im)
    plt.tight_layout()
    plt.show()

# ---------------------------
# 4. Evaluation loop
# ---------------------------
def evaluate_knn(X_val, Y_val, X_train, Y_train, K=3, plot_cm=False):
    TP = TN = FP = FN = 0
    Y_pred = []

    for i in range(len(X_val)):
        x = X_val[i]
        y = Y_val[i]
        pred = knn_predict(x, X_train, Y_train, K)
        Y_pred.append(pred)

        # Update confusion matrix counts
        if y == 1 and pred == 1: TP += 1
        if y == 0 and pred == 0: TN += 1
        if y == 1 and pred == 0: FN += 1
        if y == 0 and pred == 1: FP += 1

    # Metrics
    accuracy  = (TP + TN) / (TP + TN + FP + FN)
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    f1        = (2 * TP) / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0
    mse       = np.mean((np.array(Y_pred) - Y_val) ** 2)

    print(f"K = {K}")
    print("Confusion Matrix:")
    print(f"[[{TN}, {FP}]")
    print(f" [{FN}, {TP}]]")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"MSE      : {mse:.4f}\n")

    if plot_cm:
        plot_confusion_matrix(TN, FP, FN, TP, K)

    return accuracy, mse

# ---------------------------
# 5. Run evaluation for different K
# ---------------------------
K_values = [1, 3, 5, 7, 9, 11, 15]
accuracies = []
mses = []

for K in K_values:
    acc, mse = evaluate_knn(X_val, Y_val, X_train, Y_train, K, plot_cm=(K==5))  # Plot confusion matrix for K=5
    accuracies.append(acc)
    mses.append(mse)

# ---------------------------
# 6. Plot Accuracy and Loss Graph
# ---------------------------
plt.figure(figsize=(12,5))

# Accuracy plot
plt.subplot(1,2,1)
plt.plot(K_values, accuracies, marker='o')
plt.title("KNN Accuracy vs K")
plt.xlabel("K (neighbors)")
plt.ylabel("Accuracy")

# Loss (MSE) plot
plt.subplot(1,2,2)
plt.plot(K_values, mses, marker='o', color="red")
plt.title("KNN MSE vs K")
plt.xlabel("K (neighbors)")
plt.ylabel("Mean Squared Error")

plt.tight_layout()
plt.show()
