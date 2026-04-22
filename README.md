# Self-Pruning Neural Network

## 🚀 Overview

This project implements a neural network that learns to prune its own weights during training using a gating mechanism.

Each weight is associated with a learnable gate (0–1). If the gate becomes close to zero, the weight is effectively removed, resulting in a sparse model.

---

## 🧠 Key Idea

- Gates = sigmoid(gate_scores)
- Pruned weights = weight × gate
- Loss = CrossEntropy + λ × Sparsity Loss

---

## 📊 Dataset

CIFAR-10 image classification dataset.

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python src/train.py