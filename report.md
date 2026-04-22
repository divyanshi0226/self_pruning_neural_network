# Report: Self-Pruning Neural Network

## 1. Introduction

This project implements a neural network that learns to prune its own weights during training using learnable gate parameters. Each weight is associated with a gate value between 0 and 1, which determines its importance in the network.

---

## 2. Why L1 Regularization Encourages Sparsity

The sparsity loss is defined as the sum of all gate values across the network.

Since gate values lie between 0 and 1 (after applying sigmoid), minimizing their sum encourages many values to approach zero. When a gate value becomes close to zero, the corresponding weight is effectively removed from the network.

Thus, L1 regularization promotes sparsity by suppressing less important connections.

---

## 3. Experimental Results

| Lambda   | Test Accuracy | Sparsity (%) |
|----------|--------------|--------------|
| 0.00001  | 55.39%       | 0.00%        |
| 0.001    | 43.35%       | 99.42%       |

---

## 4. Observations

The model demonstrates a clear sparsity-accuracy trade-off:

- At very low λ (0.00001), the model achieves higher accuracy (~55%) but shows almost no pruning.
- At higher λ (0.001), the model aggressively prunes weights, achieving very high sparsity (~99%), but at the cost of significant accuracy degradation.

This confirms that λ controls the trade-off between model compression and predictive performance.

The gating mechanism effectively acts as a differentiable mask, allowing the network to jointly learn both its parameters and its structure during training.

---

## 5. Gate Distribution

The gate distribution reflects the impact of λ:

- For low λ, most gate values remain active, resulting in minimal pruning.
- For higher λ, many gate values move close to zero, indicating successful pruning of weights.

---

## 6. Conclusion

The model successfully learns to prune itself during training. L1 regularization on gate values enables automatic identification and removal of less important weights.

This approach demonstrates how neural networks can adapt their structure dynamically, achieving a balance between efficiency and performance.