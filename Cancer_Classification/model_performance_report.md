# Model Performance Report

## 1. Objective and Architecture
This Neural Network was built to classify breast cancer cases as either Benign (0) or Malignant (1).
- **Architecture:** 3 Layers (Linear 64 -> Dropout 0.3 -> Linear 32 -> Dropout 0.3 -> Linear 1)
- **Activations:** ReLU for hidden layers, Sigmoid for output.
- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy

## 2. Evaluation Metrics (Test Set)
The model was evaluated on a 20% hold-out test set:

- **Accuracy:** 0.9825
- **Precision:** 1.0000
- **Recall:** 0.9524
- **F1-score:** 0.9756
- **ROC-AUC:** 0.9967

## 3. Confusion Matrix
|                 | Predicted Benign (0) | Predicted Malignant (1) |
|-----------------|----------------------|-------------------------|
| **Actual Benign (0)** | 72                   | 0                      |
| **Actual Malig (1)**  | 2                   | 40                      |

## 4. Suggestions for Improving Accuracy
Although the performance is strong, potential ways to improve include:
1. **Hyperparameter Tuning:** Fine-tune learning rate, batch size, or layer units using techniques like Grid Search or Random Search.
2. **Feature Selection/Engineering:** Analyze feature importance and eliminate highly correlated or redundant features.
3. **Different Architecture:** Experiment with deeper networks, learning rate schedulers, or different optimizers (e.g., RMSprop).

## 5. Artifacts Created
- `cancer_classification_model.pth`: The exported final trained model.
- `model_summary.txt`: Model layer-by-layer details.
- `loss_plot.png`: Training vs validation loss visualization.
- `accuracy_plot.png`: Training vs validation accuracy visualization.
