import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
try:
    from torchinfo import summary
except ImportError:
    summary = None

class BreastCancerNN(nn.Module):
    def __init__(self, input_shape):
        super(BreastCancerNN, self).__init__()
        self.fc1 = nn.Linear(input_shape, 64)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.3)
        self.out = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.drop1(x)
        x = self.relu2(self.fc2(x))
        x = self.drop2(x)
        x = self.sigmoid(self.out(x))
        return x

def main():
    print("Loading dataset...")
    data = load_breast_cancer()
    X = data.data
    y_raw = data.target
    
    # Invert labels: 0=Benign, 1=Malignant
    y = 1 - y_raw
    print("Dataset loaded. Features shape:", X.shape)
    
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    
    # Use 20% of training data for validation
    val_size = int(0.2 * len(X_train_tensor))
    train_size = len(X_train_tensor) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    print("Building model...")
    model = BreastCancerNN(X_train_scaled.shape[1])
    
    # Save model summary
    with open('model_summary.txt', 'w', encoding='utf-8') as f:
        if summary:
            f.write(str(summary(model, input_size=(1, X_train_scaled.shape[1]), verbose=0)))
        else:
            f.write(str(model))
    print("Model summary saved to model_summary.txt.")
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters())
    
    epochs = 150
    patience = 15
    best_val_loss = float('inf')
    early_stop_counter = 0
    best_model_state = None
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    print("Training model...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_X.size(0)
            predicted = (outputs >= 0.5).float()
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = correct / total
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        
        # Validation
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_running_loss += loss.item() * batch_X.size(0)
                predicted = (outputs >= 0.5).float()
                val_correct += (predicted == batch_y).sum().item()
                val_total += batch_y.size(0)
                
        val_loss = val_running_loss / len(val_loader.dataset)
        val_acc = val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - accuracy: {epoch_acc:.4f} - val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}")
        
        # Early stopping logic
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            best_model_state = model.state_dict()
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
                
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    print("Evaluating model...")
    model.eval()
    with torch.no_grad():
        y_pred_probs = model(X_test_tensor).numpy().flatten()
        y_pred = (y_pred_probs >= 0.5).astype(int)
        
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_probs)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_accs, label='Training Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('accuracy_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Graphs saved.")
    
    model_path = 'cancer_classification_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}.")
    
    report_content = f"""# Model Performance Report

## 1. Objective and Architecture
This Neural Network was built to classify breast cancer cases as either Benign (0) or Malignant (1).
- **Architecture:** 3 Layers (Linear 64 -> Dropout 0.3 -> Linear 32 -> Dropout 0.3 -> Linear 1)
- **Activations:** ReLU for hidden layers, Sigmoid for output.
- **Optimizer:** Adam
- **Loss Function:** Binary Crossentropy

## 2. Evaluation Metrics (Test Set)
The model was evaluated on a 20% hold-out test set:

- **Accuracy:** {acc:.4f}
- **Precision:** {prec:.4f}
- **Recall:** {rec:.4f}
- **F1-score:** {f1:.4f}
- **ROC-AUC:** {roc_auc:.4f}

## 3. Confusion Matrix
|                 | Predicted Benign (0) | Predicted Malignant (1) |
|-----------------|----------------------|-------------------------|
| **Actual Benign (0)** | {cm[0,0]}                   | {cm[0,1]}                      |
| **Actual Malig (1)**  | {cm[1,0]}                   | {cm[1,1]}                      |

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
"""
    with open('model_performance_report.md', 'w', encoding='utf-8') as f:
        f.write(report_content)
        
    print("Model Performance Report generated at 'model_performance_report.md'.")
        
if __name__ == "__main__":
    main()
