import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch import nn
from preprocess import preprocess_csv
from tqdm import tqdm
from PlotLogAccuracy import PlotLogAccuracy
import copy


# Hyperparameters
SPLIT_RATIO = 0.8
BATCH_SIZE = 256
LEARNING_RATE = 0.001
L2 = 0.001
DROPOUT = 0.1
EPOCHS = 100

casement = preprocess_csv('hly3723.csv')
airport = preprocess_csv('hly532.csv')

# Combine the two stations together
csv = pd.concat([casement, airport], ignore_index=True)
csv = csv.sort_values('date').reset_index(drop=True)

X = csv.drop(columns=['date', 'is_rain']).astype(float)
Y = csv['is_rain'].astype(int)

# Save the feature names
features = X.columns.tolist()

# Convert to tensors
X = torch.tensor(X.to_numpy(), dtype=torch.float32)
Y = torch.tensor(Y.to_numpy(), dtype=torch.float32)

# Make the test/train split
split = int(len(X) * SPLIT_RATIO)

x_train = X[:split]
x_test = X[split:]

y_train = Y[:split]
y_test = Y[split:]

# Standardise the inputs
mean = x_train.mean(dim=0)
std = x_train.std(dim=0)

x_train = (x_train - mean) / std
x_test = (x_test - mean) / std

# Dataloader
train = TensorDataset(x_train, y_train)
test = TensorDataset(x_test, y_test)

train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False)

X_batch, y_batch = next(iter(train_loader))

# Create the model
from model import create_model
model = create_model(len(features), DROPOUT)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

pos_weight = ((len(y_train) - y_train.sum()) / y_train.sum()).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=L2)

train_loss_hist, val_loss_hist = [], []
train_acc_hist, val_acc_hist = [], []
plotter = PlotLogAccuracy()

best_val_loss = float('inf')
best_epoch = 0
best_state = None

for epoch in range(EPOCHS):

    # For each epoch, all data in the dataset is processed.

    model.train() # Sets the model to training mode

    running_loss, correct, total = 0.0, 0, 0 # resetting loss/accuracy metrics

    #  Iterates through the `trainloader` to get mini-batches of data
    for x_batch, y_batch in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]', leave=False):

        # copying data to the GPU (the `device`) if GPU is available
        x_batch, y_batch = x_batch.to(device), y_batch.to(device).view(-1)

        optimizer.zero_grad()           # setting up gradient to zero
        out = model(x_batch).squeeze(1) # Performs the forward pass
        loss = criterion(out, y_batch)  # calculates the loss
        loss.backward()                 # performs backpropagation in parallel on the batch
        optimizer.step()                # optimizer steps to update the model's weights

        # updating current training Loss and Accuracy on the mini-batch
        running_loss += loss.item() * x_batch.size(0)
        preds = (out >= 0).float()
        total += y_batch.size(0)
        correct += (preds == y_batch).sum().item()

    train_loss = running_loss / len(train_loader.dataset)
    train_acc = correct / total

    # Computing Validation Loss and Accuracy

    model.eval() # switching model to eval mode, disabling dropout/batchnorm/other custom modules
    val_running_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad(): # we disable gradient computation to save some memory
        for x_batch, y_batch in tqdm(test_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]', leave=False):
            x_batch, y_batch = x_batch.to(device), y_batch.to(device).view(-1)
            out = model(x_batch).squeeze(1)
            loss = criterion(out, y_batch)
            val_running_loss += loss.item() * x_batch.size(0)
            preds = (out >= 0).float()
            val_total += y_batch.size(0)
            val_correct += (preds == y_batch).sum().item()
    val_loss = val_running_loss / len(test_loader.dataset)
    val_acc = val_correct / val_total

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())

    # Record training loss and accuracy
    train_loss_hist.append(train_loss); val_loss_hist.append(val_loss)
    train_acc_hist.append(train_acc); val_acc_hist.append(val_acc)

    # At the end of the epoch, plot loss and accuracy for training/validation
    plotter.update(train_loss, train_acc, val_loss, val_acc)
    print(f'Epoch {epoch+1}: Train Loss {train_loss:.4f} Acc {train_acc:.4f} | Val Loss {val_loss:.4f} Acc {val_acc:.4f}')

model.load_state_dict(best_state)

torch.save({
    'model_state_dict': model.state_dict(),
    'mean': mean,
    'std': std,
    'features': features,
    'best_epoch': best_epoch,
    'best_val_loss': best_val_loss
}, 'broad_model.pth')

model.eval()

TP = FP = TN = FN = 0

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        out = model(x_batch).squeeze(1)

        preds = out >= 0
        actual = y_batch == 1

        TP += (preds & actual).sum().item()
        FP += (preds & ~actual).sum().item()
        TN += (~preds & ~actual).sum().item()
        FN += (~preds & actual).sum().item()

precision = TP / (TP + FP) if TP + FP else 0
recall = TP / (TP + FN) if TP + FN else 0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"TP: {TP}, FP: {FP}, TN: {TN}, FN: {FN}")
