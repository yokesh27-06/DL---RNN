# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset

The goal is to build a Recurrent Neural Network (RNN) that can predict future stock prices. Because stock prices change based on past trends, we are training a model to look at the closing prices of the last 60 days to predict what the price will be on the 61st day.

<img width="636" height="169" alt="image" src="https://github.com/user-attachments/assets/39dfe82f-b056-4ca8-a040-655edbb5dc39" />

## DESIGN STEPS
## STEP 1:
Load and normalize data; create sequences.

## STEP 2:
Convert data to tensors and set up DataLoader.

## STEP 3:
Define the RNN model architecture.

## STEP 4:
Summarize and compile with loss and optimizer.

## STEP 5:
Train the model with loss tracking.

## STEP 6:
Predict on test data; plot actual vs. predicted prices.


## PROGRAM

### Name: YOKESH H

### Register Number: 212224230312

```python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torchinfo import summary
from torch.utils.data import DataLoader, TensorDataset
## Step 1: Load and Preprocess Data
# Load training and test datasets
df_train = pd.read_csv("C:\\Time series\\DL\\trainset.csv")
df_test = pd.read_csv("C:\\Time series\\DL\\testset.csv")
# Use closing prices
train_prices = df_train['Close'].values.reshape(-1, 1)
test_prices = df_test['Close'].values.reshape(-1, 1)
# Normalize the data based on training set only
scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(train_prices)
scaled_test = scaler.transform(test_prices)
# Create sequences
def create_sequences(data, seq_length):
    x = []
    y = []
    for i in range(len(data) - seq_length):
        x.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(x), np.array(y)

seq_length = 60
x_train, y_train = create_sequences(scaled_train, seq_length)
x_test, y_test = create_sequences(scaled_test, seq_length)
x_train.shape, y_train.shape, x_test.shape, y_test.shape
# Convert to PyTorch tensors
x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
# Create dataset and dataloader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
## Step 2: Define RNN Model
class RNNModel(nn.Module):
  def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
    super(RNNModel, self).__init__()
    self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first = True)
    self.fc = nn.Linear(hidden_size, output_size)

  def forward(self,x):
    out, _ = self.rnn(x)
    out = self.fc(out[:, -1, :])
    return out

model = RNNModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model = RNNModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
# input_size = (batch_size, seq_len, input_size)
summary(model, input_size=(64, 60, 1))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
## Step 3: Train the Model
epochs = 20
model.train()
train_losses = []
for epoch in range(epochs):
  epoch_loss = 0
  for x_batch, y_batch in train_loader:
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    optimizer.zero_grad()
    outputs = model(x_batch)
    loss = criterion(outputs, y_batch)
    loss.backward()
    optimizer.step()
    epoch_loss += loss.item()
  train_losses.append(epoch_loss / len(train_loader))
  print(f"Epoch [{epoch+1}/{epochs}], Loss:{train_losses[-1]:.4f}")
# Plot training loss

plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.show()
## Step 4: Make Predictions on Test Set
model.eval()
with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()
    
# Inverse transform the predictions and actual values
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

# Plot the predictions vs actual prices
plt.figure(figsize=(10, 6))
plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction using RNN')
plt.legend()
plt.show()
print(f'Predicted Price: {predicted_prices[-1]}')
print(f'Actual Price: {actual_prices[-1]}')
```

### OUTPUT

## Training Loss Over Epochs Plot

<img width="431" height="409" alt="image" src="https://github.com/user-attachments/assets/835335cd-c995-4efc-bd73-08da9bed1c83" />
<img width="654" height="482" alt="image" src="https://github.com/user-attachments/assets/185651ae-8158-46cf-93ef-00048706d1ff" />

## True Stock Price, Predicted Stock Price vs time

<img width="860" height="546" alt="6a7f7d1e-97a3-4889-9b4a-1fa6b7b8693c" src="https://github.com/user-attachments/assets/2fc35790-96e2-4b67-b16d-b96ccd376785" />


### Predictions
<img width="363" height="78" alt="image" src="https://github.com/user-attachments/assets/1d47b320-cc82-4c63-8876-b7c5cff097dd" />


## RESULT
Thus, the Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data has been developed successfully
