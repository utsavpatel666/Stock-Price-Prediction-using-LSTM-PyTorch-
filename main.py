import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

import torch
import torch.nn as nn
import torch.optim as optim


from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


ticker = "MSFT"
df = yf.download(ticker, "2020-01-01" )


df

df.Close.plot(figsize=(12,8))


scaler = StandardScaler()
df["Close"] = scaler.fit_transform(df[["Close"]])


seq_length = 30
data=[]
for i in range(len(df)-seq_length):
    data.append(df.Close[i:i+seq_length])

data = np.array(data)


train_size = int(len(data)*0.8)


X_train = torch.from_numpy(data[:train_size, :-1 ,:]).type(torch.Tensor).to(device)
y_train = torch.from_numpy(data[:train_size ,-1 ,:]).type(torch.Tensor).to(device)
X_test = torch.from_numpy(data[train_size: ,:-1 ,:]).type(torch.Tensor).to(device)
y_test = torch.from_numpy(data[train_size: ,-1 ,:]).type(torch.Tensor).to(device)



class PredictionModel(nn.Module):

  def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
    super(PredictionModel, self).__init__()
    self.num_layers = num_layers
    self.hidden_dim = hidden_dim


    self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True )
    self.fc = nn.Linear(hidden_dim, output_dim)

  def forward(self, x):
    h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim , device = device)
    c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim , device = device)
    out, (hn , cn) = self.lstm(x, (h0.detach(), c0.detach()))
    out = self.fc(out[:, -1, :])

    return out
  

model = PredictionModel(input_dim=1, hidden_dim=32, num_layers=2, output_dim=1).to(device)


criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


num_epochs = 200
for i in range(num_epochs):
    y_train_pred = model(X_train)
    loss = criterion(y_train_pred, y_train)

    if i % 25 == 0:
        print(i , loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


model.eval()

y_test_pred = model(X_test)
y_train_pred = scaler.inverse_transform(y_train_pred.detach() .cpu().numpy())
y_train = scaler.inverse_transform(y_train.detach().cpu().numpy())
y_test_pred = scaler.inverse_transform(y_test_pred.detach() .cpu().numpy())
y_test = scaler.inverse_transform(y_test.detach() .cpu().numpy())


train_rmse = root_mean_squared_error(y_train[:,0], y_train_pred[:,0])
test_rmse = root_mean_squared_error(y_test[:,0], y_test_pred[:,0])


train_rmse

test_rmse





from matplotlib.gridspec import GridSpec

fig = plt.figure(figsize=(12,8))
gs = GridSpec(4,1, figure=fig)
ax1 = fig.add_subplot(gs[:3,0])
ax1.plot(df.iloc[-len(y_test):].index , y_test , color = "blue" , label ="Actual Price")
ax1.plot(df.iloc[-len(y_test):].index , y_test_pred , color = "green" , label ="Predicted Price")
ax1.legend()
ax1.set_title(f"{ticker} Stock Price Prediction") # Corrected from ax1.title
plt.xlabel("Date")
plt.ylabel("Price")

ax2 = fig.add_subplot(gs[3,0])
ax2.axhline(train_rmse, color='blue', linestyle='--' , label ="RMSE")
ax2.plot(df[-len(y_test):].index ,abs(y_test - y_test_pred)  , color = "r" , label ="Prediction Error")
ax2.legend()
ax2.set_title("Prediction Error") # Corrected from ax2.title
plt.xlabel("Date")
plt.ylabel("Error")
plt.tight_layout()
plt.show()