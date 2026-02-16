import torch
import torch.nn as nn
import torch.optim as optim


# 1. Create Data (Tensors)
# Input: 2 values
X = torch.tensor([
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0],
    [4.0, 5.0]
])

# Output: Sum of inputs
Y = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0]
])


# 2. Define Neural Network
class SimpleNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer = nn.Linear(2, 1)   # 2 input → 1 output

    def forward(self, x):
        return self.layer(x)


# 3. Create Model
model = SimpleNN()


# 4. Loss Function
loss_fn = nn.MSELoss()


# 5. Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.01)


# 6. Training Loop
epochs = 1000

for epoch in range(epochs):

    # Forward
    predictions = model(X)

    # Loss
    loss = loss_fn(predictions, Y)

    # Backprop
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}  Loss: {loss.item():.6f}")


# 7. Testing
test = torch.tensor([[10.0, 20.0]])

output = model(test)

print("\nPrediction for [10,20]:", output.item())

