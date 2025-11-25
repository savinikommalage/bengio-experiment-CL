
import torch
import torch.nn as nn
import torch.nn.functional as F

class Perceptron(nn.Module):
    
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x):
        # x: (batch_size, 1, H, W)
        x = x.view(x.size(0), -1)  # flatten
        logits = self.fc(x)
        return logits


class MLP3(nn.Module):
  
    def __init__(self, in_dim: int, n_classes: int,
                 hidden_size: int = 512, num_hidden_layers: int = 3):
        super().__init__()

        self.activation = nn.ReLU()
        layers = []

        # first hidden layer
        layers.append(nn.Linear(in_dim, hidden_size))

        # additional hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))

        self.hidden_layers = nn.ModuleList(layers)
        self.out = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
        logits = self.out(x)
        return logits
