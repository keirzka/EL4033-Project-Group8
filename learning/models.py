"""1D-CNN and LSTM classifiers: input (batch, W, C) standardized, output 5 logits."""
import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(self, n_in=10, n_out=5):
        super().__init__()
        layers, c = [], n_in
        for out, k in ((32, 5), (64, 5), (64, 3)):
            layers += [nn.Conv1d(c, out, k, padding=k // 2), nn.BatchNorm1d(out), nn.ReLU()]
            c = out
        self.body, self.head = nn.Sequential(*layers), nn.Linear(c, n_out)

    def forward(self, x):
        return self.head(self.body(x.transpose(1, 2)).mean(dim=2))


class LSTM(nn.Module):
    def __init__(self, n_in=10, n_out=5):
        super().__init__()
        self.rnn = nn.LSTM(n_in, 64, 2, batch_first=True)
        self.head = nn.Linear(64, n_out)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])


MODELS = {"cnn1d": CNN1D, "lstm": LSTM}
FEATURES = {"all": list(range(10)), "imu": list(range(6)), "cmd": list(range(6, 10))}
