import torch
import torch.nn as nn


DEVICE = "cpu"


class QNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(4,128),
            nn.ReLU(),

            nn.Linear(128,128),
            nn.ReLU(),

            nn.Linear(128,5)

        )

    def forward(self,x):

        return self.net(x)


def load_model(path):

    model = QNetwork().to(DEVICE)

    model.load_state_dict(
        torch.load(path, map_location=DEVICE)
    )

    model.eval()

    return model
