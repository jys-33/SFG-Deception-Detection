"""
Domain Adaptation Network Module (Refactored)
Contains: Gradient Reversal Layer, Adversarial Network

Key changes:
- Adapted for 128-dim refined features (instead of 384-dim concat features)
- Input dimension: feature_dim * num_classes (for CDAN multilinear map)
"""
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function


def calc_coeff(iter_num, max_iter, high=1.0, low=0.0, alpha=10.0):
    """
    Calculate the coefficient for gradient reversal layer
    Progressive increase from low to high during training
    """
    return np.float32(2.0 * (high - low) / (1.0 + np.exp(-alpha * iter_num / max_iter)) - (high - low) + low)


def grl_hook(coeff):
    """Hook function for gradient reversal"""
    def fun1(grad):
        return -coeff * grad.clone()
    return fun1


class ReverseLayerF(Function):
    """Gradient Reversal Layer"""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class AdversarialNetwork(nn.Module):
    """
    Domain discriminator network for CDAN
    
    Args:
        in_feature: Input feature dimension (feature_dim * num_classes for CDAN)
        hidden_size: Hidden layer dimension (default 256, reduced from 1024)
        max_epochs: Maximum training epochs for progressive coefficient
    """
    def __init__(self, in_feature, hidden_size=256, max_epochs=30):
        super(AdversarialNetwork, self).__init__()
        
        # Compact domain discriminator (reduced from 1024 to 256)
        self.ad_layer1 = nn.Linear(in_feature, hidden_size)
        self.ad_layer2 = nn.Linear(hidden_size, hidden_size)
        self.ad_layer3 = nn.Linear(hidden_size, 1)
        
        self.relu1 = nn.LeakyReLU(0.2)
        self.relu2 = nn.LeakyReLU(0.2)
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.sigmoid = nn.Sigmoid()

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0
        self.max_iter = max_epochs

    def forward(self, x):
        if self.training:
            self.iter_num += 1
        coeff = calc_coeff(self.iter_num, self.max_iter, self.high, self.low, self.alpha)

        x = x * 1.0
        x.register_hook(grl_hook(coeff))

        x = self.ad_layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.ad_layer2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        y = self.ad_layer3(x)
        y = self.sigmoid(y)
        return y

    def output_num(self):
        return 1

    def get_parameters(self):
        return [{"params": self.parameters(), "lr_mult": 10, 'decay_mult': 2}]


class AdversarialNetworkLite(nn.Module):
    """
    Lightweight domain discriminator for small-sample scenarios
    Single hidden layer to reduce overfitting
    """
    def __init__(self, in_feature, hidden_size=128, max_epochs=30):
        super(AdversarialNetworkLite, self).__init__()
        
        self.ad_layer1 = nn.Linear(in_feature, hidden_size)
        self.ad_layer2 = nn.Linear(hidden_size, 1)
        
        self.relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(0.5)
        self.sigmoid = nn.Sigmoid()

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0
        self.max_iter = max_epochs

    def forward(self, x):
        if self.training:
            self.iter_num += 1
        coeff = calc_coeff(self.iter_num, self.max_iter, self.high, self.low, self.alpha)

        x = x * 1.0
        x.register_hook(grl_hook(coeff))

        x = self.ad_layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        y = self.ad_layer2(x)
        y = self.sigmoid(y)
        return y

    def output_num(self):
        return 1

    def get_parameters(self):
        return [{"params": self.parameters(), "lr_mult": 10, 'decay_mult': 2}]