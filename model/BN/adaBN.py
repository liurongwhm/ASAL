import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class AdaptiveBatchNormalization(nn.Module):
    def __init__(self, num_features,domains: int = 2,  momentum: float = 0.99, epsilon: float = 1e-3):
        super(AdaptiveBatchNormalization, self).__init__()
        self.domains = domains
        self.num_features = num_features
        self.momentum = momentum
        self.epsilon = epsilon

        self.beta = nn.Parameter(torch.zeros(domains, num_features), requires_grad=True)
        self.gamma = nn.Parameter(torch.ones(domains, num_features), requires_grad=True)
        self.moving_mean = nn.Parameter(torch.zeros(domains, num_features), requires_grad=False)
        self.moving_variance = nn.Parameter(torch.ones(domains, num_features), requires_grad=False)

    def forward(self, inputs, domain, training=True):
        if training:
            return self._train(inputs, domain)
        else:
            return self._predict(inputs, domain)

    def _train(self, inputs, domain):
        domain = domain.item()  # Assumes single domain for the entire batch

        mean = inputs.mean(dim=[0, 2, 3], keepdim=True)
        variance = inputs.var(dim=[0, 2, 3], unbiased=False, keepdim=True)

        self.moving_mean[domain] = self.moving_mean[domain] * self.momentum + mean * (1 - self.momentum)
        self.moving_variance[domain] = self.moving_variance[domain] * self.momentum + variance * (1 - self.momentum)

        normalized = (inputs - mean) / torch.sqrt(variance + self.epsilon)
        output = self.gamma[domain].view(1, -1, 1, 1) * normalized + self.beta[domain].view(1, -1, 1, 1)

        return output

    def _predict(self, inputs, domain):
        domain = domain.item()  # Assumes single domain for the entire batch
        mean = self.moving_mean[domain].view(1, -1, 1, 1)
        variance = self.moving_variance[domain].view(1, -1, 1, 1)

        normalized = (inputs - mean) / torch.sqrt(variance + self.epsilon)
        output = self.gamma[domain].view(1, -1, 1, 1) * normalized + self.beta[domain].view(1, -1, 1, 1)

        return output
