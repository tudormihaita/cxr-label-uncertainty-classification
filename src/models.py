import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models
from sklearn.neighbors import NearestNeighbors

class DenseNet121CheXpert(nn.Module):
    def __init__(self, num_labels=14):
        super().__init__()
        self.densenet = models.densenet121(weights=None)
        num_features = self.densenet.classifier.in_features
        self.densenet.classifier = torch.nn.Linear(num_features, num_labels)

    def forward(self, x):
        return self.densenet(x)

    def forward_features(self, x):
        features = self.densenet.features(x)
        out = F.relu(features, inplace=True)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        return out

    def forward_with_features(self, x):
        z = self.forward_features(x)
        logits = self.densenet.classifier(z)
        return logits, z


class FuzzyKNNCheXpert:
    def __init__(self, n_neighbors=15, m=2.0, alpha=0.5):
        self.n_neighbors = n_neighbors
        self.m = m
        self.alpha = alpha

    def fit(self, z_train, y_train, u_train):
        self.z_train = np.asarray(z_train)
        self.y_train = np.asarray(y_train).astype(int)
        self.u_train = np.asarray(u_train).astype(int)

        # sample weights: uncertain labels get lower weights
        self.w_train = 1.0 - (self.alpha * self.u_train)

        self.nn = NearestNeighbors(n_neighbors=self.n_neighbors, metric='euclidean')
        self.nn.fit(self.z_train)
        return self

    def predict_membership(self, z_query):
        z_query = np.asarray(z_query)
        distances, indices = self.nn.kneighbors(z_query)

        distances = np.clip(distances, 1e-6, None)
        power = 2.0 / (self.m - 1.0)

        d_weights = 1.0 / (distances ** power)
        y_neighbors = self.y_train[indices]
        w_neighbors = self.w_train[indices]

        total_weights = d_weights * w_neighbors

        num_pos = (total_weights * (y_neighbors == 1)).sum(axis=1)
        den_all = total_weights.sum(axis=1) + 1e-8

        mu_pos = num_pos / den_all
        mu_neg = 1.0 - mu_pos

        return mu_pos, mu_neg
