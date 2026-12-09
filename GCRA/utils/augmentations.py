import numpy as np
import torch


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, coords, feats=None, labels=None):
        for t in self.transforms:
            coords, feats, labels = t(coords, feats, labels)
        return coords, feats, labels


class RandomRotation:
    def __init__(self, angle_range=(-np.pi, np.pi), axis='z'):
        self.angle_range = angle_range
        self.axis = axis

    def __call__(self, coords, feats=None, labels=None):
        angle = np.random.uniform(self.angle_range[0], self.angle_range[1])
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        if self.axis == 'z':
            rot = np.array([
                [cos_a, -sin_a, 0],
                [sin_a, cos_a, 0],
                [0, 0, 1]
            ], dtype=np.float32)
        elif self.axis == 'y':
            rot = np.array([
                [cos_a, 0, sin_a],
                [0, 1, 0],
                [-sin_a, 0, cos_a]
            ], dtype=np.float32)
        else:
            rot = np.array([
                [1, 0, 0],
                [0, cos_a, -sin_a],
                [0, sin_a, cos_a]
            ], dtype=np.float32)
        coords = coords @ rot.T
        return coords, feats, labels


class RandomScale:
    def __init__(self, scale_range=(0.95, 1.05)):
        self.scale_range = scale_range

    def __call__(self, coords, feats=None, labels=None):
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        coords = coords * scale
        return coords, feats, labels


class RandomFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, coords, feats=None, labels=None):
        if np.random.rand() < self.p:
            coords[:, 0] = -coords[:, 0]
        if np.random.rand() < self.p:
            coords[:, 1] = -coords[:, 1]
        return coords, feats, labels
