"""Dataset for AISE-Net: adds mask-derived centerline / radius targets.

GT derivation (plan §4/T0):
  centerline C = skeletonize(mask)
  radius     R = EDT(mask) * C        (distance to background at skeleton px)
  both rescaled: C in {0,1}, R in px / 32, clipped to 1.

Targets are computed *after* augmentation from the augmented label, so they
are exactly aligned with the image the network sees.  Validation/test return
the standard 4-tuple expected by training/validation2.py; the auxiliary
targets are only used during training.
"""
import os

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from training import augmentation
from .dataset_cag import CAGDataset2

RADIUS_SCALE = 32.0


def centerline_radius(label):
    """label: [H,W] with 0/1. Returns [2,H,W] float32 (C, R/32)."""
    mask = np.asarray(label) > 0
    if not mask.any():
        return np.zeros((2,) + mask.shape, dtype=np.float32)
    skel = skeletonize(mask)
    dt = distance_transform_edt(mask)
    rad = (dt * skel) / RADIUS_SCALE
    return np.stack([skel.astype(np.float32), np.clip(rad, 0.0, 1.0)]).astype(np.float32)


class CAGDatasetAISE(CAGDataset2):
    def __getitem__(self, index):
        if self.mode != 'train':
            return super().__getitem__(index)

        index = index % len(self)
        name = self.name_list[index]
        img_path, msk_path = self.data[index]

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype("float32")
        label = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE).astype("float32")
        image_size = (self.args.training_size[0], self.args.training_size[1])
        image = cv2.resize(image, image_size, interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, image_size, interpolation=cv2.INTER_NEAREST)
        image = image.reshape((1, image.shape[0], image.shape[1]))
        label = label.reshape((1, label.shape[0], label.shape[1]))

        tensor_img, tensor_lab = self.preprocess(image, label)
        tensor_img = tensor_img.unsqueeze(0)
        tensor_lab = tensor_lab.unsqueeze(0)

        tensor_img, tensor_lab = augmentation.random_scale_rotate_translate_2d(
            tensor_img, tensor_lab, self.args.scale, self.args.rotate, self.args.translate)
        tensor_img, tensor_lab = augmentation.crop_2d(
            tensor_img, tensor_lab, self.args.training_size, mode='random')
        tensor_img, tensor_lab = tensor_img.squeeze(0), tensor_lab.squeeze(0)

        aux = centerline_radius(tensor_lab[0].numpy())
        return tensor_img, tensor_lab, torch.from_numpy(aux)
