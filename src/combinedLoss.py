import torch
from torch import nn


class SpecialLoss(nn.Module):
    """Combination of triplet, distancing, reconstruction and classification losses."""

    def __init__(self, margin: float = 0.1):
        super().__init__()
        self.margin = margin
        self.criterion = nn.MSELoss()
        self.clf_criterion = nn.NLLLoss()

    def triplet_loss(self, anchor, positive, negative):
        ap_dist = torch.norm(anchor - positive, p=2, dim=1).pow(2)
        an_dist = torch.norm(anchor - negative, p=2, dim=1).pow(2)
        loss = torch.clamp(ap_dist - an_dist + self.margin, min=0).mean()
        return loss

    def distancing_loss(self, anchor, negative):
        distance_squared = torch.norm(anchor - negative, p=2, dim=1).pow(2)
        loss = torch.clamp(self.margin - distance_squared, min=0).mean()
        return loss

    def reconstruction_loss(self, recon, target):
        return self.criterion(recon, target)

    def classification_loss(self, preds, labels):
        return self.clf_criterion(preds, labels)

    def forward(
        self,
        img,
        labels,
        recon,
        preds,
        latent_anchors,
        latent_positives,
        latent_negative,
    ):
        triplet = self.triplet_loss(latent_anchors, latent_positives, latent_negative)
        distance = self.distancing_loss(latent_anchors, latent_negative)
        recon_loss = self.reconstruction_loss(recon, img)
        clf_loss = self.classification_loss(preds, labels)
        return triplet + distance + recon_loss + clf_loss
