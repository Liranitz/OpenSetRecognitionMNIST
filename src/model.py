import torch
from torch import nn
import torch.nn.functional as F


class ConvAutoEncoder(nn.Module):
    """Convolutional Autoencoder used as backbone."""

    def __init__(self, img_shape, num_labels, dropout_rate=0.25):
        super().__init__()
        self.img_shape = img_shape
        self.num_labels = num_labels

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),
            nn.MaxPool2d(2, 2),
        )

        self.flatten = nn.Linear(64 * 3 * 3, 256)

        self.unflatten = nn.Sequential(
            nn.Linear(256, 64 * 3 * 3),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.ConvTranspose2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.ConvTranspose2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout2d(dropout_rate),

            nn.ConvTranspose2d(32, 1, kernel_size=5, stride=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        conv_features = self.encoder(x)
        latent = self.flatten(conv_features.view(x.size(0), -1))
        unflat = self.unflatten(latent)
        unflat = unflat.view(x.size(0), 64, 3, 3)
        recon = self.decoder(unflat)
        return recon, latent


class MultiTaskConveAutoEncoder(ConvAutoEncoder):
    def __init__(self, img_shape, num_labels, dropout_rate=0.3, threshold=0.045, mc_iteration_num=20):
        super().__init__(img_shape, num_labels, dropout_rate)
        self.code_size = 256
        self.n_classes = num_labels
        self.threshold = threshold
        self.mc_iteration_num = mc_iteration_num

        self.clf = nn.Sequential(
            nn.Linear(self.code_size, self.n_classes),
            nn.LogSoftmax(dim=1),
        )

    def single_step_forward(self, x):
        conv_features = self.encoder(x)
        latent = self.flatten(conv_features.view(x.size(0), -1))
        unflat = self.unflatten(latent)
        unflat = unflat.view(x.size(0), 64, 3, 3)
        recon = self.decoder(unflat)
        preds = self.clf(latent)
        return recon, preds, latent

    def forward(self, x, th=None, eval_mode=False, ood_label=10):
        if th is None:
            th = self.threshold
        if not eval_mode:
            return self.single_step_forward(x)

        self.train()
        preds_list = []
        with torch.no_grad():
            for _ in range(self.mc_iteration_num):
                _, preds, _ = self.single_step_forward(x)
                preds_list.append(F.softmax(preds, dim=1))
        preds_stack = torch.stack(preds_list)
        mean_preds = preds_stack.mean(dim=0)
        uncertainty = preds_stack.std(dim=0).mean(dim=1)

        final_preds = torch.argmax(mean_preds, dim=1)
        final_preds[uncertainty > th] = ood_label
        return final_preds
