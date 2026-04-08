import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import torch
from torch.utils.data import DataLoader


def plot_samples(dataset, title: str, n_samples: int = 10, remove_label: bool = False) -> None:
    fig, axes = plt.subplots(1, n_samples, figsize=(15, 2))
    fig.suptitle(title, fontsize=16)
    for i in range(n_samples):
        image, label = dataset[i]
        cmap = None if image.ndim == 3 else "gray"
        axes[i].imshow(image.squeeze(), cmap=cmap)
        if not remove_label:
            axes[i].set_title(f"Label: {label}")
        axes[i].axis("off")
    plt.show()


def plot_tsne(model, dataloader: DataLoader, device: torch.device) -> None:
    model.eval()
    features = []
    labels = []
    with torch.no_grad():
        for data, label in dataloader:
            data = data.to(device)
            _, _, latent = model.single_step_forward(data)
            features.append(latent.cpu().numpy())
            labels.append(label.numpy())
    features = np.concatenate(features)
    labels = np.concatenate(labels)

    tsne = TSNE(n_components=2, perplexity=50, n_iter=300)
    tsne_results = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
    for ul, color in zip(unique_labels, colors):
        idx = labels == ul
        label_name = "OOD" if ul == 10 else str(ul)
        plt.scatter(tsne_results[idx, 0], tsne_results[idx, 1], color=color, alpha=0.7, label=label_name)
    plt.legend(title="Classes")
    plt.title("t-SNE Visualization of Latent Space (Including OOD)")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.show()
