import os
import torch
import torch.nn as nn
import numpy as np
import json

ROOT = os.path.dirname(__file__)
MODELS_DIR = os.path.join(ROOT, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

CLASS_NAMES = [
    'Adipose', 'Background', 'Debris', 'Lymphocytes', 'Mucus',
    'Smooth Muscle', 'Stroma', 'Epithelial', 'Inflammatory'
]


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=9, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class EmbeddingNet(nn.Module):
    def __init__(self, emb_size=128, in_channels=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc = nn.Linear(64, emb_size)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def save_dummy_models():
    shots = [1, 5, 10]
    for s in shots:
        # CNN
        cnn = SimpleCNN(num_classes=len(CLASS_NAMES))
        cnn_path = os.path.join(MODELS_DIR, f'cnn_{s}shot.pth')
        torch.save(cnn.state_dict(), cnn_path)

        # Embedding models (for prototypical and matching)
        emb = EmbeddingNet(emb_size=128)
        emb_path_proto = os.path.join(MODELS_DIR, f'prototypical_network_{s}shot.pth')
        emb_path_match = os.path.join(MODELS_DIR, f'matching_network_{s}shot.pth')
        torch.save(emb.state_dict(), emb_path_proto)
        torch.save(emb.state_dict(), emb_path_match)

        # Prototypes
        protos_proto = torch.randn(len(CLASS_NAMES), 128)
        proto_path_proto = os.path.join(MODELS_DIR, f'prototypes_prototypical_network_{s}shot.pt')
        torch.save(protos_proto, proto_path_proto)

        protos_match = torch.randn(len(CLASS_NAMES), 128)
        proto_path_match = os.path.join(MODELS_DIR, f'prototypes_matching_network_{s}shot.pt')
        torch.save(protos_match, proto_path_match)

        # Metrics
        metrics = {
            'accuracy': float(np.round(0.7 + 0.1 * np.random.rand(), 3)),
            'auroc': float(np.round(0.75 + 0.1 * np.random.rand(), 3)),
            'kappa': float(np.round(0.5 + 0.2 * np.random.rand(), 3))
        }
        # save same metrics for all model types for simplicity
        for model_prefix in ['cnn', 'prototypical_network', 'matching_network']:
            mp = os.path.join(MODELS_DIR, f'metrics_{model_prefix}_{s}shot.json')
            with open(mp, 'w') as f:
                json.dump(metrics, f)

        # Confusion matrix
        cm = np.random.randint(0, 50, size=(len(CLASS_NAMES), len(CLASS_NAMES))).astype(int)
        for i in range(len(CLASS_NAMES)):
            cm[i, i] += 50
        for model_prefix in ['cnn', 'prototypical_network', 'matching_network']:
            np.save(os.path.join(MODELS_DIR, f'confusion_{model_prefix}_{s}shot.npy'), cm)


if __name__ == '__main__':
    save_dummy_models()
    print('Dummy model files, prototypes, metrics, and confusion matrices created in', MODELS_DIR)
