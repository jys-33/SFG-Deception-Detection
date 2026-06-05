"""
t-SNE visualization of per-modality features colored by 6 classes
(modality × Truth/Lie): shows whether prototype alignment helps
separate truth/lie within each modality.

Uses in-domain MU3D training data.
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_loader'))

from Load_MultiDataset import MultiDataset_train
from Load_RLT_face_audio_OpenFace_Affect import RandomHorizontalFlip, ToTensor, Normaliztion
from models.fusion_net import FusionModule


def extract_features(model, dataloader, device):
    """Extract per-modality 128-d features and labels from a model."""
    model.eval()
    all_v, all_a, all_f, all_labels = [], [], [], []

    with torch.no_grad():
        for batch in dataloader:
            vision = batch['video_x'].to(device)        # [B, 3, 32, 224, 224]
            audio  = batch['audio_x'].to(device)         # [B, 3, 224, 224]
            openface = batch['OpenFace_x'].to(device)    # [B, 43, 64]
            affect = batch['x_affect'].to(device)        # [B, 7, 64]
            openface = torch.cat((affect, openface), dim=1)  # [B, 50, 64]
            labels = batch['DD_label'].squeeze(-1)       # [B]

            out = model(openface, audio, vision, return_fused_feat=True)
            feature_list = out[4]

            feats = []
            for ft in feature_list:
                if ft.dim() == 3:
                    ft = ft.squeeze(-1)
                feats.append(ft)

            if len(feats) == 3:
                all_v.append(feats[0].cpu())
                all_a.append(feats[1].cpu())
                all_f.append(feats[2].cpu())
            elif len(feats) == 2:
                all_v.append(feats[0].cpu())
                all_a.append(feats[1].cpu())
            all_labels.append(labels)

    return (torch.cat(all_v).numpy(),
            torch.cat(all_a).numpy(),
            torch.cat(all_f).numpy(),
            torch.cat(all_labels).numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--baseline_ckpt', type=str, required=True,
                        help='Path to SFG baseline checkpoint (.pt)')
    parser.add_argument('--proto_ckpt', type=str, required=True,
                        help='Path to SFG+Proto checkpoint (.pt)')
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Directory containing pre-extracted .pkl features')
    parser.add_argument('--output', type=str, default='./tsne_comparison_6cls.pdf')
    parser.add_argument('--max_samples', type=int, default=500,
                        help='Subsample per modality-label group for t-SNE speed')
    args = parser.parse_args()

    device = f'cuda:{args.device}'
    torch.cuda.set_device(args.device)

    margs = argparse.Namespace(
        fusion=True, modalities='vaf', fusion_type='attention',
        v_model='OpenFace_Affect7_MLP_MLP', a_model='ResNet18_audio', f_model='ResNet18_GRU',
        v_dim=64, a_dim=512, f_dim=256, fea_dim=128,
        num_heads=4, ffn_dim=512, attn_dropout=0.1,
        projector_dropout=0.3, classifier_dropout=0.3,
        num_prototypes=0, proto_momentum=0.9, proto_temp=0.1,
    )

    # Load in-domain training data (MU3D only for cleaner visualization)
    dataset_configs = [{'name': 'MU3D'}]
    train_data = MultiDataset_train(
        dataset_configs=dataset_configs,
        base_dir=args.data_root,
        balance=False,
        include_domain_label=False,
        transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()])
    )
    loader = DataLoader(train_data, batch_size=16, shuffle=False, num_workers=0)

    results = {}

    # ---------- Baseline SFG ----------
    print("Loading SFG baseline...")
    margs.num_prototypes = 0
    model_base = FusionModule(margs).to(device)
    ckpt = torch.load(args.baseline_ckpt, map_location=device)
    model_base.load_state_dict(ckpt['model_state_dict'], strict=False)
    print(f"  Loaded epoch {ckpt['epoch']}, acc {ckpt['best_acc']:.4f}")

    v, a, f_, labels = extract_features(model_base, loader, device)
    results['baseline'] = {'v': v, 'a': a, 'f': f_, 'labels': labels}
    del model_base
    torch.cuda.empty_cache()

    # ---------- SFG + Proto ----------
    print("Loading SFG+Proto...")
    margs.num_prototypes = 8
    model_proto = FusionModule(margs).to(device)
    ckpt = torch.load(args.proto_ckpt, map_location=device)
    model_proto.load_state_dict(ckpt['model_state_dict'], strict=False)
    print(f"  Loaded epoch {ckpt['epoch']}, acc {ckpt['best_acc']:.4f}")

    v, a, f_, labels = extract_features(model_proto, loader, device)
    results['proto'] = {'v': v, 'a': a, 'f': f_, 'labels': labels}
    del model_proto
    torch.cuda.empty_cache()

    # ---------- t-SNE with 6 classes (modality x T/L) ----------
    print("Running t-SNE (6 classes: modality x Truth/Lie)...")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    modality_names = ['Vision', 'Audio', 'Face']
    modality_keys = ['v', 'a', 'f']

    # 6 classes: Vision+T, Vision+L, Audio+T, Audio+L, Face+T, Face+L
    # Truth=0, Lie=1
    # High-contrast colors across modalities, solid/hollow for T/L
    color_map = {
        (0, 0): '#e6194b',   # Vision+Truth: red
        (0, 1): '#f58231',   # Vision+Lie: orange
        (1, 0): '#3cb44b',   # Audio+Truth: green
        (1, 1): '#42d4f4',   # Audio+Lie: cyan
        (2, 0): '#4363d8',   # Face+Truth: blue
        (2, 1): '#911eb4',   # Face+Lie: purple
    }
    label_map = {
        (0, 0): 'Vision-T',
        (0, 1): 'Vision-L',
        (1, 0): 'Audio-T',
        (1, 1): 'Audio-L',
        (2, 0): 'Face-T',
        (2, 1): 'Face-L',
    }
    marker_map = {
        0: 'o',   # Truth: circle
        1: 'D',   # Lie: diamond
    }

    for col, (title, key) in enumerate([('SFG Baseline', 'baseline'), ('SFG + Prototype', 'proto')]):
        ax = axes[col]
        data = results[key]
        labels_arr = data['labels']

        # Stack all modalities: [N*3, 128]
        all_feats = np.concatenate([data[k] for k in modality_keys], axis=0)
        # modality index for each point
        modality_idx = np.concatenate([
            np.full(len(data[k]), i) for i, k in enumerate(modality_keys)
        ])
        # truth/lie label for each point (repeated 3x for 3 modalities)
        all_labels = np.concatenate([labels_arr for _ in modality_keys])

        # Subsample per 6-class group for balanced visualization
        np.random.seed(42)
        indices = []
        for m in range(3):
            for tl in [0, 1]:
                mask = (modality_idx == m) & (all_labels == tl)
                group_idx = np.where(mask)[0]
                if len(group_idx) > args.max_samples:
                    group_idx = np.random.choice(group_idx, args.max_samples, replace=False)
                indices.append(group_idx)
        indices = np.concatenate(indices)
        all_feats = all_feats[indices]
        modality_idx = modality_idx[indices]
        all_labels = all_labels[indices]

        # t-SNE
        tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
        emb = tsne.fit_transform(all_feats)

        # Plot each of the 6 groups
        for m in range(3):
            for tl in [0, 1]:
                mask = (modality_idx == m) & (all_labels == tl)
                color = color_map[(m, tl)]
                marker = marker_map[tl]
                label = label_map[(m, tl)]
                ax.scatter(emb[mask, 0], emb[mask, 1],
                          c=color, marker=marker, s=14, alpha=0.6,
                          label=label, edgecolors='none')

        ax.set_title(title, fontsize=14, fontweight='bold')
        # Show axis with ticks to avoid scaling complaints
        ax.set_xlabel('t-SNE 1', fontsize=10)
        ax.set_ylabel('t-SNE 2', fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if col == 0:
            ax.legend(loc='upper left', fontsize=7.5, ncol=2, framealpha=0.9, markerscale=1.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.savefig(args.output, dpi=300, bbox_inches='tight')
    plt.savefig(args.output.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved to {args.output}")
    print("Done!")


if __name__ == '__main__':
    main()
