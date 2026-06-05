"""
Prototype assignment analysis for SFG+Proto.
Shows label distribution (truth/lie) per prototype cluster.
"""
import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_loader'))

from Load_MultiDataset import MultiDataset_train
from Load_RLT_face_audio_OpenFace_Affect import RandomHorizontalFlip, ToTensor, Normaliztion
from models.fusion_net import FusionModule


def extract_proto_assignments(model, dataloader, device):
    """Extract fused features, prototype assignments, and labels."""
    model.eval()
    all_fused, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            vision = batch['video_x'].to(device)
            audio  = batch['audio_x'].to(device)
            openface = batch['OpenFace_x'].to(device)
            affect = batch['x_affect'].to(device)
            openface = torch.cat((affect, openface), dim=1)
            labels = batch['DD_label'].squeeze(-1)

            out = model(openface, audio, vision, return_proto=True)
            # out = (v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat, modality_feats, proto_module)
            fused_feat = out[5]  # [B, 128]
            proto_module = out[7]

            all_fused.append(fused_feat.cpu())
            all_labels.append(labels)

    fused = torch.cat(all_fused)    # [N, 128]
    labels = torch.cat(all_labels)  # [N]

    # Get prototype assignments (hard)
    with torch.no_grad():
        codes = proto_module.get_codes(fused.to(device))  # [N, K]
    assignments = codes.argmax(dim=1).cpu().numpy()  # [N]

    return fused.numpy(), labels.numpy(), assignments, proto_module.prototypes.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--proto_ckpt', type=str, required=True,
                        help='Path to SFG+Proto checkpoint (.pt)')
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Directory containing pre-extracted .pkl features')
    parser.add_argument('--output', type=str, default='./proto_assignment.pdf')
    args = parser.parse_args()

    device = f'cuda:{args.device}'
    torch.cuda.set_device(args.device)

    margs = argparse.Namespace(
        fusion=True, modalities='vaf', fusion_type='attention',
        v_model='OpenFace_Affect7_MLP_MLP', a_model='ResNet18_audio', f_model='ResNet18_GRU',
        v_dim=64, a_dim=512, f_dim=256, fea_dim=128,
        num_heads=4, ffn_dim=512, attn_dropout=0.1,
        projector_dropout=0.3, classifier_dropout=0.3,
        num_prototypes=8, proto_momentum=0.9, proto_temp=0.1,
    )

    # Load all 3 training datasets
    dataset_configs = [{'name': 'MU3D'}, {'name': 'RLT'}, {'name': 'BagOfLies'}]
    train_data = MultiDataset_train(
        dataset_configs=dataset_configs,
        base_dir=args.data_root,
        balance=False,
        include_domain_label=True,
        transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()])
    )
    loader = DataLoader(train_data, batch_size=16, shuffle=False, num_workers=0)

    # Load SFG+Proto model
    print("Loading SFG+Proto...")
    model = FusionModule(margs).to(device)
    ckpt = torch.load(args.proto_ckpt, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    print(f"  Loaded epoch {ckpt['epoch']}, acc {ckpt['best_acc']:.4f}")

    fused, labels, assignments, prototypes = extract_proto_assignments(model, loader, device)
    K = prototypes.shape[0]

    # --- Figure 1: Label distribution per prototype (stacked bar) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: stacked bar chart
    ax = axes[0]
    truth_counts = np.zeros(K)
    lie_counts = np.zeros(K)
    for k in range(K):
        mask = assignments == k
        truth_counts[k] = np.sum(labels[mask] == 0)
        lie_counts[k] = np.sum(labels[mask] == 1)

    x = np.arange(K)
    ax.bar(x, truth_counts, color='#2ecc71', label='Truth', width=0.6)
    ax.bar(x, lie_counts, bottom=truth_counts, color='#e74c3c', label='Lie', width=0.6)
    ax.set_xlabel('Prototype ID', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title('Label Distribution per Prototype', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{k}' for k in range(K)])
    ax.legend(fontsize=10)

    # Add purity percentage on top
    for k in range(K):
        total = truth_counts[k] + lie_counts[k]
        if total > 0:
            purity = max(truth_counts[k], lie_counts[k]) / total * 100
            ax.text(k, total + 1, f'{purity:.0f}%', ha='center', fontsize=9, color='#555')

    # Right: heatmap of prototype-prototype cosine similarity
    ax = axes[1]
    proto_norm = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)
    sim = proto_norm @ proto_norm.T
    im = ax.imshow(sim, cmap='RdYlBu_r', vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels([f'P{k}' for k in range(K)])
    ax.set_yticklabels([f'P{k}' for k in range(K)])
    ax.set_title('Prototype Cosine Similarity', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Annotate
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f'{sim[i,j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(sim[i,j]) > 0.5 else 'black')

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.savefig(args.output, dpi=300, bbox_inches='tight')
    plt.savefig(args.output.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved to {args.output}")

    # --- Print summary ---
    print(f"\n{'Proto':>6} {'Truth':>7} {'Lie':>7} {'Total':>7} {'Purity':>7}")
    print("-" * 40)
    for k in range(K):
        total = truth_counts[k] + lie_counts[k]
        purity = max(truth_counts[k], lie_counts[k]) / total * 100 if total > 0 else 0
        dominant = 'T' if truth_counts[k] >= lie_counts[k] else 'L'
        print(f"P{k:>3}   {truth_counts[k]:>7.0f} {lie_counts[k]:>7.0f} {total:>7.0f} {purity:>6.1f}% {dominant}")
    print(f"\nTotal samples: {len(labels)}")
    print("Done!")


if __name__ == '__main__':
    main()
