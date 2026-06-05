"""
CGA attention weight heatmap: how much the model attends to each modality,
split by Truth/Lie labels.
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
from modules.context_attention import ContextGuidedAttention


def extract_attention(model, dataloader, device):
    """Extract CGA attention weights and labels."""
    model.eval()
    all_attn, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            vision = batch['video_x'].to(device)
            audio  = batch['audio_x'].to(device)
            openface = batch['OpenFace_x'].to(device)
            affect = batch['x_affect'].to(device)
            openface = torch.cat((affect, openface), dim=1)
            labels = batch['DD_label'].squeeze(-1)

            # Get modality features
            v_logit, v_hidden = model.vision_model(openface)
            v_feat = model.v_projector(v_hidden)

            a_logit, a_hidden = model.audio_model(audio)
            a_feat = model.a_projector(a_hidden)

            f_logit, f_hidden = model.face_model(vision)
            f_feat = model.f_projector(f_hidden)

            # Get attention weights directly from CGA
            _, attn_weights = model.fusion(v_feat, a_feat, f_feat)
            # attn_weights: [B, num_heads, 1, 3] -> average over heads -> [B, 3]
            attn = attn_weights.squeeze(2).mean(dim=1)  # [B, 3]

            all_attn.append(attn.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_attn), np.concatenate(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--baseline_ckpt', type=str, required=True,
                        help='Path to SFG baseline checkpoint (.pt)')
    parser.add_argument('--proto_ckpt', type=str, required=True,
                        help='Path to SFG+Proto checkpoint (.pt)')
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Directory containing pre-extracted .pkl features')
    parser.add_argument('--output', type=str, default='./attention_heatmap.pdf')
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

    # Load all training datasets
    dataset_configs = [{'name': 'MU3D'}, {'name': 'RLT'}, {'name': 'BagOfLies'}]
    train_data = MultiDataset_train(
        dataset_configs=dataset_configs, base_dir=args.data_root,
        balance=False, include_domain_label=True,
        transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()])
    )
    loader = DataLoader(train_data, batch_size=16, shuffle=False, num_workers=0)

    modality_names = ['Vision', 'Face', 'Audio']  # order in local_pool = [v, f, a]

    results = {}
    for name, proto_k, ckpt_path in [
        ('SFG Baseline', 0, args.baseline_ckpt),
        ('SFG + Proto', 8, args.proto_ckpt),
    ]:
        print(f"Loading {name}...")
        margs.num_prototypes = proto_k
        model = FusionModule(margs).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'], strict=False)
        print(f"  epoch {ckpt['epoch']}, acc {ckpt['best_acc']:.4f}")

        attn, labels = extract_attention(model, loader, device)
        results[name] = {'attn': attn, 'labels': labels}
        del model
        torch.cuda.empty_cache()

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for col, (title, key) in enumerate([('SFG Baseline', 'SFG Baseline'), ('SFG + Prototype', 'SFG + Proto')]):
        ax = axes[col]
        attn = results[key]['attn']
        labels = results[key]['labels']

        # Average attention per modality, split by T/L
        truth_mask = labels == 0
        lie_mask = labels == 1

        # Build 2x3 heatmap: rows = [Truth, Lie], cols = [Vision, Face, Audio]
        heatmap = np.zeros((2, 3))
        heatmap[0] = attn[truth_mask].mean(axis=0)
        heatmap[1] = attn[lie_mask].mean(axis=0)

        im = ax.imshow(heatmap, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels(modality_names, fontsize=11)
        ax.set_yticks(range(2))
        ax.set_yticklabels(['Truth', 'Lie'], fontsize=11)
        ax.set_title(title, fontsize=13, fontweight='bold')

        # Annotate
        for i in range(2):
            for j in range(3):
                ax.text(j, i, f'{heatmap[i,j]:.3f}', ha='center', va='center',
                        fontsize=12, fontweight='bold',
                        color='white' if heatmap[i,j] > 0.5 else 'black')

        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    plt.savefig(args.output, dpi=300, bbox_inches='tight')
    plt.savefig(args.output.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f"Saved to {args.output}")

    # Print
    for name in results:
        attn = results[name]['attn']
        labels = results[name]['labels']
        print(f"\n{name}:")
        print(f"  {'':>10} {'Vision':>8} {'Face':>8} {'Audio':>8}")
        for label_val, label_name in [(0, 'Truth'), (1, 'Lie')]:
            mask = labels == label_val
            mean_attn = attn[mask].mean(axis=0)
            print(f"  {label_name:>10} {mean_attn[0]:>8.4f} {mean_attn[1]:>8.4f} {mean_attn[2]:>8.4f}")

    print("\nDone!")


if __name__ == '__main__':
    main()
