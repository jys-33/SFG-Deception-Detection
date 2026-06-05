"""
Phase 1: Extract real inference results + input visuals from SFG model.

Loads trained checkpoint + test samples, runs ALL through model,
then selects best mix (correct predictions prioritized).
Saves raw input images (face, audio, AU) for animation.

Usage:
    cd SFG-Deception-Detection
    CUDA_VISIBLE_DEVICES=0 python demo_extract.py \
        --checkpoint logs/multi/best_model.pt \
        --test_dataset BoxOfLies \
        --num_samples 6 \
        --output demo_data.npz
"""
import argparse
import os
import sys
import pickle
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_loader'))

from models.fusion_net import FusionModule
from Load_RLT_face_audio_OpenFace_Affect import Normaliztion, ToTensor_test


def load_model(checkpoint_path, device):
    margs = argparse.Namespace(
        fusion=True, modalities='vaf', fusion_type='attention',
        v_model='OpenFace_Affect7_MLP_MLP', a_model='ResNet18_audio',
        f_model='ResNet18_GRU',
        v_dim=64, a_dim=512, f_dim=256, fea_dim=128,
        num_heads=4, ffn_dim=512, attn_dropout=0.1,
        projector_dropout=0.3, classifier_dropout=0.3,
        num_prototypes=8, proto_momentum=0.9, proto_temp=0.1,
    )
    model = FusionModule(margs).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.eval()
    print(f"Model loaded from epoch {ckpt['epoch']}, best_acc={ckpt['best_acc']:.4f}")
    return model, margs


def _parse_label(label):
    if isinstance(label, str):
        return int(label)
    if isinstance(label, (list, np.ndarray)):
        return int(label[0]) if len(label) > 0 else int(label)
    return int(label)


def run_inference_on_all(model, data_list, transform, device):
    """Run inference on ALL samples, return full results list."""
    all_results = []
    with torch.no_grad():
        for idx, raw_sample in enumerate(data_list):
            label = _parse_label(raw_sample['DD_label'])
            sample = {k: v for k, v in raw_sample.items()}
            sample = transform(sample)

            # Squeeze batch dims
            for key in ['video_x', 'audio_x', 'OpenFace_x', 'x_affect']:
                t = sample[key]
                while t.dim() > 2 and t.shape[0] == 1:
                    t = t.squeeze(0)
                sample[key] = t

            vision = sample['video_x'].unsqueeze(0).to(device)
            audio = sample['audio_x'].unsqueeze(0).to(device)
            openface = sample['OpenFace_x'].unsqueeze(0).to(device)
            affect = sample['x_affect'].unsqueeze(0).to(device)
            openface = torch.cat((affect, openface), dim=1)

            out = model(openface, audio, vision, return_proto=True)
            fused_logit = out[3]
            fused_feat = out[5]
            proto_module = out[7]

            # Attention
            v_feat = model.v_projector(model.vision_model(openface)[1])
            a_feat = model.a_projector(model.audio_model(audio)[1])
            f_feat = model.f_projector(model.face_model(vision)[1])
            _, attn_w = model.fusion(v_feat, a_feat, f_feat)
            attn = attn_w.squeeze(2).mean(dim=1).squeeze(0).cpu().numpy()

            probs = F.softmax(fused_logit, dim=-1).squeeze(0).cpu().numpy()
            pred = int(probs.argmax())
            conf = float(probs.max())

            feat_norm = F.normalize(fused_feat.float(), dim=1)
            sims = (feat_norm @ proto_module.prototypes.T).squeeze(0).cpu().numpy()

            all_results.append({
                'idx': idx, 'label': label, 'pred': pred, 'conf': conf,
                'correct': label == pred,
                'v_logit': out[0].squeeze(0).cpu().numpy() if out[0] is not None else np.zeros(2),
                'a_logit': out[1].squeeze(0).cpu().numpy() if out[1] is not None else np.zeros(2),
                'f_logit': out[2].squeeze(0).cpu().numpy() if out[2] is not None else np.zeros(2),
                'attn': attn,
                'proto_assign': int(sims.argmax()),
                'proto_sims': sims,
                'v_feat': v_feat.squeeze(0).cpu().numpy(),
                'a_feat': a_feat.squeeze(0).cpu().numpy(),
                'f_feat': f_feat.squeeze(0).cpu().numpy(),
                'fused_feat': fused_feat.squeeze(0).cpu().numpy(),
            })

            if (idx + 1) % 20 == 0:
                print(f"  Processed {idx+1}/{len(data_list)}")

    return all_results


def select_samples(all_results, num_samples=6):
    """Select best mix: prioritize correct predictions, balance Truth/Lie."""
    correct = [r for r in all_results if r['correct']]
    wrong = [r for r in all_results if not r['correct']]

    correct_truth = [r for r in correct if r['label'] == 0]
    correct_lie = [r for r in correct if r['label'] == 1]

    selected = []
    # Aim for: 2 correct Truth, 3 correct Lie, 1 wrong (for realism)
    n_ct = min(2, len(correct_truth))
    n_cl = min(3, len(correct_lie))
    n_w = min(1, len(wrong))

    # If not enough correct, fill with wrong
    remaining = num_samples - n_ct - n_cl - n_w
    if remaining > 0:
        n_w += remaining

    selected.extend(correct_truth[:n_ct])
    selected.extend(correct_lie[:n_cl])
    selected.extend(wrong[:n_w])

    # Sort by label for nice grouping (Truth first, then Lie)
    selected.sort(key=lambda r: (r['label'], -r['conf']))

    return selected[:num_samples]


def extract_input_visuals(raw_samples):
    """Extract raw input visuals for animation (face grid, spectrogram, AU bars)."""
    visuals = []
    for sample in raw_samples:
        vis = {}
        # Face frames: (1, 32, 224, 224, 3) -> take middle 16 frames, downsample
        face = sample['video_x']
        if face.ndim == 5:
            face = face[0]  # (32, 224, 224, 3)
        # Sample 16 evenly spaced frames
        n_frames = face.shape[0]
        frame_indices = np.linspace(0, n_frames - 1, 16, dtype=int)
        frames = face[frame_indices]  # (16, 224, 224, 3)
        # Downsample to 64x64 for animation
        import cv2
        small_frames = []
        for f in frames:
            small = cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA)
            small_frames.append(small)
        vis['face_grid'] = np.array(small_frames)  # (16, 64, 64, 3)

        # Audio spectrogram: (1, 224, 224, 3)
        audio = sample['audio_x']
        if audio.ndim == 4:
            audio = audio[0]
        vis['spectrogram'] = audio  # (224, 224, 3)

        # OpenFace AU: (1, 64, 43)
        au = sample['OpenFace_x']
        if au.ndim == 3:
            au = au[0]  # (64, 43)
        # Average over time -> (43,)
        vis['au_mean'] = au.mean(axis=0)
        vis['au_seq'] = au  # (64, 43)

        # Affect: (1, 64, 7)
        aff = sample['x_affect']
        if aff.ndim == 3:
            aff = aff[0]
        vis['affect_mean'] = aff.mean(axis=0)

        vis['videoname'] = sample.get('videoname', 'unknown')
        visuals.append(vis)

    return visuals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='logs/multi/best_model.pt')
    parser.add_argument('--test_dataset', type=str, default='BoxOfLies')
    parser.add_argument('--num_samples', type=int, default=6)
    parser.add_argument('--output', type=str, default='demo_data.npz')
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Directory containing pre-extracted .pkl feature files')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()

    device = f'cuda:{args.device}'
    torch.cuda.set_device(args.device)

    model, margs = load_model(args.checkpoint, device)

    pkl_paths = {
        'BagOfLies': os.path.join(args.data_root, 'BgOL_test_features.pkl'),
        'BoxOfLies': os.path.join(args.data_root, 'BOL_features.pkl'),
        'RLT': os.path.join(args.data_root, 'RLT_test_features.pkl'),
    }

    # Load ALL test data
    pkl_path = pkl_paths[args.test_dataset]
    print(f"Loading test data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data_list = pickle.load(f)
    print(f"  Total: {len(data_list)} samples")

    # Run inference on all
    print("\nRunning inference on all samples...")
    transform = transforms.Compose([Normaliztion(), ToTensor_test()])
    all_results = run_inference_on_all(model, data_list, transform, device)

    # Stats
    n_correct = sum(1 for r in all_results if r['correct'])
    print(f"\nOverall: {n_correct}/{len(all_results)} correct ({n_correct/len(all_results):.1%})")

    # Select best samples
    selected = select_samples(all_results, args.num_samples)
    print(f"\nSelected {len(selected)} samples:")
    for r in selected:
        print(f"  #{r['idx']}: label={'Truth' if r['label']==0 else 'Lie'}, "
              f"pred={'Truth' if r['pred']==0 else 'Lie'} "
              f"(conf={r['conf']:.3f}) [{'OK' if r['correct'] else 'WRONG'}]")

    # Extract input visuals for selected samples
    selected_raw = [data_list[r['idx']] for r in selected]
    print("\nExtracting input visuals...")
    visuals = extract_input_visuals(selected_raw)

    # Pack results
    out = {
        'labels': np.array([r['label'] for r in selected]),
        'predictions': np.array([r['pred'] for r in selected]),
        'confidences': np.array([r['conf'] for r in selected]),
        'v_logits': np.array([r['v_logit'] for r in selected]),
        'a_logits': np.array([r['a_logit'] for r in selected]),
        'f_logits': np.array([r['f_logit'] for r in selected]),
        'attn_weights': np.array([r['attn'] for r in selected]),
        'proto_assignments': np.array([r['proto_assign'] for r in selected]),
        'proto_similarities': np.array([r['proto_sims'] for r in selected]),
        'v_feats': np.array([r['v_feat'] for r in selected]),
        'a_feats': np.array([r['a_feat'] for r in selected]),
        'f_feats': np.array([r['f_feat'] for r in selected]),
        'fused_feats': np.array([r['fused_feat'] for r in selected]),
        # Input visuals (object arrays)
        'face_grids': np.array([v['face_grid'] for v in visuals], dtype=object),
        'spectrograms': np.array([v['spectrogram'] for v in visuals], dtype=object),
        'au_means': np.array([v['au_mean'] for v in visuals]),
        'au_seqs': np.array([v['au_seq'] for v in visuals], dtype=object),
        'affect_means': np.array([v['affect_mean'] for v in visuals]),
        'videonames': np.array([v['videoname'] for v in visuals]),
    }

    np.savez(args.output, **out)
    print(f"\nSaved to {args.output}")
    print(f"  {len(selected)} samples, {sum(r['correct'] for r in selected)} correct")


if __name__ == '__main__':
    main()
