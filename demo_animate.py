"""
Phase 2: Generate demo animation with input visuals + pipeline flow.

Creates an mp4 showing real input data → feature extraction → inference.

Usage:
    cd SFG-Deception-Detection
    python demo_animate.py --input demo_data.npz --output demo_sfg.mp4
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

import imageio_ffmpeg
matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()

# ── Colors ──
C = {
    'bg': '#0d1117', 'bg2': '#161b22', 'bg3': '#21262d',
    'txt': '#e6edf3', 'dim': '#7d8590',
    'red': '#f85149', 'blue': '#58a6ff', 'purple': '#bc8cff',
    'green': '#3fb950', 'orange': '#d29922', 'pink': '#f778ba',
    'cyan': '#39d2c0',
    'truth': '#3fb950', 'lie': '#f85149',
}

SPEC_CMAP = LinearSegmentedColormap.from_list('spec', ['#0d1117', '#1f6feb', '#58a6ff', '#d29922', '#f85149'])


class DemoV2:
    def __init__(self, data, fps=10):
        self.data = data
        self.fps = fps
        self.n = len(data['labels'])

        # Timing
        self.f_title = 3 * fps
        self.f_arch = 5 * fps
        self.f_per_sample = 10 * fps  # 10s per sample
        self.f_summary = 4 * fps
        self.total = self.f_title + self.f_arch + self.n * self.f_per_sample + self.f_summary

        self.fig = plt.figure(figsize=(16, 9), facecolor=C['bg'])
        self.fig.subplots_adjust(0, 0, 1, 1)

    # ── Helpers ──
    def _box(self, ax, xy, w, h, color, label='', fontsize=10, alpha=1.0, ec='white', lw=1.5):
        x, y = xy
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025",
                                        facecolor=color, edgecolor=ec, linewidth=lw, alpha=alpha)
        ax.add_patch(rect)
        if label:
            ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                    fontsize=fontsize, color='white', fontweight='bold')
        return rect

    def _arrow(self, ax, s, e, color='white', lw=2):
        ax.annotate('', xy=e, xytext=s,
                     arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                     connectionstyle='arc3,rad=0'))

    def _center(self, text, y=.5, fontsize=24, color=C['txt'], weight='bold'):
        self.fig.text(.5, y, text, ha='center', va='center', fontsize=fontsize,
                      color=color, fontweight=weight, fontfamily='sans-serif')

    def _progress(self, seg_start, seg_dur, local_frame):
        return np.clip((local_frame - seg_start) / max(seg_dur, 1), 0, 1)

    # ════════════════════════════════════════
    #  Scene 1: Title
    # ════════════════════════════════════════
    def scene_title(self, f):
        self.fig.clf()
        p = f / self.f_title

        if p > 0.0:
            alpha = np.clip(p / 0.2, 0, 1)
            self._center('SFG', y=.62, fontsize=56, color=C['red'])
        if p > 0.25:
            self._center('Selective Fusion Group', y=.50, fontsize=30, color=C['txt'])
        if p > 0.5:
            self._center('Multimodal Deception Detection', y=.38, fontsize=20, color=C['blue'])
        if p > 0.75:
            self._center('Real Inference Demo  ·  OOD Test on BoxOfLies', y=.28, fontsize=14, color=C['dim'])

    # ════════════════════════════════════════
    #  Scene 2: Architecture
    # ════════════════════════════════════════
    def scene_arch(self, f):
        self.fig.clf()
        p = f / self.f_arch
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.set_facecolor(C['bg']); ax.axis('off')

        ax.text(8, 8.4, 'Model Architecture', ha='center', fontsize=20, color=C['txt'], fontweight='bold')

        # ── Inputs (0-20%) ──
        if p > 0.05:
            a = np.clip((p - .05) / .15, 0, 1)
            for y, lbl, c in [(6.8, 'Vision\nOpenFace AU', C['red']),
                               (4.5, 'Audio\nMel-Spectrogram', C['blue']),
                               (2.2, 'Face\nVideo Frames', C['purple'])]:
                self._box(ax, (.5, y), 2.2, 1.2, c, lbl, fontsize=9, alpha=a)

        # ── Projectors (20-40%) ──
        if p > 0.25:
            a = np.clip((p - .25) / .15, 0, 1)
            for y, dim, c in [(6.8, '64→128', C['red']),
                               (4.5, '512→128', C['blue']),
                               (2.2, '256→128', C['purple'])]:
                self._box(ax, (3.8, y), 1.8, 1.2, C['bg3'], dim, fontsize=9, alpha=a, ec=c, lw=2)
                if a > .5:
                    ax.text(4.7, y + 1.4, 'LightProjector', ha='center', fontsize=6.5, color=C['dim'], style='italic')

        # Arrows: input → projector
        if p > 0.3:
            for y in [7.4, 5.1, 2.8]:
                self._arrow(ax, (2.75, y), (3.75, y))

        # ── CGA Attention (40-60%) ──
        if p > 0.45:
            a = np.clip((p - .45) / .15, 0, 1)
            self._box(ax, (6.8, 3.2), 2.5, 3.0, C['orange'],
                      'CGA\nContext-Guided\nAttention\n4-head', fontsize=10, alpha=a)

        # Arrows: projector → attention
        if p > 0.5:
            for ys, ye in [(7.4, 5.7), (5.1, 4.7), (2.8, 3.7)]:
                self._arrow(ax, (5.65, ys), (6.75, ye))

        # ── Classifier (60-80%) ──
        if p > 0.65:
            a = np.clip((p - .65) / .15, 0, 1)
            self._box(ax, (10.5, 4.0), 2.2, 1.5, C['cyan'], 'Classifier\n128 → 64 → 2', fontsize=10, alpha=a)

        if p > 0.7:
            self._arrow(ax, (9.35, 4.7), (10.45, 4.7))

        # ── Prototype (80%+) ──
        if p > 0.8:
            a = np.clip((p - .8) / .1, 0, 1)
            self._box(ax, (6.8, 0.8), 2.5, 1.2, C['purple'], 'Sinkhorn Prototype\nK=8', fontsize=9, alpha=a)

        # ── Output arrow ──
        if p > 0.85:
            self._arrow(ax, (12.75, 4.75), (13.5, 4.75))
            ax.text(14.1, 4.75, 'Truth / Lie', ha='center', va='center',
                    fontsize=14, color=C['green'], fontweight='bold')

    # ════════════════════════════════════════
    #  Scene 3: Per-sample with input visuals
    # ════════════════════════════════════════
    def scene_sample(self, frame, idx):
        self.fig.clf()
        local = frame - self.f_title - self.f_arch - idx * self.f_per_sample
        p = local / self.f_per_sample

        label = int(self.data['labels'][idx])
        pred = int(self.data['predictions'][idx])
        conf = float(self.data['confidences'][idx])
        attn = self.data['attn_weights'][idx]
        v_logit = self.data['v_logits'][idx]
        a_logit = self.data['a_logits'][idx]
        f_logit = self.data['f_logits'][idx]
        proto_sims = self.data['proto_similarities'][idx]
        proto_assign = int(self.data['proto_assignments'][idx])
        correct = label == pred
        vname = str(self.data['videonames'][idx]) if 'videonames' in self.data else f'Sample {idx+1}'

        gs = GridSpec(2, 5, figure=self.fig, hspace=.32, wspace=.28,
                      left=.04, right=.97, top=.91, bottom=.05)

        # Header
        lbl_s = 'Truth' if label == 0 else 'Lie'
        self.fig.text(.5, .965, f'Sample {idx+1}/{self.n}   |   GT: {lbl_s}   |   {vname}',
                      ha='center', fontsize=13, color=C['txt'], fontweight='bold')

        # ─── Row 1: Input Visuals ───
        # [1a] Face grid
        if p > 0.0:
            ax = self.fig.add_subplot(gs[0, 0])
            ax.set_facecolor(C['bg2'])
            ax.set_title('Face Frames', fontsize=9, color=C['txt'], pad=6)
            face_grid = np.asarray(self.data['face_grids'][idx]).astype(np.float64)  # (16, 64, 64, 3)
            # Build 4x4 grid of frames
            grid_img = np.zeros((256, 256, 3), dtype=np.uint8)
            for gi in range(4):
                for gj in range(4):
                    fidx = gi * 4 + gj
                    if fidx < len(face_grid):
                        frame_img = face_grid[fidx]
                        # Normalize to 0-255
                        fmin, fmax = frame_img.min(), frame_img.max()
                        if fmax > fmin:
                            frame_img = ((frame_img - fmin) / (fmax - fmin) * 255).astype(np.uint8)
                        else:
                            frame_img = np.zeros_like(frame_img, dtype=np.uint8)
                        grid_img[gi*64:(gi+1)*64, gj*64:(gj+1)*64] = frame_img
            # Animate: reveal left to right
            reveal = int(np.clip(p / 0.3, 0, 1) * 256)
            display = grid_img.copy()
            display[:, reveal:] = 0
            ax.imshow(display)
            ax.set_xticks([]); ax.set_yticks([])

        # [1b] Audio spectrogram
        if p > 0.05:
            ax = self.fig.add_subplot(gs[0, 1])
            ax.set_facecolor(C['bg2'])
            ax.set_title('Audio Spectrogram', fontsize=9, color=C['txt'], pad=6)
            spec = np.asarray(self.data['spectrograms'][idx]).astype(np.float64)  # (224, 224, 3)
            # Convert to grayscale intensity for display
            spec_gray = spec.mean(axis=2) if spec.ndim == 3 else spec
            reveal = np.clip((p - 0.05) / 0.25, 0, 1)
            masked = spec_gray.copy()
            mask_col = int(reveal * spec_gray.shape[1])
            masked[:, mask_col:] = spec_gray.min()
            ax.imshow(masked, cmap=SPEC_CMAP, aspect='auto')
            ax.set_xticks([]); ax.set_yticks([])

        # [1c] OpenFace AU bars
        if p > 0.1:
            ax = self.fig.add_subplot(gs[0, 2])
            ax.set_facecolor(C['bg2'])
            ax.set_title('OpenFace AUs (avg)', fontsize=9, color=C['txt'], pad=6)
            au = self.data['au_means'][idx]  # (43,)
            anim = np.clip((p - 0.1) / 0.2, 0, 1)
            display_au = au[:20] * anim  # Show first 20 AUs
            colors = [C['red'] if v > 0 else C['bg3'] for v in display_au]
            ax.bar(range(20), display_au, color=colors, width=.7)
            ax.set_xlim(-.5, 19.5)
            ax.set_ylim(0, max(au[:20].max() * 1.1, 0.1))
            ax.set_xlabel('AU index', fontsize=7, color=C['dim'])
            ax.tick_params(colors=C['dim'], labelsize=6)
            for s in ax.spines.values(): s.set_color(C['bg3'])

        # [1d] Data flow mini diagram
        if p > 0.2:
            ax = self.fig.add_subplot(gs[0, 3])
            ax.set_facecolor(C['bg2'])
            ax.set_title('Feature Extraction', fontsize=9, color=C['txt'], pad=6)
            ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
            anim = np.clip((p - 0.2) / 0.15, 0, 1)

            boxes = [
                (1, 8, 2, 1.2, C['red'], 'V 64'),
                (1, 5.5, 2, 1.2, C['blue'], 'A 512'),
                (1, 3, 2, 1.2, C['purple'], 'F 256'),
                (4.5, 5.5, 2, 1.5, C['bg3'], '→128'),
                (7.5, 5.5, 2, 1.5, C['orange'], 'CGA'),
            ]
            arrows = [((3, 8.6), (4.5, 6.25)), ((3, 6.1), (4.5, 6.25)),
                       ((3, 3.6), (4.5, 6.25)), ((6.5, 6.25), (7.5, 6.25))]

            for i, (bx, by, bw, bh, bc, bl) in enumerate(boxes):
                ba = np.clip((anim - i * .12) / .2, 0, 1)
                if ba > 0:
                    r = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.1",
                                                 facecolor=bc, edgecolor='white', lw=1, alpha=ba)
                    ax.add_patch(r)
                    ax.text(bx+bw/2, by+bh/2, bl, ha='center', va='center',
                            fontsize=9, color='white', fontweight='bold', alpha=ba)
            for i, (s, e) in enumerate(arrows):
                if anim > .2 + i * .15:
                    ax.annotate('', xy=e, xytext=s, arrowprops=dict(arrowstyle='->', color='white', lw=1.5))

        # [1e] Prediction probabilities per modality
        if p > 0.25:
            ax = self.fig.add_subplot(gs[0, 4])
            ax.set_facecolor(C['bg2'])
            ax.set_title('Per-Modality P(Lie)', fontsize=9, color=C['txt'], pad=6)
            anim = np.clip((p - 0.25) / 0.2, 0, 1)

            logits = [v_logit, a_logit, f_logit]
            colors = [C['red'], C['blue'], C['purple']]
            names = ['Vision', 'Audio', 'Face']
            lie_probs = []
            for lg in logits:
                s = np.exp(lg) / np.exp(lg).sum()
                lie_probs.append(s[1] * anim)

            bars = ax.barh(range(3), lie_probs, color=colors, height=.5, alpha=.85)
            ax.set_yticks(range(3))
            ax.set_yticklabels(names, fontsize=9, color=C['txt'])
            ax.set_xlim(0, 1)
            ax.axvline(.5, color='white', ls='--', alpha=.3, lw=.8)
            ax.set_xlabel('P(Lie)', fontsize=7, color=C['dim'])
            ax.tick_params(colors=C['dim'], labelsize=7)
            for s in ax.spines.values(): s.set_color(C['bg3'])
            if anim > .8:
                for i, v in enumerate(lie_probs):
                    ax.text(v + .02, i, f'{v:.2f}', va='center', fontsize=8, color='white')

        # ─── Row 2: Inference results ───
        # [2a+b] CGA Attention + Proto similarity (combined)
        if p > 0.35:
            ax = self.fig.add_subplot(gs[1, 0:2])
            ax.set_facecolor(C['bg2'])
            ax.set_title('CGA Attention & Prototype Similarity', fontsize=10, color=C['txt'], pad=8)
            anim_a = np.clip((p - 0.35) / 0.2, 0, 1)
            anim_p = np.clip((p - 0.45) / 0.2, 0, 0, )  # proto slightly delayed

            # Attention bars (left half)
            attn_labels = ['Vision', 'Face', 'Audio']
            attn_colors = [C['red'], C['purple'], C['blue']]
            x_attn = np.arange(3)
            display_attn = attn * anim_a
            ax.bar(x_attn - .15, display_attn, color=attn_colors, width=.25, alpha=.85, label='Attention')

            # Proto similarity (right half)
            x_proto = np.arange(8) + 3.5
            display_sim = proto_sims * np.clip((p - 0.45) / 0.2, 0, 1)
            proto_colors = [C['orange'] if i == proto_assign else '#555588' for i in range(8)]
            ax.bar(x_proto, display_sim, color=proto_colors, width=.6, alpha=.85, label='Proto Sim')

            ax.set_xticks(list(x_attn - .15) + list(x_proto))
            ax.set_xticklabels(attn_labels + [f'P{i}' for i in range(8)], fontsize=7, color=C['dim'])
            ax.set_ylim(0, 1.05)
            ax.tick_params(colors=C['dim'], labelsize=7)
            for s in ax.spines.values(): s.set_color(C['bg3'])
            ax.legend(loc='upper right', fontsize=7, framealpha=0)

            if anim_a > .8:
                for i, w in enumerate(attn):
                    ax.text(i - .15, w + .02, f'{w:.2f}', ha='center', fontsize=7, color='white')
            if proto_sims.max() > 0.01 and np.clip((p-.45)/.2,0,1) > .8:
                ax.text(proto_assign + 3.5, proto_sims[proto_assign] + .02,
                        f'★ P{proto_assign}', ha='center', fontsize=8, color=C['orange'], fontweight='bold')

        # [2c+d] Prediction result + confidence
        if p > 0.55:
            ax = self.fig.add_subplot(gs[1, 2:4])
            ax.set_facecolor(C['bg2'])
            ax.set_title('Prediction', fontsize=10, color=C['txt'], pad=8)
            ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')

            anim_r = np.clip((p - 0.55) / 0.2, 0, 1)
            pred_color = C['truth'] if pred == 0 else C['lie']
            pred_name = 'Truth' if pred == 0 else 'Lie'

            # Confidence bar
            bar_w = conf * 8 * anim_r
            rect = mpatches.FancyBboxPatch((1, 2), bar_w, 1.5, boxstyle="round,pad=0.15",
                                            facecolor=pred_color, edgecolor='white', lw=2, alpha=.8)
            ax.add_patch(rect)

            if anim_r > .4:
                ax.text(5, 5, f'Prediction: {pred_name}', ha='center', fontsize=22,
                        color=pred_color, fontweight='bold')
                ax.text(5, 1.2, f'Confidence: {conf:.1%}', ha='center', fontsize=14, color=C['txt'])
            if anim_r > .8:
                mark = '✓ CORRECT' if correct else '✗ INCORRECT'
                mc = C['truth'] if correct else C['lie']
                ax.text(9.5, .3, mark, ha='right', fontsize=12, color=mc, fontweight='bold')

        # [2e] Summary text
        if p > 0.65:
            ax = self.fig.add_subplot(gs[1, 4])
            ax.set_facecolor(C['bg2'])
            ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
            ax.set_title('Detail', fontsize=9, color=C['txt'], pad=6)

            anim_d = np.clip((p - 0.65) / 0.15, 0, 1)
            details = [
                ('Vision', v_logit, C['red'], attn[0]),
                ('Face', f_logit, C['purple'], attn[1]),
                ('Audio', a_logit, C['blue'], attn[2]),
            ]
            for i, (name, lg, color, w) in enumerate(details):
                if anim_d > i * .25:
                    probs = np.exp(lg) / np.exp(lg).sum()
                    y = 8 - i * 2.8
                    ax.text(.5, y, f'{name}:', fontsize=10, color=color, fontweight='bold')
                    ax.text(.5, y-1, f'T={probs[0]:.2f}  L={probs[1]:.2f}  Attn={w:.2f}',
                            fontsize=8.5, color=C['txt'])

    # ════════════════════════════════════════
    #  Scene 4: Summary
    # ════════════════════════════════════════
    def scene_summary(self, f):
        self.fig.clf()
        p = f / self.f_summary

        labels = self.data['labels']
        preds = self.data['predictions']
        confs = self.data['confidences']
        acc = np.mean(labels == preds)
        n_correct = int(np.sum(labels == preds))

        gs = GridSpec(1, 2, figure=self.fig, wspace=.3, left=.08, right=.94, top=.88, bottom=.1)
        self.fig.text(.5, .95, 'Summary  ·  SFG Inference on BoxOfLies (OOD)',
                      ha='center', fontsize=17, color=C['txt'], fontweight='bold')

        if p > 0.1:
            ax = self.fig.add_subplot(gs[0, 0])
            ax.set_facecolor(C['bg2'])
            ax.set_title('Per-Sample Results', fontsize=11, color=C['txt'], pad=8)
            show_n = min(self.n, int((p - .1) / .08 * self.n))
            for i in range(show_n):
                y = self.n - i - 1
                c = labels[i] == preds[i]
                bar_c = C['truth'] if c else C['lie']
                mark = '✓' if c else '✗'
                ax.barh(y, confs[i], color=bar_c, height=.55, alpha=.7)
                ax.text(-.05, y, f'S{i+1}', ha='right', va='center', fontsize=9, color=C['dim'])
                ax.text(confs[i] + .02, y, f'{mark} {"T" if preds[i]==0 else "L"} ({confs[i]:.0%})',
                        va='center', fontsize=8, color='white')
            ax.set_xlim(-.4, 1.3)
            ax.set_ylim(-.5, self.n - .5)
            ax.set_yticks([])
            ax.tick_params(colors=C['dim'])
            for s in ax.spines.values(): s.set_color(C['bg3'])

        if p > 0.4:
            ax = self.fig.add_subplot(gs[0, 1])
            ax.set_facecolor(C['bg2'])
            ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
            ax.set_title('Metrics', fontsize=11, color=C['txt'], pad=8)
            af = np.clip((p - .4) / .2, 0, 1)
            lines = [
                (f'Accuracy:  {acc:.0%}  ({n_correct}/{self.n})',
                 C['truth'] if acc > .5 else C['lie']),
                (f'Truth samples: {int(np.sum(labels == 0))}', C['txt']),
                (f'Lie samples:  {int(np.sum(labels == 1))}', C['txt']),
                (f'Mean confidence: {confs.mean():.1%}', C['txt']),
            ]
            for i, (txt, color) in enumerate(lines):
                if af > i * .2:
                    ax.text(1, 8 - i * 1.8, txt, fontsize=13, color=color,
                            fontweight='bold' if i == 0 else 'normal',
                            alpha=np.clip((af - i*.2)/.2, 0, 1))
            if af > .8:
                ax.text(1, 1, 'SFG+Proto (K=8) · LightProjector + CGA\n'
                        'CDAN Domain Adaptation · 128-dim shared space',
                        fontsize=8, color=C['dim'], style='italic', linespacing=1.5)

    # ════════════════════════════════════════
    #  Update
    # ════════════════════════════════════════
    def update(self, f):
        if f < self.f_title:
            self.scene_title(f)
        elif f < self.f_title + self.f_arch:
            self.scene_arch(f - self.f_title)
        elif f < self.f_title + self.f_arch + self.n * self.f_per_sample:
            idx = (f - self.f_title - self.f_arch) // self.f_per_sample
            self.scene_sample(f, min(idx, self.n - 1))
        else:
            self.scene_summary(f - self.f_title - self.f_arch - self.n * self.f_per_sample)

    def save(self, path, dpi=100):
        print(f"Rendering {self.total} frames at {self.fps} fps ({self.total/self.fps:.0f}s)")
        anim = FuncAnimation(self.fig, self.update, frames=self.total,
                             interval=1000 // self.fps, blit=False)
        writer = 'ffmpeg'
        extra_args = ['-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20']
        anim.save(path, writer=writer, fps=self.fps, dpi=dpi,
                  savefig_kwargs={'facecolor': C['bg']}, extra_args=extra_args)
        mb = os.path.getsize(path) / 1e6
        print(f"Saved: {path} ({mb:.1f} MB)")
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='demo_data.npz')
    parser.add_argument('--output', default='demo_sfg.mp4')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--dpi', type=int, default=100)
    args = parser.parse_args()

    data = dict(np.load(args.input, allow_pickle=True))
    print(f"Loaded {len(data['labels'])} samples")
    for i in range(len(data['labels'])):
        lbl = 'Truth' if data['labels'][i] == 0 else 'Lie'
        prd = 'Truth' if data['predictions'][i] == 0 else 'Lie'
        ok = '✓' if data['labels'][i] == data['predictions'][i] else '✗'
        print(f"  S{i+1}: {lbl} → {prd} ({data['confidences'][i]:.1%}) {ok}")

    demo = DemoV2(data, fps=args.fps)
    demo.save(args.output, dpi=args.dpi)


if __name__ == '__main__':
    main()
