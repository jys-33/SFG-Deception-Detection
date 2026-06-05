# Push to GitHub — Quick Guide

This document explains how to take the prepared `SFG-Deception-Detection/` directory and publish it as a public GitHub repository.

> **Security note**: Never paste your account password into a chat or commit. GitHub no longer accepts password-based git push since 2021 — use a **Personal Access Token (PAT)** or **SSH key** instead. Since you mentioned your password earlier, please go to https://github.com/settings/security and reset it now.

---

## Step 1 — Create the GitHub repository

1. Go to https://github.com/new
2. Repository name: `SFG-Deception-Detection`
3. Description: `SFG: Selective Fusion Group for Multimodal Deception Detection`
4. Visibility: **Public** (or Private if you prefer)
5. Do **NOT** check "Initialize this repository with a README" — we already have one
6. Click **Create repository**

GitHub will show you a URL like:
```
https://github.com/<your-username>/SFG-Deception-Detection.git
```

---

## Step 2 — Set up authentication (one-time)

### Option A: Personal Access Token (easiest)

1. Go to https://github.com/settings/tokens?type=beta
2. Click **Generate new token (fine-grained)**
3. Token name: `local-push`
4. Expiration: 90 days (or longer)
5. Repository access: **Only select repositories** → choose `SFG-Deception-Detection`
6. Permissions → Repository permissions → **Contents: Read and write**
7. Click **Generate token** and copy the token (`github_pat_…`)

You'll paste this token instead of a password when pushing.

### Option B: SSH key (more convenient long-term)

```bash
# Generate (if you don't already have one)
ssh-keygen -t ed25519 -C "your_email@example.com"

# Show the public key
cat ~/.ssh/id_ed25519.pub
```

Copy the public key and add it at https://github.com/settings/keys.

---

## Step 3 — Initialize and push

On your **local machine** (not the server, since you said you'll push yourself):

```bash
# 1. Download the prepared directory from the server first.
#    From your local machine:
scp -r zjusst@<server>:/home/zjusst/xrk/SFG-Deception-Detection ./
cd SFG-Deception-Detection

# 2. Initialize git
git init
git add .
git commit -m "feat: initial release of SFG"

# 3. Add remote (use HTTPS for PAT, or SSH for key)
# HTTPS:
git remote add origin https://github.com/<your-username>/SFG-Deception-Detection.git
# SSH:
# git remote add origin git@github.com:<your-username>/SFG-Deception-Detection.git

# 4. Set the default branch name and push
git branch -M main
git push -u origin main
```

When prompted for username/password during HTTPS push, use:
- Username: your GitHub username
- Password: **the PAT token** you copied in Step 2A

---

## Step 4 — Verify and polish on GitHub

After the first push:

1. Visit `https://github.com/<your-username>/SFG-Deception-Detection`
2. Add a description and topics (e.g. `deception-detection`, `multimodal`, `pytorch`, `domain-adaptation`)
3. Pin the demo mp4 in the README (it should render automatically)
4. Optional: enable **Issues** and **Discussions**
5. Check that the `assets/demo_sfg.mp4` file plays in the README preview

---

## What's NOT in the repository (intentionally)

- `data/` — feature pkl files (~50GB total). Users download from the official MMDD 2026 channel.
- `logs/` — your local training logs/checkpoints.
- `*.pt`, `*.pth` — model weights.
- `*.npz`, `demo_data.npz` — generated demo data files.
- `__pycache__/`, virtual environments.

These are excluded by `.gitignore`. If you want to share trained checkpoints, upload them as a **GitHub Release** asset (the file size limit there is 2GB per file).

---

## Post-publication checklist

- [ ] Update the citation BibTeX in `README.md` with your actual paper / arXiv ID
- [ ] Replace `<your-username>` placeholders in `README.md`
- [ ] Add a paper PDF link or arXiv badge
- [ ] Reset your GitHub password (you exposed it earlier — do this now)
- [ ] (Optional) Set up GitHub Actions for `flake8` / `pytest`
- [ ] (Optional) Add CITATION.cff for proper academic citation

---

## Troubleshooting

**"remote: Permission denied"**
The PAT lacks write permissions, or the repo URL is wrong. Re-create the token with **Contents: Read and write**.

**"file too large"**
A `.pt`/`.pkl` slipped through `.gitignore`. Run:
```bash
git rm --cached path/to/large/file
git commit -m "chore: remove large file"
```
Then push again.

**Demo mp4 not rendering on GitHub**
GitHub renders mp4 inline only if it's smaller than 10MB and properly encoded. The current `assets/demo_sfg.mp4` is ~0.9MB, should be fine.

---

Done! 🎉
