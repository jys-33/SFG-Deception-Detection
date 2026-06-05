"""
Selective Fusion Training Script (Refactored)

Key changes:
1. Uses LightProjector + ContextGuidedAttention
2. CDAN uses refined 128-dim features (not 384-dim concat)
3. Entropy minimization loss REMOVED (set weight to 0)
4. Only: Classification Loss + CDAN Domain Adversarial Loss
"""
from __future__ import print_function, division
import argparse
import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from data_loader import *
from data_loader.Load_RLT_face_audio_OpenFace_Affect import RandomHorizontalFlip, ToTensor, Normaliztion, ToTensor_test
from models.fusion_net import FusionModule
import DALoss
from DANetwork import AdversarialNetwork, calc_coeff
from utils import AvgrageMeter, performances


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_train_dataset_loader(args):
    """Get training dataset loader"""
    if args.train_dataset == "RLT":
        train_data = getattr(Load_RLT_face_audio_OpenFace_Affect, args.train_dataset + '_train')(
            args.train_list, transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()]))
    elif args.train_dataset == "BagOfLies":
        train_data = getattr(Load_BagOfLies_face_audio_OpenFace_Affect, args.train_dataset + '_train')(
            args.train_list, transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()]))
    elif args.train_dataset == "BoxOfLies":
        train_data = getattr(Load_BoxOfLies_face_audio_OpenFace_Affect, args.train_dataset + '_train')(
            args.train_list, transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()]))
    elif args.train_dataset == "MU3D":
        train_data = getattr(Load_MU3D_face_audio_OpenFace_Affect, args.train_dataset + '_train')(
            args.train_list, transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()]))
    else:
        raise Exception(f"Train dataset '{args.train_dataset}' not exists!")
    return train_data


def get_test_dataset_loader(args):
    """Get test dataset loader"""
    if args.test_dataset == "RLT":
        test_data = getattr(Load_RLT_face_audio_OpenFace_Affect, args.test_dataset + '_test')(
            args.test_list, transform=transforms.Compose([Normaliztion(), ToTensor_test()]))
    elif args.test_dataset == "BagOfLies":
        test_data = getattr(Load_BagOfLies_face_audio_OpenFace_Affect, args.test_dataset + '_test')(
            args.test_list, transform=transforms.Compose([Normaliztion(), ToTensor_test()]))
    elif args.test_dataset == "BoxOfLies":
        test_data = getattr(Load_BoxOfLies_face_audio_OpenFace_Affect, args.test_dataset + '_test')(
            args.test_list, transform=transforms.Compose([Normaliztion(), ToTensor_test()]))
    elif args.test_dataset == "MU3D":
        test_data = getattr(Load_MU3D_face_audio_OpenFace_Affect, args.test_dataset + '_test')(
            args.test_list, transform=transforms.Compose([Normaliztion(), ToTensor_test()]))
    else:
        raise Exception(f"Test dataset '{args.test_dataset}' not exists!")
    return test_data


def train_test():
    """Main training and testing function"""
    # Setup
    set_seed(args.seed)

    # Create log directory
    isExists = os.path.exists(args.log)
    if not isExists:
        os.makedirs(args.log)

    log_file = open(
        args.log + '/' + args.fusion_type + "_" + args.modalities + "_" +
        args.train_dataset + "_to_" + args.test_dataset + '_log.txt', 'w')

    print("=" * 60)
    print("Selective Fusion (Refactored)")
    print("LightProjector + ContextGuidedAttention + CDAN")
    print("=" * 60)
    print(f"Train: {args.train_dataset}, Test: {args.test_dataset}")
    print(f"Modalities: {args.modalities}, Fusion: {args.fusion_type}")
    print(f"Domain Adaptation: {args.domain_adaptation}")
    print(f"Feature Dim: {args.fea_dim}")
    print(f"Entropy Loss Weight: {args.lambda_entropy} (0 = disabled)")
    print("=" * 60)

    log_file.write(f"Args: {args}\n")
    log_file.flush()

    # Initialize model
    model = FusionModule(args).cuda()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Domain adaptation network
    if args.domain_adaptation:
        # CDAN input: classifier_input_dim * num_classes
        # For attention fusion: 128 * 2 = 256
        # For concat fusion: 384 * 2 = 768 (3 modalities * 128)
        da_in_feature = model.classifier_input_dim * 2  # classifier_input_dim * num_classes
        ad_net = AdversarialNetwork(
            in_feature=da_in_feature,
            hidden_size=256,
            max_epochs=args.epochs
        ).cuda()
        print(f"Adversarial network input dim: {da_in_feature}")
        print(f"Adversarial network parameters: {sum(p.numel() for p in ad_net.parameters()):,}")

    # Optimizer
    lr = args.lr
    if args.domain_adaptation:
        optimizer = optim.AdamW(
            list(model.parameters()) + list(ad_net.parameters()),
            lr=lr,
            weight_decay=args.weight_decay
        )
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_epoch = 0

    # Training loop
    for epoch in range(args.epochs):
        scheduler.step()
        if (epoch + 1) % args.step_size == 0:
            lr *= args.gamma

        loss_meter = AvgrageMeter()
        loss_cls_meter = AvgrageMeter()
        loss_da_meter = AvgrageMeter()

        ###########################################
        #                TRAIN                    #
        ###########################################
        model.train()
        if args.domain_adaptation:
            ad_net.train()

        train_data = get_train_dataset_loader(args)
        dataloader_train = DataLoader(train_data, batch_size=args.batchsize, shuffle=True, num_workers=4, drop_last=True)

        # Target domain data for domain adaptation
        # Use batch_size=1 because test videos have variable number of clips
        if args.domain_adaptation:
            test_data = get_test_dataset_loader(args)
            dataloader_target = DataLoader(test_data, batch_size=1, shuffle=True, num_workers=4)
            target_iter = iter(dataloader_target)

        for i, sample_batched in enumerate(dataloader_train):
            # Source domain data
            inputs = sample_batched['video_x'].cuda()
            inputs_audio = sample_batched['audio_x'].cuda()
            inputs_OpenFace = sample_batched['OpenFace_x'].cuda()
            inputs_affect = sample_batched['x_affect'].cuda()
            DD_label = sample_batched['DD_label'].cuda()
            inputs_OpenFace = torch.cat((inputs_affect, inputs_OpenFace), dim=1)

            optimizer.zero_grad()

            # Forward pass - get refined features for CDAN
            v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat = model(
                inputs_OpenFace, inputs_audio, inputs,
                return_fused_feat=True  # Get refined 128-dim feature
            )

            # Classification loss
            loss_global = criterion(fused_logit, DD_label.squeeze(-1)) * args.fused_weight
            if 'v' in args.modalities and v_logit is not None:
                v_loss = criterion(v_logit, DD_label.squeeze(-1))
                loss_global += v_loss
            if 'a' in args.modalities and a_logit is not None:
                a_loss = criterion(a_logit, DD_label.squeeze(-1))
                loss_global += a_loss
            if 'f' in args.modalities and f_logit is not None:
                f_loss = criterion(f_logit, DD_label.squeeze(-1))
                loss_global += f_loss

            loss = loss_global

            # Domain adaptation loss
            if args.domain_adaptation:
                # Accumulate target samples to match source batch size
                fused_feat_t_list = []
                fused_logit_t_list = []
                
                for _ in range(args.batchsize):
                    try:
                        sample_target = next(target_iter)
                    except StopIteration:
                        target_iter = iter(dataloader_target)
                        sample_target = next(target_iter)

                    # Target domain data (no labels used)
                    inputs_t = sample_target['video_x'].cuda()
                    inputs_audio_t = sample_target['audio_x'].cuda()
                    inputs_OpenFace_t = sample_target['OpenFace_x'].cuda()
                    inputs_affect_t = sample_target['x_affect'].cuda()
                    
                    # Process first clip only (for CDAN)
                    inputs_OpenFace_t = torch.cat((inputs_affect_t[:, 0, :, :], inputs_OpenFace_t[:, 0, :, :]), dim=1)

                    # Forward pass for target - get refined features
                    _, _, _, fused_logit_t, _, fused_feat_t = model(
                        inputs_OpenFace_t, inputs_audio_t[:, 0, :, :, :], inputs_t[:, 0, :, :, :, :],
                        return_fused_feat=True
                    )
                    
                    fused_feat_t_list.append(fused_feat_t)
                    fused_logit_t_list.append(fused_logit_t)
                
                # Stack target features
                fused_feat_t = torch.cat(fused_feat_t_list, dim=0)  # [batchsize, 128]
                fused_logit_t = torch.cat(fused_logit_t_list, dim=0)  # [batchsize, 2]

                # Use refined 128-dim features for CDAN (not concat features)
                # fused_feat: [B, 128] - attention-refined features
                features = torch.cat((fused_feat, fused_feat_t), dim=0)  # [2B, 128]

                # CDAN loss
                outputs = torch.cat((fused_logit, fused_logit_t), dim=0)
                softmax_out = nn.Softmax(dim=1)(outputs)
                entropy = DALoss.Entropy(softmax_out)

                # Progressive coefficient
                p = float(i + epoch * len(dataloader_train)) / args.epochs / len(dataloader_train)
                alpha = 2. / (1. + np.exp(-10 * p)) - 1

                loss_adv = DALoss.CDAN([features, softmax_out], ad_net, entropy,
                                       calc_coeff(epoch, args.epochs))

                # ENTROPY MINIMIZATION DISABLED
                # Previous version used EntropicConfusion which caused CDAN collapse
                # with pseudo-labels on small-sample cross-domain tasks
                # loss_entropy = DALoss.EntropicConfusion(fused_logit_t)
                loss_entropy = torch.tensor(0.0).cuda()  # Explicitly set to 0

                # Total DA loss: only adversarial loss (entropy weight = 0)
                loss_da = args.lambda_adv * loss_adv + args.lambda_entropy * loss_entropy
                loss = loss_global + loss_da

            loss.backward()
            optimizer.step()

            # Update meters
            n = inputs.size(0)
            loss_meter.update(loss.data, n)
            loss_cls_meter.update(loss_global.data, n)
            if args.domain_adaptation:
                loss_da_meter.update(loss_da.data, n)

            if i % args.echo_batches == args.echo_batches - 1:
                current_lr = optimizer.param_groups[0]['lr']
                if args.domain_adaptation:
                    print(f'Epoch [{epoch+1}/{args.epochs}] Batch [{i+1}] '
                          f'lr={current_lr:.6f} Loss={loss_meter.avg:.4f} '
                          f'Cls={loss_cls_meter.avg:.4f} DA={loss_da_meter.avg:.4f}')
                else:
                    print(f'Epoch [{epoch+1}/{args.epochs}] Batch [{i+1}] '
                          f'lr={current_lr:.6f} Loss={loss_meter.avg:.4f}')

        # Log epoch results
        log_file.write(f'Epoch {epoch+1}: Loss={loss_meter.avg:.4f}\n')
        log_file.flush()

        ###########################################
        #                TEST                     #
        ###########################################
        if (epoch + 1) % args.test_interval == 0:
            model.eval()
            with torch.no_grad():
                test_data = get_test_dataset_loader(args)
                dataloader_test = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=4)

                map_score_list = []
                for i, sample_batched in enumerate(dataloader_test):
                    inputs = sample_batched['video_x'].cuda()
                    inputs_OpenFace = sample_batched['OpenFace_x'].cuda()
                    inputs_audio = sample_batched['audio_x'].cuda()
                    inputs_affect = sample_batched['x_affect'].cuda()
                    DD_label = sample_batched['DD_label'].cuda()

                    for clip_t in range(inputs_OpenFace.shape[1]):
                        _, _, _, fused_logit, _ = model(
                            torch.cat((inputs_affect[:, clip_t, :, :], inputs_OpenFace[:, clip_t, :, :]), dim=1),
                            inputs_audio[:, clip_t, :, :, :],
                            inputs[:, clip_t, :, :, :, :]
                        )

                        if args.fusion:
                            if clip_t == 0:
                                logits_accumulate = F.softmax(fused_logit, -1)
                            else:
                                logits_accumulate += F.softmax(fused_logit, -1)

                    logits_accumulate = logits_accumulate / inputs_OpenFace.shape[1]
                    for test_batch in range(inputs_audio.shape[0]):
                        map_score_list.append(
                            '{} {}\n'.format(logits_accumulate[test_batch][1], DD_label[test_batch][0]))

                # Save scores
                test_filename = args.log + '/' + args.fusion_type + "_" + args.modalities + "_" + \
                                args.train_dataset + "_to_" + args.test_dataset + "_scores.txt"
                with open(test_filename, 'w') as file:
                    file.writelines(map_score_list)

                # Evaluate
                ACC, AUC, EER = performances(test_filename)

                print(f'\n=== Test Results Epoch {epoch+1} ===')
                print(f'ACC: {ACC:.4f}, AUC: {AUC:.4f}, EER: {EER:.4f}\n')
                log_file.write(f'Test: ACC={ACC:.4f}, AUC={AUC:.4f}, EER={EER:.4f}\n\n')
                log_file.flush()

                # Save best model
                if ACC > best_acc:
                    best_acc = ACC
                    best_epoch = epoch + 1
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_acc': best_acc,
                    }, os.path.join(args.log, 'best_model.pt'))

    print(f'\nTraining Finished! Best ACC: {best_acc:.4f} at epoch {best_epoch}')
    log_file.write(f'\nBest ACC: {best_acc:.4f} at epoch {best_epoch}\n')
    log_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Selective Fusion Training (Refactored)")

    # Basic settings
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--device', type=int, default=0, help='gpu id')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=16, help='batch size')
    parser.add_argument('--epochs', type=int, default=30, help='total epochs')
    parser.add_argument('--step_size', type=int, default=20, help='lr decay step')
    parser.add_argument('--gamma', type=float, default=0.5, help='lr decay gamma')
    parser.add_argument('--weight_decay', type=float, default=0.00005, help='weight decay')
    parser.add_argument('--echo_batches', type=int, default=10, help='print frequency')
    parser.add_argument('--test_interval', type=int, default=1, help='test interval')
    parser.add_argument('--log', type=str, default="logs", help='log directory')

    # Dataset settings
    parser.add_argument('--train_dataset', type=str, default='RLT')
    parser.add_argument('--train_list', type=str, default='', help='train list path')
    parser.add_argument('--test_dataset', type=str, default='BagOfLies')
    parser.add_argument('--test_list', type=str, default='', help='test list path')

    # Model settings
    parser.add_argument('--fusion', action='store_true', default=True)
    parser.add_argument('--modalities', type=str, default='vaf')
    parser.add_argument('--fusion_type', type=str, default='attention',
                        choices=['attention', 'concat', 'transformer', 'senet'],
                        help='attention: ContextGuidedAttention (recommended)')
    parser.add_argument('--fea_dim', type=int, default=128, help='feature dimension')

    # Modality models
    parser.add_argument('--v_model', type=str, default='OpenFace_Affect7_MLP_MLP')
    parser.add_argument('--a_model', type=str, default='ResNet18_audio')
    parser.add_argument('--f_model', type=str, default='ResNet18_GRU')

    # Modality dimensions
    parser.add_argument('--v_dim', type=int, default=64)
    parser.add_argument('--a_dim', type=int, default=512)
    parser.add_argument('--f_dim', type=int, default=256)

    # Loss weights
    parser.add_argument('--fused_weight', type=float, default=0.5, help='fused loss weight')

    # Attention settings (for ContextGuidedAttention)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ffn_dim', type=int, default=512)
    parser.add_argument('--attn_dropout', type=float, default=0.1)

    # Projector settings
    parser.add_argument('--projector_dropout', type=float, default=0.3)
    parser.add_argument('--classifier_dropout', type=float, default=0.3)

    # [DEPRECATED] Legacy transformer settings
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--relu_dropout', type=float, default=0.1)
    parser.add_argument('--res_dropout', type=float, default=0.1)
    parser.add_argument('--embed_dropout', type=float, default=0.25)
    parser.add_argument('--attn_mask', action='store_false', default=True)
    parser.add_argument('--channel', type=int, default=128)
    parser.add_argument('--reduction', type=int, default=16)

    # Domain adaptation settings
    parser.add_argument('--domain_adaptation', action='store_true', default=False,
                        help='enable domain adaptation')
    parser.add_argument('--lambda_adv', type=float, default=0.1,
                        help='weight for adversarial loss (progressive)')
    parser.add_argument('--lambda_entropy', type=float, default=0.0,
                        help='weight for entropy loss (SET TO 0 to disable)')

    args = parser.parse_args()
    args.device = f'cuda:{args.device}'

    train_test()