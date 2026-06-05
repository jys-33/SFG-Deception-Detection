"""
多数据集联合训练脚本 (Multi-Dataset Training Script)

支持：
1. 多源数据联合训练（提高泛化能力）
2. 多域Domain Adaptation训练
3. 跨数据集评估

使用方法：
    # 联合训练 RLT + BagOfLies + MU3D，测试在 BagOfLies
    python train_multi_dataset.py \
        --train_datasets RLT BagOfLies MU3D \
        --test_dataset BagOfLies \
        --balance \
        --epochs 20
    
    # 使用多域Domain Adaptation
    python train_multi_dataset.py \
        --train_datasets RLT BagOfLies MU3D \
        --test_dataset BagOfLies \
        --multi_domain_da \
        --epochs 20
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

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_loader'))

from Load_MultiDataset import MultiDataset_train, MultiDataset_test, BalancedBatchSampler
from Load_RLT_face_audio_OpenFace_Affect import RandomHorizontalFlip, ToTensor, Normaliztion, ToTensor_test
from Load_BagOfLies_face_audio_OpenFace_Affect import BagOfLies_test
from Load_RLT_face_audio_OpenFace_Affect import RLT_test
from Load_MU3D_face_audio_OpenFace_Affect import MU3D_test
from Load_BoxOfLies_face_audio_OpenFace_Affect import BoxOfLies_test
from Load_MMDD_data import MMDD_test, Normaliztion_mmdd, ToTensor_test_mmdd

from models.fusion_net import FusionModule
from modules.prototype import prototype_loss
import DALoss
from DANetwork import AdversarialNetwork, calc_coeff
from utils import AvgrageMeter, performances


def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_test_dataset_loader(args):
    """获取测试数据集加载器"""
    test_datasets = {
        'RLT': RLT_test,
        'BagOfLies': BagOfLies_test,
        'MU3D': MU3D_test,
        'BoxOfLies': BoxOfLies_test,
        'BoL': BoxOfLies_test,
        'MMDD': MMDD_test,
    }

    test_paths = {
        'RLT': os.path.join(args.data_root, 'RLT_test_features.pkl'),
        'BagOfLies': os.path.join(args.data_root, 'BgOL_test_features.pkl'),
        'BoxOfLies': os.path.join(args.data_root, 'BOL_features.pkl'),
        'BoL': os.path.join(args.data_root, 'BOL_features.pkl'),
        'MMDD': os.path.join(args.data_root, 'MMDD_test_data_final.pkl'),
    }

    if args.test_dataset not in test_datasets:
        raise Exception(f"Test dataset '{args.test_dataset}' not found!")

    path = test_paths.get(args.test_dataset,
                          os.path.join(args.data_root, f'{args.test_dataset}_test_features.pkl'))

    if not os.path.exists(path):
        raise Exception(f"测试数据文件 '{path}' 不存在!")

    if args.test_dataset == 'MMDD':
        test_transform = transforms.Compose([Normaliztion_mmdd(), ToTensor_test_mmdd()])
    else:
        test_transform = transforms.Compose([Normaliztion(), ToTensor_test()])

    test_data = test_datasets[args.test_dataset](path, transform=test_transform)

    return test_data


def train_multi_dataset():
    """多数据集联合训练主函数"""
    set_seed(args.seed)
    
    # 创建日志目录
    os.makedirs(args.log, exist_ok=True)
    
    log_file = open(
        args.log + '/multi_' + '_'.join(args.train_datasets) + "_to_" + args.test_dataset + '_log.txt', 'w')
    
    print("=" * 60)
    print("多数据集联合训练 (Multi-Dataset Training)")
    print("=" * 60)
    print(f"训练数据集: {args.train_datasets}")
    print(f"测试数据集: {args.test_dataset}")
    print(f"均衡采样: {args.balance}")
    print(f"多域DA: {args.multi_domain_da}")
    print(f"模态: {args.modalities}, 融合类型: {args.fusion_type}")
    print("=" * 60)
    
    log_file.write(f"Args: {args}\n")
    log_file.flush()
    
    # 初始化模型
    model = FusionModule(args).cuda()
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 多域Domain Adaptation网络
    if args.multi_domain_da:
        # CDAN bilinear map: softmax_out[B,num_classes] x feat[B,fea_dim] -> [B, num_classes*fea_dim]
        da_in_feature = 2 * args.fea_dim
        ad_net = AdversarialNetwork(
            in_feature=da_in_feature,
            hidden_size=256,
            max_epochs=args.epochs
        ).cuda()
        print(f"多域对抗网络输入维度: {da_in_feature}")
        print(f"对抗网络参数: {sum(p.numel() for p in ad_net.parameters()):,}")
    
    # 优化器
    if args.multi_domain_da:
        optimizer = optim.AdamW(
            list(model.parameters()) + list(ad_net.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    else:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    best_epoch = 0
    
    # Load multi-dataset training data
    dataset_configs = [{'name': name} for name in args.train_datasets]
    train_data = MultiDataset_train(
        dataset_configs=dataset_configs,
        base_dir=args.data_root,
        balance=args.balance,
        include_domain_label=args.multi_domain_da,
        transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()])
    )
    
    print(f"\n训练数据统计:")
    stats = train_data.get_domain_stats()
    for name, info in stats.items():
        print(f"  {name}: {info['samples']} 样本, 标签分布: {info['label_distribution']}")
    
    # 训练循环
    for epoch in range(args.epochs):
        scheduler.step()
        
        loss_meter = AvgrageMeter()
        loss_cls_meter = AvgrageMeter()
        loss_da_meter = AvgrageMeter()
        loss_proto_meter = AvgrageMeter()
        
        ###########################################
        #                训练                      #
        ###########################################
        model.train()
        if args.multi_domain_da:
            ad_net.train()
        
        # 使用均衡批次采样器（如果启用多域DA）
        if args.multi_domain_da and args.balance:
            batch_sampler = BalancedBatchSampler(train_data, batch_size=args.batchsize)
            dataloader_train = DataLoader(train_data, batch_sampler=batch_sampler, num_workers=args.num_workers)
        else:
            dataloader_train = DataLoader(train_data, batch_size=args.batchsize, shuffle=True, 
                                          num_workers=args.num_workers, drop_last=True)
        
        for i, sample_batched in enumerate(dataloader_train):
            # 获取数据
            inputs = sample_batched['video_x'].cuda()
            inputs_audio = sample_batched['audio_x'].cuda()
            inputs_OpenFace = sample_batched['OpenFace_x'].cuda()
            inputs_affect = sample_batched['x_affect'].cuda()
            DD_label = sample_batched['DD_label'].cuda().squeeze(-1)
            inputs_OpenFace = torch.cat((inputs_affect, inputs_OpenFace), dim=1)
            
            # 域标签（用于多域DA）
            if args.multi_domain_da:
                domain_idx = sample_batched['domain_idx'].cuda()
            
            optimizer.zero_grad()

            # 前向传播
            use_proto = args.num_prototypes > 0 and model.proto_module is not None
            if use_proto:
                v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat, modality_feats, proto_module = model(
                    inputs_OpenFace, inputs_audio, inputs,
                    return_proto=True
                )
            else:
                v_logit, a_logit, f_logit, fused_logit, feature_list, fused_feat = model(
                    inputs_OpenFace, inputs_audio, inputs,
                    return_fused_feat=True
                )
            
            # 分类损失
            loss_global = criterion(fused_logit, DD_label) * args.fused_weight
            if 'v' in args.modalities and v_logit is not None:
                loss_global += criterion(v_logit, DD_label)
            if 'a' in args.modalities and a_logit is not None:
                loss_global += criterion(a_logit, DD_label)
            if 'f' in args.modalities and f_logit is not None:
                loss_global += criterion(f_logit, DD_label)
            
            loss = loss_global

            # Sinkhorn Prototype Loss
            if use_proto:
                loss_proto = prototype_loss(proto_module, modality_feats, fused_feat)
                loss = loss + args.lambda_proto * loss_proto
                loss_proto_meter.update(loss_proto.data, inputs.size(0))

            # 多域Domain Adaptation损失
            if args.multi_domain_da:
                # 使用域标签进行多域对抗训练
                # 将特征按域分组
                num_domains = len(args.train_datasets)
                domain_features = []
                domain_logits = []
                
                for d in range(num_domains):
                    mask = (domain_idx == d)
                    if mask.sum() > 0:
                        domain_features.append(fused_feat[mask])
                        domain_logits.append(fused_logit[mask])
                
                # 如果有多个域的数据，进行对抗训练
                if len(domain_features) >= 2:
                    # 拼接所有域的特征
                    all_features = torch.cat(domain_features, dim=0)
                    all_logits = torch.cat(domain_logits, dim=0)
                    
                    softmax_out = nn.Softmax(dim=1)(all_logits)
                    entropy = DALoss.Entropy(softmax_out)
                    
                    # 进步系数
                    p = float(i + epoch * len(dataloader_train)) / args.epochs / len(dataloader_train)
                    alpha = 2. / (1. + np.exp(-10 * p)) - 1
                    
                    # CDAN损失
                    loss_adv = DALoss.CDAN([all_features, softmax_out], ad_net, entropy,
                                           calc_coeff(epoch, args.epochs))
                    
                    loss_da = args.lambda_adv * loss_adv
                    loss = loss_global + loss_da
                    loss_da_meter.update(loss_da.data, inputs.size(0))
            
            loss.backward()
            optimizer.step()

            # EMA prototype update (after optimizer step, using updated features)
            if use_proto:
                with torch.no_grad():
                    codes = proto_module.get_codes(fused_feat)
                    proto_module.update_prototypes(fused_feat, codes)
            
            # 更新统计
            n = inputs.size(0)
            loss_meter.update(loss.data, n)
            loss_cls_meter.update(loss_global.data, n)
            
            if i % args.echo_batches == args.echo_batches - 1:
                current_lr = optimizer.param_groups[0]['lr']
                if args.multi_domain_da:
                    print(f'Epoch [{epoch+1}/{args.epochs}] Batch [{i+1}] '
                          f'lr={current_lr:.6f} Loss={loss_meter.avg:.4f} '
                          f'Cls={loss_cls_meter.avg:.4f} DA={loss_da_meter.avg:.4f}')
                elif use_proto:
                    print(f'Epoch [{epoch+1}/{args.epochs}] Batch [{i+1}] '
                          f'lr={current_lr:.6f} Loss={loss_meter.avg:.4f} '
                          f'Cls={loss_cls_meter.avg:.4f} Proto={loss_proto_meter.avg:.4f}')
                else:
                    print(f'Epoch [{epoch+1}/{args.epochs}] Batch [{i+1}] '
                          f'lr={current_lr:.6f} Loss={loss_meter.avg:.4f}')
        
        log_file.write(f'Epoch {epoch+1}: Loss={loss_meter.avg:.4f}\n')
        log_file.flush()
        
        ###########################################
        #                测试                      #
        ###########################################
        if (epoch + 1) % args.test_interval == 0:
            model.eval()
            with torch.no_grad():
                test_data = get_test_dataset_loader(args)
                dataloader_test = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=args.num_workers)
                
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
                        
                        if clip_t == 0:
                            logits_accumulate = F.softmax(fused_logit, -1)
                        else:
                            logits_accumulate += F.softmax(fused_logit, -1)
                    
                    logits_accumulate = logits_accumulate / inputs_OpenFace.shape[1]
                    for test_batch in range(inputs_audio.shape[0]):
                        map_score_list.append(
                            '{} {}\n'.format(logits_accumulate[test_batch][1], DD_label[test_batch][0]))
                
                # 保存分数
                test_filename = args.log + '/multi_' + '_'.join(args.train_datasets) + "_to_" + \
                                args.test_dataset + "_scores.txt"
                with open(test_filename, 'w') as file:
                    file.writelines(map_score_list)
                
                # 评估
                ACC, AUC, EER = performances(test_filename)
                
                print(f'\n=== 测试结果 Epoch {epoch+1} ===')
                print(f'ACC: {ACC:.4f}, AUC: {AUC:.4f}, EER: {EER:.4f}\n')
                log_file.write(f'Test: ACC={ACC:.4f}, AUC={AUC:.4f}, EER={EER:.4f}\n\n')
                log_file.flush()
                
                # 保存最佳模型
                if ACC > best_acc:
                    best_acc = ACC
                    best_epoch = epoch + 1
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_acc': best_acc,
                    }, os.path.join(args.log, 'best_model.pt'))
    
    print(f'\n训练完成! 最佳ACC: {best_acc:.4f} 在 epoch {best_epoch}')
    log_file.write(f'\nBest ACC: {best_acc:.4f} at epoch {best_epoch}\n')
    log_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多数据集联合训练")
    
    # 基础设置
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--batchsize', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--step_size', type=int, default=20)
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--weight_decay', type=float, default=0.00005)
    parser.add_argument('--echo_batches', type=int, default=10)
    parser.add_argument('--test_interval', type=int, default=1)
    parser.add_argument('--log', type=str, default="logs/multi")
    
    # Multi-dataset settings
    parser.add_argument('--data_root', type=str, default='./data',
                        help='Directory containing pre-extracted .pkl feature files')
    parser.add_argument('--train_datasets', nargs='+', default=['RLT', 'BagOfLies', 'MU3D'],
                        help='List of training datasets')
    parser.add_argument('--test_dataset', type=str, default='BagOfLies')
    parser.add_argument('--balance', action='store_true', default=True,
                        help='Balanced sampling across datasets')
    
    # 模型设置
    parser.add_argument('--fusion', action='store_true', default=True)
    parser.add_argument('--modalities', type=str, default='vaf')
    parser.add_argument('--fusion_type', type=str, default='attention')
    parser.add_argument('--fea_dim', type=int, default=128)
    
    # 模态模型
    parser.add_argument('--v_model', type=str, default='OpenFace_Affect7_MLP_MLP')
    parser.add_argument('--a_model', type=str, default='ResNet18_audio')
    parser.add_argument('--f_model', type=str, default='ResNet18_GRU')
    
    # 模态维度
    parser.add_argument('--v_dim', type=int, default=64)
    parser.add_argument('--a_dim', type=int, default=512)
    parser.add_argument('--f_dim', type=int, default=256)
    
    # 损失权重
    parser.add_argument('--fused_weight', type=float, default=0.5)
    
    # Attention设置
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--ffn_dim', type=int, default=512)
    parser.add_argument('--attn_dropout', type=float, default=0.1)
    
    # Projector设置
    parser.add_argument('--projector_dropout', type=float, default=0.3)
    parser.add_argument('--classifier_dropout', type=float, default=0.3)
    
    # 多域Domain Adaptation设置
    parser.add_argument('--multi_domain_da', action='store_true', default=False,
                        help='启用多域Domain Adaptation')
    parser.add_argument('--lambda_adv', type=float, default=0.1)

    # Sinkhorn Prototype设置
    parser.add_argument('--num_prototypes', type=int, default=0,
                        help='原型数量 K，0 表示禁用 (推荐: 8)')
    parser.add_argument('--lambda_proto', type=float, default=0.1,
                        help='Prototype loss 权重')
    parser.add_argument('--proto_temp', type=float, default=0.1,
                        help='Sinkhorn/softmax 温度 τ')
    parser.add_argument('--proto_momentum', type=float, default=0.9,
                        help='原型 EMA 更新系数 α')
    
    # Legacy参数（保持兼容）
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--relu_dropout', type=float, default=0.1)
    parser.add_argument('--res_dropout', type=float, default=0.1)
    parser.add_argument('--embed_dropout', type=float, default=0.25)
    parser.add_argument('--attn_mask', action='store_false', default=True)
    parser.add_argument('--channel', type=int, default=128)
    parser.add_argument('--reduction', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader num_workers (0 to disable multiprocessing)')

    args = parser.parse_args()
    args.device = f'cuda:{args.device}'
    
    train_multi_dataset()