"""
多数据集联合加载器 (Multi-Dataset Unified Loader)

支持同时加载多个数据集进行联合训练，可用于：
1. 多源数据联合训练（提高泛化能力）
2. 多域Domain Adaptation训练
3. 跨数据集评估

使用方法：
    from Load_MultiDataset import MultiDataset_train, MultiDataset_test
    
    # 联合训练多个数据集
    train_data = MultiDataset_train(
        dataset_configs=[
            {'name': 'RLT', 'path': 'RLT_features.pkl'},
            {'name': 'BagOfLies', 'path': 'BgOL_features.pkl'},
            {'name': 'MU3D', 'path': 'MU3D_features.pkl'},
        ],
        include_domain_label=True,  # 是否包含域标签（用于DA）
    )
"""

from __future__ import print_function, division
import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.transforms as transforms
import random

# 导入各个数据集的transform
from Load_RLT_face_audio_OpenFace_Affect import (
    RandomHorizontalFlip, ToTensor, Normaliztion, ToTensor_test
)


class MultiDataset_train(Dataset):
    """
    多数据集联合训练加载器
    
    将多个数据集合并为一个，支持：
    - 均衡采样（每个数据集等比例）
    - 原比例采样
    - 带域标签（用于Domain Adaptation）
    
    Args:
        dataset_configs: list of dict, 每个dict包含:
            - name: 数据集名称 (如 'RLT', 'BagOfLies', 'MU3D')
            - path: pkl文件路径
            - weight: 可选，采样权重（默认1.0）
        base_dir: pkl文件的基础目录
        balance: bool, 是否均衡采样（每个数据集样本数相同）
        include_domain_label: bool, 是否返回domain_idx（用于DA）
        transform: 数据变换
    """
    
    def __init__(self, dataset_configs, base_dir='./data/',
                 balance=False, include_domain_label=False, transform=None):
        
        self.datasets = []
        self.dataset_names = []
        self.dataset_weights = []
        self.include_domain_label = include_domain_label
        self.transform = transform
        self.balance = balance
        
        # 加载各个数据集
        for config in dataset_configs:
            name = config['name']
            path = config.get('path', f'{name}_features.pkl')
            if not path.startswith('/'):
                path = os.path.join(base_dir, path)
            weight = config.get('weight', 1.0)
            
            # 处理不同数据集的路径命名差异
            if name == 'BagOfLies':
                path = os.path.join(base_dir, 'BgOL_features.pkl')
            elif name in ('BoxOfLies', 'BoL'):
                path = os.path.join(base_dir, 'BOL_features.pkl')
            
            print(f"Loading {name} from {path}...")
            
            with open(path, 'rb') as f:
                data_list = pickle.load(f)
            
            self.datasets.append(data_list)
            self.dataset_names.append(name)
            self.dataset_weights.append(weight)
            
            print(f"  Loaded {len(data_list)} samples from {name}")
        
        # 计算总样本数
        self.total_samples = sum(len(d) for d in self.datasets)
        self.num_domains = len(self.datasets)
        
        # 构建索引映射（用于快速访问）
        self._build_index_map()
        
        print(f"\nMultiDataset initialized:")
        print(f"  Total samples: {self.total_samples}")
        print(f"  Num domains: {self.num_domains}")
        print(f"  Domain names: {self.dataset_names}")
        print(f"  Balance mode: {self.balance}")
    
    def _build_index_map(self):
        """构建全局索引到(数据集索引, 样本索引)的映射"""
        self.index_map = []
        for dataset_idx, dataset in enumerate(self.datasets):
            for sample_idx in range(len(dataset)):
                self.index_map.append((dataset_idx, sample_idx))
        
        if self.balance:
            # 均衡模式：每个数据集采样相同数量
            max_len = max(len(d) for d in self.datasets)
            balanced_map = []
            for dataset_idx, dataset in enumerate(self.datasets):
                # 循环采样使每个数据集达到max_len
                for i in range(max_len):
                    sample_idx = i % len(dataset)
                    balanced_map.append((dataset_idx, sample_idx))
            self.index_map = balanced_map
            self.total_samples = len(self.index_map)
    
    def __len__(self):
        return self.total_samples
    
    def __getitem__(self, idx):
        # 获取数据集索引和样本索引
        dataset_idx, sample_idx = self.index_map[idx]
        
        # 获取原始样本
        sample = self.datasets[dataset_idx][sample_idx].copy()  # 复制避免修改原数据
        
        # 添加域标签（在transform之前添加）
        if self.include_domain_label:
            sample['domain_idx'] = dataset_idx
            sample['domain_name'] = self.dataset_names[dataset_idx]
        
        # 应用变换
        if self.transform:
            sample = self.transform(sample)

        # 统一 video_x 维度：部分 pkl 以 test 格式存储 (1, C, T, H, W)，训练需要 (C, T, H, W)
        if isinstance(sample.get('video_x'), torch.Tensor) and sample['video_x'].dim() == 5 and sample['video_x'].shape[0] == 1:
            sample['video_x'] = sample['video_x'].squeeze(0)
        if isinstance(sample.get('audio_x'), torch.Tensor) and sample['audio_x'].dim() == 4 and sample['audio_x'].shape[0] == 1:
            sample['audio_x'] = sample['audio_x'].squeeze(0)
        if isinstance(sample.get('OpenFace_x'), torch.Tensor) and sample['OpenFace_x'].dim() == 3 and sample['OpenFace_x'].shape[0] == 1:
            sample['OpenFace_x'] = sample['OpenFace_x'].squeeze(0)
        if isinstance(sample.get('x_affect'), torch.Tensor) and sample['x_affect'].dim() == 3 and sample['x_affect'].shape[0] == 1:
            sample['x_affect'] = sample['x_affect'].squeeze(0)
        
        # 确保域标签在transform后仍然存在
        if self.include_domain_label:
            if 'domain_idx' not in sample:
                sample['domain_idx'] = dataset_idx
            if 'domain_name' not in sample:
                sample['domain_name'] = self.dataset_names[dataset_idx]
        
        return sample
    
    def get_domain_stats(self):
        """返回各数据集统计信息"""
        stats = {}
        for i, name in enumerate(self.dataset_names):
            stats[name] = {
                'samples': len(self.datasets[i]),
                'weight': self.dataset_weights[i],
                'label_distribution': self._get_label_dist(self.datasets[i])
            }
        return stats
    
    def _get_label_dist(self, dataset):
        """计算标签分布"""
        labels = [s['DD_label'] for s in dataset]
        unique_labels = set(str(l) for l in labels)
        dist = {}
        for l in unique_labels:
            dist[l] = sum(1 for ll in labels if str(ll) == l)
        return dist


class MultiDataset_test(Dataset):
    """
    多数据集联合测试加载器
    
    用于在多个测试集上同时评估模型
    
    Args:
        dataset_configs: list of dict
        base_dir: 基础目录
        transform: 数据变换
    """
    
    def __init__(self, dataset_configs, base_dir='./data/',
                 transform=None):
        
        self.datasets = []
        self.dataset_names = []
        self.dataset_offsets = []  # 用于计算全局索引
        self.transform = transform
        
        offset = 0
        for config in dataset_configs:
            name = config['name']
            path = config.get('path', f'{name}_test_features.pkl')
            if not path.startswith('/'):
                path = os.path.join(base_dir, path)
            
            # 处理路径命名差异
            if name == 'BagOfLies':
                path = os.path.join(base_dir, 'BgOL_test_features.pkl')
            elif name == 'RLT':
                path = os.path.join(base_dir, 'RLT_test_features.pkl')
            
            if not os.path.exists(path):
                print(f"Warning: {path} not found, skipping {name}")
                continue
            
            print(f"Loading {name} test from {path}...")
            
            with open(path, 'rb') as f:
                data_list = pickle.load(f)
            
            self.datasets.append(data_list)
            self.dataset_names.append(name)
            self.dataset_offsets.append(offset)
            offset += len(data_list)
            
            print(f"  Loaded {len(data_list)} test samples from {name}")
        
        self.total_samples = offset
        self.num_domains = len(self.datasets)
        
        print(f"\nMultiDataset_test initialized:")
        print(f"  Total test samples: {self.total_samples}")
    
    def __len__(self):
        return self.total_samples
    
    def __getitem__(self, idx):
        # 找到对应的数据集
        for i, offset in enumerate(self.dataset_offsets):
            next_offset = self.dataset_offsets[i+1] if i+1 < len(self.dataset_offsets) else self.total_samples
            if offset <= idx < next_offset:
                sample_idx = idx - offset
                sample = self.datasets[i][sample_idx].copy()  # 复制避免修改原数据
                domain_idx = i
                domain_name = self.dataset_names[i]
                
                if self.transform:
                    sample = self.transform(sample)
                
                # 确保域标签在transform后仍然存在
                sample['domain_idx'] = domain_idx
                sample['domain_name'] = domain_name
                
                return sample
        
        raise IndexError(f"Index {idx} out of range")
    
    def get_dataset_name(self, idx):
        """根据全局索引返回数据集名称"""
        for i, offset in enumerate(self.dataset_offsets):
            next_offset = self.dataset_offsets[i+1] if i+1 < len(self.dataset_offsets) else self.total_samples
            if offset <= idx < next_offset:
                return self.dataset_names[i]
        return None


class BalancedBatchSampler(torch.utils.data.Sampler):
    """
    均衡批次采样器
    
    每个批次包含来自各个数据集的等量样本，用于Domain Adaptation
    
    Args:
        dataset: MultiDataset_train实例
        batch_size: 批次大小
        ensure_all_domains: 确保每个批次包含所有域
    """
    
    def __init__(self, dataset, batch_size=16, ensure_all_domains=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.ensure_all_domains = ensure_all_domains
        self.num_domains = dataset.num_domains
        
        # 每个域的样本数
        self.domain_sizes = [len(d) for d in dataset.datasets]
        
        # 计算每个批次中每个域的样本数
        if ensure_all_domains:
            self.samples_per_domain = batch_size // self.num_domains
            if self.samples_per_domain == 0:
                self.samples_per_domain = 1
        else:
            self.samples_per_domain = None
    
    def __iter__(self):
        # 为每个域创建独立的索引列表
        domain_indices = []
        for i, size in enumerate(self.domain_sizes):
            indices = list(range(size))
            random.shuffle(indices)
            # 循环扩展以匹配最大长度
            max_size = max(self.domain_sizes)
            while len(indices) < max_size:
                indices = indices + indices[:max_size - len(indices)]
            domain_indices.append(indices)
        
        # 生成批次
        num_batches = max(self.domain_sizes) // self.samples_per_domain
        
        for batch_idx in range(num_batches):
            batch = []
            for domain_idx in range(self.num_domains):
                start = batch_idx * self.samples_per_domain
                end = start + self.samples_per_domain
                for local_idx in domain_indices[domain_idx][start:end]:
                    # 转换为全局索引
                    global_idx = sum(self.domain_sizes[:domain_idx]) + local_idx
                    batch.append(global_idx)
            yield batch
    
    def __len__(self):
        return max(self.domain_sizes) // self.samples_per_domain


# ============ 使用示例 ============

def create_multi_train_loader(batch_size=16, include_domain_label=True, 
                              datasets=['RLT', 'BagOfLies', 'MU3D'],
                              balance=True, num_workers=4):
    """
    创建多数据集联合训练DataLoader
    
    Args:
        batch_size: 批次大小
        include_domain_label: 是否包含域标签
        datasets: 要使用的数据集列表
        balance: 是否均衡采样
        num_workers: DataLoader工作线程数
    
    Returns:
        DataLoader实例
    """
    dataset_configs = [{'name': name} for name in datasets]
    
    train_data = MultiDataset_train(
        dataset_configs=dataset_configs,
        balance=balance,
        include_domain_label=include_domain_label,
        transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()])
    )
    
    if include_domain_label and balance:
        # 使用均衡批次采样器
        batch_sampler = BalancedBatchSampler(train_data, batch_size=batch_size)
        loader = DataLoader(train_data, batch_sampler=batch_sampler, num_workers=num_workers)
    else:
        loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    return loader, train_data


def create_multi_test_loader(datasets=['RLT', 'BagOfLies'], num_workers=4):
    """
    创建多数据集联合测试DataLoader
    """
    dataset_configs = [{'name': name} for name in datasets]
    
    test_data = MultiDataset_test(
        dataset_configs=dataset_configs,
        transform=transforms.Compose([Normaliztion(), ToTensor_test()])
    )
    
    # 测试时batch_size=1，因为不同样本的clip数可能不同
    loader = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=num_workers)
    
    return loader, test_data


if __name__ == "__main__":
    # 测试多数据集加载
    print("=" * 60)
    print("Testing MultiDataset Loader")
    print("=" * 60)
    
    # 测试训练集
    train_data = MultiDataset_train(
        dataset_configs=[
            {'name': 'RLT'},
            {'name': 'BagOfLies'},
            {'name': 'MU3D'},
        ],
        balance=True,
        include_domain_label=True,
        transform=transforms.Compose([RandomHorizontalFlip(), ToTensor(), Normaliztion()])
    )
    
    print(f"\nDataset stats:")
    stats = train_data.get_domain_stats()
    for name, info in stats.items():
        print(f"  {name}: {info['samples']} samples, labels: {info['label_distribution']}")
    
    # 测试获取样本
    sample = train_data[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"  video_x: {sample['video_x'].shape}")
    print(f"  domain_idx: {sample['domain_idx']}")
    print(f"  domain_name: {sample['domain_name']}")
    
    # 测试DataLoader
    loader = DataLoader(train_data, batch_size=8, shuffle=True)
    batch = next(iter(loader))
    print(f"\nBatch shapes:")
    print(f"  video_x: {batch['video_x'].shape}")
    print(f"  domain_idx: {batch['domain_idx']}")