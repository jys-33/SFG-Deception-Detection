"""
Domain Adaptation Loss Module (from MMPDA, simplified)
Contains: CDAN loss, Entropy loss
"""
import torch
import torch.nn as nn
import numpy as np


def grl_hook(coeff):
    """Hook function for gradient reversal"""
    def fun1(grad):
        return -coeff * grad.clone()
    return fun1


def Entropy(input_):
    """Compute entropy of softmax output"""
    epsilon = 1e-5
    entropy = -input_ * torch.log(input_ + epsilon)
    entropy = torch.sum(entropy, dim=1)
    return entropy


def CDAN(input_list, ad_net, entropy=None, coeff=None, random_layer=None):
    """
    Conditional Adversarial Domain Adaptation Network (CDAN) Loss
    
    Args:
        input_list: [features, softmax_output]
        ad_net: adversarial network (domain discriminator)
        entropy: entropy weights for easy-to-transfer samples
        coeff: coefficient for gradient reversal
        random_layer: optional random projection layer
    
    Returns:
        domain adversarial loss
    """
    softmax_output = input_list[1].detach()
    feature = input_list[0]
    
    if random_layer is None:
        # Multilinear map: feature ⊗ softmax_output
        op_out = torch.bmm(softmax_output.unsqueeze(2), feature.unsqueeze(1))
        ad_out = ad_net(op_out.view(-1, softmax_output.size(1) * feature.size(1)))
    else:
        random_out = random_layer.forward([feature, softmax_output])
        ad_out = ad_net(random_out.view(-1, random_out.size(1)))
    
    total = softmax_output.size(0)
    batch_size = total // 2
    # Truncate to even batch to avoid size mismatch
    ad_out = ad_out[:batch_size * 2]
    feature = feature[:batch_size * 2]
    softmax_output = softmax_output[:batch_size * 2]
    # Domain labels: source=1, target=0
    dc_target = torch.from_numpy(np.array([[1]] * batch_size + [[0]] * batch_size)).float().cuda()
    
    if entropy is not None:
        entropy.register_hook(grl_hook(coeff))
        entropy = 1.0 + torch.exp(-entropy)
        source_mask = torch.ones_like(entropy)
        source_mask[feature.size(0) // 2:] = 0
        source_weight = entropy * source_mask
        target_mask = torch.ones_like(entropy)
        target_mask[0:feature.size(0) // 2] = 0
        target_weight = entropy * target_mask
        weight = source_weight / torch.sum(source_weight).detach().item() + \
                 target_weight / torch.sum(target_weight).detach().item()
        l = nn.BCELoss(reduction='none')(ad_out, dc_target)
        return torch.sum(weight.view(-1, 1) * nn.BCELoss()(ad_out, dc_target)) / torch.sum(weight).detach().item()
    else:
        return nn.BCELoss()(ad_out, dc_target)


def EntropicConfusion(features):
    """
    Entropy minimization loss for target domain
    Encourages confident predictions on target samples
    """
    softmax_out = nn.Softmax(dim=1)(features)
    batch_size = features.size(0)
    loss = torch.mul(softmax_out, torch.log(softmax_out)).sum() * (1.0 / batch_size)
    return loss


def CoralLoss(source, target):
    """
    CORAL: Correlation Alignment Loss
    Aligns the covariance of source and target features
    """
    d = source.size(1)  # feature dimension
    
    source_c = compute_covariance(source)
    target_c = compute_covariance(target)
    
    loss = torch.sum(torch.mul((source_c - target_c), (source_c - target_c)))
    loss = loss / (4 * d * d)
    return loss


def compute_covariance(input_data):
    """Compute covariance matrix of input data"""
    n = input_data.size(0)  # batch size
    
    if input_data.is_cuda:
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    id_row = torch.ones(n).resize(1, n).to(device=device)
    sum_column = torch.mm(id_row, input_data)
    mean_column = torch.div(sum_column, n)
    term_mul_2 = torch.mm(mean_column.t(), mean_column)
    d_t_d = torch.mm(input_data.t(), input_data)
    c = torch.add(d_t_d, (-1 * term_mul_2)) * 1 / (n - 1)
    
    return c