import torch
import torch.nn.functional as F
import math


def gaussian_window(window_size, sigma):
    gauss = torch.tensor([math.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D_window.expand(channel, 1, window_size, window_size).contiguous()


def compute_ssim_loss(img1, img2, window_size=11, channel=1):
    window = create_window(window_size, channel).to(img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return 1.0 - ssim_map.mean()


def diffdeur_total_loss(inr_pred, x_prior, y_lf, forward_model, lambda_weight, mu=0.05):
    # PC Loss
    loss_pc = F.mse_loss(inr_pred, x_prior)

    # MC Loss
    pred_lf_degraded = forward_model(inr_pred, add_noise=False)
    loss_mc_mse = F.mse_loss(pred_lf_degraded, y_lf)
    loss_mc = loss_mc_mse
    if mu > 0:
        loss_mc = loss_mc + mu * compute_ssim_loss(pred_lf_degraded, y_lf)

    return loss_pc + (lambda_weight * loss_mc)