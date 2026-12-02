'''
The loss function for the project :-

The basic idea is, take the generated image P, take the actual Image Q, do ((P-Q) ** 2 + eps (1e-6))**1/2,
this is called Charbonnier loss function, pretty simple, jus MSELoss but for pixels.
Now to make it a little better, i did the same for not only pixel, but also pixel differences (ie) pizel gradient across horizontal and vertical axis,
(ie) lets P_horz_diff = [p0_1 - p0_0, p0_2 - p0_1,.... ] and Q_horz_diff = [q0_1 - q0_0, q0_2 - q0_1, ...], i did the same formula for this, 
and for vertical differences asw, apparently this will help the model look sharper since jus pixel wise loss func mostly leads to blurry images.
'''
import torch
import torch.nn as nn

# Image dim assumed  = (B, C, H, W)
class Charbonnier_pixel_wise(nn.Module):
    def __init__(self, eps = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = target - pred  
        return torch.sqrt(diff ** 2 + self.eps).mean()

class Charbonnier_grad_wise(nn.Module):
    def __init__(self, eps = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        pred_hor_grad = pred[:,:,:,1:] - pred[:,:,:,:-1]
        pred_vert_grad = pred[:,:,1:,:] - pred[:,:,:-1,:]

        target_hor_grad = target[:,:,:,1:] - target[:,:,:,:-1]
        target_vert_grad = target[:,:,1:,:] - target[:,:,:-1,:]

        diff_hor = target_hor_grad - pred_hor_grad
        diff_vert = target_vert_grad - pred_vert_grad

        return torch.sqrt(diff_hor ** 2 + self.eps).mean() + torch.sqrt(diff_vert ** 2 + self.eps).mean()

class Loss(nn.Module):
    def __init__(self, eps = 1e-6, lambda_grad = 0.35):
        super().__init__()
        self.pixel_loss = Charbonnier_pixel_wise(eps)
        self.grad_loss = Charbonnier_grad_wise(eps)
        self.lamdbda_grad = lambda_grad

    def forward(self, pred, target):
        return self.pixel_loss(pred, target) + self.lamdbda_grad * self.grad_loss(pred, target)