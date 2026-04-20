import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse1 = nn.MSELoss()
        self.mae1 = nn.L1Loss()

        self.mse2 = nn.MSELoss()
        self.mae2 = nn.L1Loss()

        self.mae = nn.L1Loss()
        
    def forward(self, pred_volt, pred_q, pred_deltaq, true_pack_capacity, true_volt_target):

        loss_volt = torch.sqrt(self.mse1(pred_volt, true_volt_target)) + self.mae1(pred_volt, true_volt_target)

        pred_pack_capacity = torch.min(pred_q - pred_deltaq, dim=1).values # (b, 16)
        loss_q = torch.sqrt(self.mse2(pred_pack_capacity, true_pack_capacity)) + self.mae2(pred_pack_capacity, true_pack_capacity)

        # loss_rank = pairwise_ranking_loss_matrix(3.6-pred_volt, pred_q-pred_deltaq)
        # loss_volt = 0.1 * loss_rank + loss_volt

        return loss_volt, loss_q

def pairwise_ranking_loss_matrix(a, b):
    b_size, n_cells = a.shape
    a_exp = a.unsqueeze(2) 
    b_exp = b.unsqueeze(2) 

    diff_a = a_exp - a_exp.transpose(1, 2)  
    diff_b = b_exp - b_exp.transpose(1, 2) 

    product = diff_a * diff_b 
    
    loss_matrix = torch.log(1 + torch.exp(-product)) 

    return loss_matrix.sum() / (b_size * n_cells * (n_cells - 1) / 2) 

        
        
class CustomValLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mae = nn.L1Loss()

    def forward(self, pred_volt, pred_q, pred_deltaq, true_pack_capacity, true_volt_target):
        loss_volt = self.mae(pred_volt, true_volt_target)
        pred_pack_capacity = torch.min(pred_q - pred_deltaq, dim=1).values
        loss_q = self.mae(pred_pack_capacity, true_pack_capacity)

        return loss_volt, loss_q