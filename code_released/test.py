import argparse
import os
import sys
import os.path as osp

import torch
import random
import numpy as np

from exp.exp_main import ExpMain
from utils.tools import Logger
import models

fix_seed = 1234
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

parser = argparse.ArgumentParser(description='Training')

parser.add_argument('--test', type=int, default=1, help='status')

# data loader  = True, scale_time_series
parser.add_argument('--checkpoints', type=str, default='code/checkpoints/', help='location of model checkpoints')
parser.add_argument('--epoch_name', type=str, default='0.39_184', help='location of model checkpoints')

parser.add_argument('--scale_static', type=bool, default=True, help='whether to scale the static data')
parser.add_argument('--chg_cutoff_Ah', type=int, default=10)


parser.add_argument('--pack_path', type=str, default='pack_data.pkl', help='location of model checkpoints')
parser.add_argument('--cell_path', type=str, default='cell_data.xlsx', help='location of model checkpoints')
parser.add_argument('--deltaq_path', type=str, default='predicted_deltaQ.npy', help='location of model checkpoints')

# model
parser.add_argument('--model', type=str, default='our', choices=models.__model_factory.keys(), help='model name')

# Transformer
parser.add_argument('--enc_in', type=int, default=11, help='encoder input size')
parser.add_argument('--c_out', type=int, default=1, help='output size')
parser.add_argument('--e_layers', type=int, default=4, help='num of layers')
parser.add_argument('--n_heads', type=int, default=4, help='num of head')
parser.add_argument('--dropout', type=float, default=0., help='dropout rate')
parser.add_argument('--d_model', type=int, default=64, help='feature size')
parser.add_argument('--output_attention', type=bool, default=False, help='whether to output attention')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--factor', type=int, default=5, help='factor')
parser.add_argument('--d_ff', type=int, default=128, help='d_ff')
parser.add_argument('--patch_len', type=int, default=8, help='patch length')

# optimization
parser.add_argument('--train_epochs', type=int, default=150, help='experiments times')
parser.add_argument('--batch_size', type=int, default=1, help='batch size of train input data')
parser.add_argument('--lradj', type=str, default='fixed', help='adjust learning rate')
parser.add_argument('--optimizer', type=str, default='adam', help='sgd | adam | rmsprop | adadelta | adamw')
parser.add_argument('--learning_rate', type=float, default=3e-4, help='learning rate')
parser.add_argument('--patience', type=int, default=30, help='early stopping patience')


# GPU
parser.add_argument('--num_workers', type=int, default=0, help='Not implemented')
parser.add_argument('--device', type=str, default='cuda:0', help='GPU choice')
args = parser.parse_args()

args.checkpoints = osp.join(args.checkpoints, str(args.chg_cutoff_Ah))
if not osp.exists(args.checkpoints):
    os.makedirs(args.checkpoints)

if args.test:
    sys.stdout = Logger(osp.join(args.checkpoints, 'log_test.txt'))
else:
    sys.stdout = Logger(osp.join(args.checkpoints, 'log_train.txt'))

exp = ExpMain(args)  # set experiments
print('>>>>>>> start testing >>>>>>>>>>>>>>>>>>>>>>>>>>')
result = exp.test()
torch.cuda.empty_cache()
