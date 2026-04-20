import os
import time
import pickle
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import optim
from torch.utils.data import DataLoader

import models
from data_provider.data_loader import CustomData, collate_fn
from data_provider.data_manager import DataManager
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.losses import CustomLoss, CustomValLoss
# from utils.plot import plot_error_distribution, plot_pred_scatter

warnings.filterwarnings('ignore')

class ExpMain():
    def __init__(self, args):
        self.args = args
        self.device = torch.device(self.args.device)
        self.min_error = 1000
        
    def _build_model(self, test = False):
        model = models.init_model(name=self.args.model, args=self.args)
        if test:
            model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, f'{self.args.epoch_name}.pth')))
        return model

    def _get_data(self, test = False):
        dataset = DataManager(pack_path = self.args.pack_path, 
                          cell_path = self.args.cell_path, 
                          deltaq_path = self.args.deltaq_path,
                          chg_cutoff_Ah = self.args.chg_cutoff_Ah)
        
        if test:
            if self.args.scale_static:
                scaler_path = os.path.join(self.args.checkpoints, 'scaler.pkl')
                with open(scaler_path, 'rb') as handle:
                    scaler = pickle.load(handle)
            else:
                scaler = None
            
            test_loader = CustomData(dataset.test_x, 
                                     dataset.test_y, 
                                     dataset.test_SNs, 
                                     scale_static = self.args.scale_static,
                                     scaler_static = scaler)
            
            self.test_num =  len(test_loader)
            self.test_SNs = dataset.test_SNs


            test_dataloader = DataLoader(test_loader,
                                            batch_size=self.args.batch_size,
                                            shuffle=False,
                                            num_workers=self.args.num_workers,
                                            collate_fn=collate_fn)

            
            return test_dataloader, scaler

        train_loader = CustomData(dataset.train_x, 
                                  dataset.train_y, 
                                  scale_static = self.args.scale_static)
        if self.args.scale_static:
            train_scaler = train_loader.get_scaler()
            scaler_path = os.path.join(self.args.checkpoints, 'scaler.pkl')
            with open(scaler_path, 'wb') as handle:
                pickle.dump(train_scaler, handle, protocol=4)
        else:
            train_scaler = None
        
        test_loader = CustomData(dataset.test_x, 
                                 dataset.test_y, 
                                 dataset.test_SNs, 
                                 scale_static= self.args.scale_static,
                                 scaler_static = train_scaler)
        
        self.test_num = len(test_loader)
        self.test_SNs = dataset.test_SNs

        train_dataloader = DataLoader(train_loader, 
                                      batch_size=self.args.batch_size, 
                                      shuffle=True, 
                                      num_workers=self.args.num_workers,
                                      collate_fn=collate_fn)
        test_dataloader = DataLoader(test_loader,
                                        batch_size=self.args.batch_size,
                                        shuffle=False,
                                        num_workers=self.args.num_workers,
                                        collate_fn=collate_fn)

        return train_dataloader, test_dataloader, train_scaler

    def _select_optimizer(self, type='adam'):
        if type == 'adam':
            model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate,
                                    weight_decay=0.0001)
        elif type == 'sgd':
            model_optim = optim.SGD(self.model.parameters(), lr=self.args.learning_rate,
                                    momentum=0.9, weight_decay=0.0001)
        elif type == 'rmsprop':
            model_optim = optim.RMSprop(self.model.parameters(), lr=self.args.learning_rate,
                                        weight_decay=0.0001)
        elif type == 'adadelta':
            model_optim = optim.Adadelta(self.model.parameters(), lr=self.args.learning_rate,
                                        weight_decay=0.0001)
        elif type == 'adamw':
            model_optim = optim.AdamW(self.model.parameters(), lr=self.args.learning_rate,
                                    weight_decay=0.0001)
        return model_optim
    
    def train(self):
        train_dataloader, test_dataloader, train_scaler = self._get_data()
        self.model = self._build_model().to(self.device)
        model_optim = self._select_optimizer()

        name = 'checkpoint.pth'

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        criterion = CustomLoss()
        test_criterion = CustomValLoss()

        for epoch in range(self.args.train_epochs):
            train_loss = []
            self.model.train()

            loop = tqdm(train_dataloader, desc='Train')
            for i, (static_x, time_series_x, key_volt, deltaq, capacity, volt_target, padding_mask) in enumerate(loop):
                static_x = static_x.to(self.device)
                time_series_x = time_series_x.to(self.device)
                key_volt = key_volt.to(self.device)
                deltaq = deltaq.to(self.device)
                capacity = capacity.to(self.device)
                volt_target = volt_target.to(self.device)
                padding_mask = padding_mask.to(self.device)

                model_optim.zero_grad()
                pred_volt, pred_q = self.model(static_x, time_series_x, key_volt, padding_mask)
                
                loss_volt, loss_q = criterion(pred_volt, pred_q, deltaq, capacity, volt_target)

                loss = loss_q + loss_volt
                # loss = loss_q
                # loss = 0.05* loss_q + 0.95* loss_volt

                loss.backward()
                model_optim.step()


                loop.set_description(f"Train Epoch [{epoch + 1}/{self.args.train_epochs}]")
                loop.set_postfix(loss=loss.item())

                train_loss.append(loss.item())

            train_loss = np.average(train_loss)
            
            validation_loss, result = self.validate(test_dataloader, test_criterion)

            print(f"Epoch: {epoch + 1} | Train Loss: {train_loss} Validation Loss: {validation_loss}")

            epoch_name = f'{epoch + 1}.pth'
            result.to_excel(os.path.join(self.args.checkpoints, f'results_{epoch_name}.xlsx'), index=True)
            early_stopping.save_checkpoint(validation_loss, self.model, self.args.checkpoints, epoch_name)

            early_stopping(validation_loss, self.model, self.args.checkpoints, name)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            
            adjust_learning_rate(model_optim, epoch + 1, self.args)

        return result
    
    def test(self):
        test_dataloader, train_scaler = self._get_data(test=True)
        test_criterion = CustomValLoss()
        self.model = self._build_model(test=True).to(self.device)
        self.model.eval()
        test_loss, result = self.validate(test_dataloader, test_criterion)
        return result
    
    def validate(self, test_loader, test_criterion):
        self.model.eval()

        test_loss = []
        test_loss_volt = []
        test_loss_q = []
        pred_cell_capacity = []
        pred_deltaq = []
        true_pack_capacity = []
        pred_all_volt = []
        true_all_volt = []

        loop = tqdm(test_loader, desc='Test')
        with torch.no_grad():
            for i, (static_x, time_series_x, key_volt, deltaq, capacity, volt_target, padding_mask) in enumerate(loop):
                static_x = static_x.to(self.device)
                time_series_x = time_series_x.to(self.device)
                key_volt = key_volt.to(self.device)
                deltaq = deltaq.to(self.device)
                capacity = capacity.to(self.device)
                volt_target = volt_target.to(self.device)
                padding_mask = padding_mask.to(self.device)

                if i==0:
                    time_start = time.time()
                pred_volt, pred_q  = self.model(static_x, time_series_x, key_volt, padding_mask)
                
                if i==0:
                    time_end = time.time()
                    print(f"Test Batch {i} time: {(time_end - time_start)*1000} ms")
                loss_volt, loss_q = test_criterion(pred_volt, pred_q, deltaq, capacity, volt_target)

                loss = loss_volt + loss_q

                test_loss_volt.append(loss_volt.item())
                test_loss_q.append(loss_q.item())
                test_loss.append(loss.item())

                pred_cell_capacity.append(pred_q.detach().cpu().numpy())
                pred_deltaq.append(deltaq.detach().cpu().numpy())
                true_pack_capacity.append(capacity.detach().cpu().numpy())
                pred_all_volt.append(pred_volt.detach().cpu().numpy())
                true_all_volt.append(volt_target.detach().cpu().numpy())

        test_loss = np.average(test_loss)
        test_loss_volt = np.average(test_loss_volt)
        test_loss_q = np.average(test_loss_q)

        pred_cell_capacity = np.concatenate(pred_cell_capacity, axis=0)
        pred_deltaq = np.concatenate(pred_deltaq, axis=0)
        true_pack_capacity = np.concatenate(true_pack_capacity, axis=0)
        pred_all_volt = np.concatenate(pred_all_volt, axis=0)
        true_all_volt = np.concatenate(true_all_volt, axis=0)
        preds_to_capacity = np.min(pred_cell_capacity - pred_deltaq, axis=1)
        

        error_capacity = preds_to_capacity - true_pack_capacity

        max_error = np.max(np.abs(error_capacity))
        
        max_error_index = np.argsort(np.abs(error_capacity))[-5:]
        max_error_value = error_capacity[max_error_index]
        mean_error = np.mean(np.abs(error_capacity))
        RMSE_error = np.sqrt(np.mean(error_capacity**2))

        print(f"Test Loss: {test_loss} Volt Loss: {test_loss_volt} Q Loss: {test_loss_q} Mean Error: {mean_error}, Max Error: {max_error}, RMSE Error: {RMSE_error}")
        print(f"max 5 errors: {max_error_value}")

        result = pd.DataFrame(np.zeros((self.test_num*16, 6)), 
                              columns=['SNs', 'pred_cell', 'pred_delta_q','pred_pack_capacity', 'true_pack_capacity', 'error'])
        result['SNs'] = np.array(self.test_SNs).repeat(16)
        result['pred_cell'] = pred_cell_capacity.flatten()
        result['pred_delta_q'] = pred_deltaq.flatten()
        result['pred_pack_capacity'] = preds_to_capacity.repeat(16)
        result['true_pack_capacity'] = true_pack_capacity.repeat(16)
        result['error'] = error_capacity.repeat(16)
        result['pred_volt'] = pred_all_volt.flatten()
        result['true_volt'] = true_all_volt.flatten()

        return test_loss, result

