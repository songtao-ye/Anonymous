import numpy as np

import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    new_time_series_x = [torch.tensor(item[1], dtype=torch.float32) for item in batch]
    time_series_x = pad_sequence(new_time_series_x, batch_first=True, padding_value=0).permute(0, 2, 1)
    padding_mask = (time_series_x == 0)

    key_volt = torch.stack([torch.tensor(item[1][item[2]==1], dtype=torch.float32) for item in batch]).permute(0, 2, 1)
    static_x = torch.stack([torch.tensor(item[0], dtype=torch.float32) for item in batch])
    delta_q = torch.stack([torch.tensor(item[3], dtype=torch.float32) for item in batch])
    pack_capacity = torch.stack([torch.tensor(item[4], dtype=torch.float32) for item in batch])
    volt_target = torch.stack([torch.tensor(item[5], dtype=torch.float32) for item in batch])

    return static_x, time_series_x, key_volt, delta_q, pack_capacity, volt_target, padding_mask

class CustomData(Dataset):
    def __init__(self, x, y, SNs = None, scale_static = True, scaler_static = None):
        self.static_x = np.array([x[i][0] for i in range(len(x))])
        self.time_series_x = [x[i][1][0] for i in range(len(x))]
        self.key_volt = [x[i][1][1] for i in range(len(x))]

        self.delta_q = np.concatenate([y[i][0] for i in range(len(y))], axis=1).T
        self.pack_capacity = np.array([y[i][1] for i in range(len(y))])
        self.volt_target = np.concatenate([y[i][2] for i in range(len(y))], axis=1).T

        
        if SNs is not None:
            self.SNs = SNs

        if scale_static:
            if scaler_static is None:
                self.scaler_static = StandardScaler()
                self.scaler_static.fit(self.static_x.reshape(-1, self.static_x.shape[2]))
            else:
                self.scaler_static = scaler_static

            self.static_x = self.scaler_static.transform(self.static_x.reshape(-1, self.static_x.shape[2])).reshape(self.static_x.shape)
        else:
            self.scaler_static = scaler_static


    def __len__(self):
        return len(self.pack_capacity)
    
    def __getitem__(self, index):
        return self.static_x[index], \
            self.time_series_x[index], \
            self.key_volt[index], \
            self.delta_q[index], \
            self.pack_capacity[index], \
            self.volt_target[index]
    
    def inverse_transform(self, x, type = 'static'):
        if type == 'static':
            return self.scaler_static.inverse_transform(x)
    
    def get_SNs(self):
        return self.SNs
    
    def get_scaler(self, type = 'static'):
        if type == 'static':
            return self.scaler_static

if __name__ == '__main__':
    from data_manager import DataManager

    dataset = DataManager(pack_path = 'pack_data.pkl', 
                          cell_path = 'cell_data.xlsx', 
                          deltaq_path = 'predicted_deltaQ.npy')

    train_loader = CustomData(dataset.train_x, dataset.train_y, scale=True)
    test_loader = CustomData(dataset.test_x, dataset.test_y, dataset.test_SNs, scale=True, scaler=train_loader.get_scaler())

    print(train_loader[0])
