import os
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt


def dtw_distance(s1, s2):
    n, m = len(s1), len(s2)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw[i, j] = cost + min(
                dtw[i - 1, j],    
                dtw[i, j - 1],   
                dtw[i - 1, j - 1] 
            )
    return dtw[n, m]

class DataGenerator:
    def __init__(self, pack_data_path = 'pack_data.pkl', cell_data_path = 'cell_data.xlsx', seq_len = 50, form = 'random'):
        np.random.seed(42)
        self.seq_len = seq_len
        self.cell_data_path = cell_data_path
        self.form = form

        self.cell_data = self.process_cell_data()
        self.pack_data = np.load(pack_data_path, allow_pickle=True)
        self.train, self.test = self.split_data(self.form)
        
        self.train_dis_volt_100_dict = {}
        self.test_dis_volt_100_dict = {}
        self.train_x, self.train_y, self.test_x = self.generate_data()
    
    def process_cell_data(self):
        cell_data = defaultdict(list)
        data = pd.read_excel(self.cell_data_path)
        
        data = data[['PRO_SN', 'Cell_index', 'SUP_INTERNAL_CODE', 'SUP_CAPACITY']]

        data = data.groupby('PRO_SN').apply(lambda x: x.iloc[:16].sort_values('Cell_index'))
        
        data = data.to_dict(orient='records')

        for row in data:
            cell_data[row['PRO_SN']].append([row['SUP_INTERNAL_CODE'], row['SUP_CAPACITY']])

        return cell_data
    
    def split_data(self, form = 'random'):
        train_data = {}
        test_data = {}
        if form == 'random':
            for SN in self.pack_data.keys():
                if np.random.rand() < 0.7:
                    train_data[SN] = self.pack_data[SN]
                else:
                    test_data[SN] = self.pack_data[SN]
        elif form == 'day':
            pass
        return train_data, test_data

    def sliding_window(self, data, window_size):
        new_data = []
        for i in range(len(data) - window_size + 1):
            new_data.append(data[i:i+window_size])
        return np.array(new_data)
    
    def generate_data(self):
        train_x = []
        train_y = []
        test_x = {}
        train_dis_volt_100_vecs = []
        train_idx_starts = []
        
        for SN in self.pack_data.keys():
            if SN in self.train.keys():
                dis_data = self.pack_data[SN]['dis_data']
                dis_volt = dis_data[0] 
                min_volt_index = np.argmin(dis_volt[-1])
                dis_current = dis_data[2] * (-1)
                dis_current_100_idx = np.where(dis_current > 99)[0]
                if len(dis_current_100_idx) == 0:
                    continue
                dis_volt_100 = dis_volt[dis_current_100_idx[-1]+1, min_volt_index]
                
                self.train_dis_volt_100_dict[SN] = dis_volt[dis_current_100_idx[0]+1 : dis_current_100_idx[-1]+2, min_volt_index].copy() if len(dis_current_100_idx) > 0 else np.array([])
                train_dis_volt_100_vecs.append(self.train_dis_volt_100_dict[SN])
                train_idx_starts.append(SN)
                
        for SN in self.pack_data.keys():
            if SN in self.train.keys():
                dis_data = self.pack_data[SN]['dis_data']
                dis_volt = dis_data[0] 
                min_volt_index = np.argmin(dis_volt[-1])
                start_index = np.where(dis_volt[:,min_volt_index] <= 2.95)[0][0]
                start_volt = dis_volt[start_index:,min_volt_index]
                dis_soc = dis_data[4]
                soc = dis_soc[start_index:]
                soc = np.max(soc) - soc
                sliding_data = self.sliding_window(start_volt, self.seq_len)
                end_temp = dis_data[1][-1]
                end_temp = np.max(end_temp)
                end_temp = end_temp.reshape(1, -1)
                end_temp = end_temp.repeat(sliding_data.shape[0], axis=0)
                rest_data = self.pack_data[SN]['rest_data']
                rest_volt = rest_data[0][-1, min_volt_index]
                rest_volt = rest_volt.reshape(1, -1)
                rest_volt = rest_volt.repeat(sliding_data.shape[0], axis=0)
                cell_data = self.cell_data[SN]
                cell_data = np.array(cell_data)
                cell_data = cell_data[min_volt_index].reshape(1, -1)
                cell_feature = cell_data.repeat(sliding_data.shape[0], axis=0)
                dis_current = dis_data[2] * (-1)
                dis_current_100_idx = np.where(dis_current > 99)[0]
                if len(dis_current_100_idx) == 0:
                    continue
                
                dis_volt_100_seq = dis_volt[dis_current_100_idx[0]+1 : dis_current_100_idx[-1]+2, min_volt_index].copy()
                dis_volt_100_scalar = dis_volt[dis_current_100_idx[-1]+1, min_volt_index] if (dis_current_100_idx[-1]+1)<dis_volt.shape[0] else dis_volt[-1, min_volt_index]
                dis_volt_100 = np.array([[dis_volt_100_scalar]] * sliding_data.shape[0])
                
                dtw_feats = []
                for _ in range(sliding_data.shape[0]):
                    dtw_all = []
                    for other_SN, other_seq in self.train_dis_volt_100_dict.items():
                        if other_SN == SN:
                            continue
                        
                        if len(dis_volt_100_seq) < 2 or len(other_seq) < 2:
                            continue
                        dtw_all.append(dtw_distance(dis_volt_100_seq, other_seq))
                        
                    dtw_feats.append(np.mean(dtw_all) if len(dtw_all) > 0 else 0.0)
                dtw_feats = np.array(dtw_feats).reshape(-1, 1)
                
                sample_feats = np.concatenate([cell_feature, dis_volt_100, end_temp, rest_volt, sliding_data, dtw_feats], axis=1)
                train_x.extend(sample_feats)
                train_y.extend(soc[-sliding_data.shape[0]:])


            dis_data = self.pack_data[SN]['dis_data']
            dis_volt = dis_data[0]
            dis_volt_end = dis_data[0][-self.seq_len:]
            dis_volt_end = dis_volt_end.T
            dis_temp = dis_data[1][-1]
            dis_temp = np.max(dis_temp)
            dis_temp = dis_temp.reshape(-1, 1)
            dis_temp = dis_temp.repeat(dis_volt_end.shape[0], axis=0)
            rest_data = self.pack_data[SN]['rest_data']
            rest_volt = rest_data[0][-1]
            rest_volt = rest_volt.reshape(-1, 1)
            cell_data = self.cell_data[SN]
            cell_data = np.array(cell_data)
            dis_current = dis_data[2] * (-1)
            dis_current_100_idx = np.where(dis_current > 99)[0]
            if len(dis_current_100_idx) == 0:
                
                dis_volt_100_seq = np.zeros(1)
                dis_volt_100_scalar = 0.0
            else:
                dis_volt_100_seq = dis_volt[dis_current_100_idx[0]+1 : dis_current_100_idx[-1]+2, 0].copy()
                dis_volt_100_scalar = dis_volt[dis_current_100_idx[-1]]
            self.test_dis_volt_100_dict[SN] = dis_volt_100_seq
            dis_volt_100 = dis_volt_100_scalar.reshape(-1, 1)
            
            dtw_all = []
            for train_SN, train_seq in self.train_dis_volt_100_dict.items():
                if len(dis_volt_100_seq) < 2 or len(train_seq) < 2:
                    continue
                dtw_all.append(dtw_distance(dis_volt_100_seq, train_seq))
            dtw_feat = np.mean(dtw_all) if len(dtw_all) > 0 else 0.0
            dtw_feat_arr = np.array([dtw_feat]*dis_volt_end.shape[0]).reshape(-1, 1)
            test_data = np.concatenate([cell_data, dis_volt_100, dis_temp, rest_volt, dis_volt_end, dtw_feat_arr], axis=1)
            test_x[SN] = test_data

        train_x = np.array(train_x)
        train_y = np.array(train_y)
        return train_x, train_y, test_x

data_generator = DataGenerator()
train_x, train_y, test_x = data_generator.train_x, data_generator.train_y, data_generator.test_x

model = KNeighborsRegressor(n_neighbors=3)
model.fit(train_x, train_y)


test_y = {}
for SN in test_x.keys():
    test_y[SN] = model.predict(test_x[SN])

plt.figure(figsize=(10, 6))
train_volt = train_x[:,-2] 
train_soc = train_y
plt.scatter(train_volt, train_soc)
plt.savefig('train_deltaQ.png')

vis_data = []
for SN in list(test_x.keys()):
    volt = test_x[SN][:,-2] 
    soc = test_y[SN]
    plt.scatter(volt, soc)
plt.savefig('predicted_deltaQ.png')
plt.show()

np.save('predicted_deltaQ.npy', test_y)