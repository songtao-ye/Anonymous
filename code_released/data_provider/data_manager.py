import os
import pandas as pd
import numpy as np
import numpy as np
from scipy.interpolate import interp1d

import matplotlib.pyplot as plt

devices = np.array([
    [1, 2, 3, 4, 5, 6, 7, 8],
    [16, 15, 14, 13, 12, 11, 10, 9]
])

temp_positions = {
    'top': [1.5, 4.5, 7.5],    
    'bottom': [1.5, 4.5, 7.5]  
}

def interpolate_temperatures(temps_top, temps_bottom):
    x_points = [0.5, 3.5, 6.5]  
    x_new = np.arange(8)      
    
    f_top = interp1d(x_points, temps_top, kind='quadratic', fill_value='extrapolate')
    f_bottom = interp1d(x_points, temps_bottom, kind='quadratic', fill_value='extrapolate')
    
    temps_top_interp = f_top(x_new)
    temps_bottom_interp = f_bottom(x_new)
    
    return np.array([temps_top_interp, temps_bottom_interp])



class DataManager(object):
    np.random.seed(1234)

    def __init__(self, pack_path, cell_path, deltaq_path, seq_len = 50, chg_cutoff_Ah= 30, form = 'random', split_ratio = 0.7, key_window = 50):
        self.pack_path = pack_path
        self.cell_path = cell_path
        self.deltaq_path = deltaq_path  
        self.seq_len = seq_len
        self.chg_cutoff_Ah = chg_cutoff_Ah
        self.form = form
        self.split_ratio = split_ratio
        self.key_window = key_window

        self.noise_mean = 0
        self.noise_std = 0
        self.noise_max = 0
        self.noise_min = 0

        pack_data, cell_data, deltaq_data, self.SNs = self.load_raw_data()
        self.static_x, time_series_x, delta_qs, self.pack_capacities, volt_targets = self.generate_data(pack_data, cell_data, deltaq_data) 
        self.max_seq_len = max([len(item[0]) for item in time_series_x])

        print(self.get_avg_std(self.pack_capacities))
        print(self.get_avg_std(delta_qs))
        
        self.train_x, self.test_x, self.train_y, self.test_y, self.test_SNs = self.split_data(self.static_x, time_series_x, delta_qs, self.pack_capacities, volt_targets, form = self.form)
        
        self.print_data_info()
        print(f'noise_mean: {self.noise_mean}, noise_std: {self.noise_std}, noise_max: {self.noise_max}, noise_min: {self.noise_min}')

    def print_data_info(self):
        print('>>> train pack num: {}, test pack num: {}, total pack num: {}'.format(len(self.train_x), len(self.test_x), len(self.SNs)))

    def get_avg_std(self, input: list):
        avg = np.array(input).mean() 
        std = np.array(input).std() 
        return avg, std
        
    def load_raw_data(self):
        pack_data = np.load(self.pack_path, allow_pickle=True)

        cell_data = pd.read_excel(self.cell_path)
        cell_data = cell_data.groupby('PRO_SN').apply(lambda x: x.iloc[:16].sort_values('Cell_index'))

        deltaq_data = np.load(self.deltaq_path, allow_pickle=True)

        SNs = list(pack_data.keys())

        return pack_data, cell_data, deltaq_data, SNs
    
    def split_data(self, static_x, time_series_x, delta_qs, pack_capacities, volt_targets, form = 'random'):
        train_x = []
        train_y = []
        test_x = []
        test_y = []
        test_SNs = []

        if form == 'random':
            for i in range(len(static_x)):
                if np.random.rand() < self.split_ratio:
                    train_x.append([static_x[i], time_series_x[i]])
                    train_y.append([delta_qs[i], pack_capacities[i], volt_targets[i]])
                else:
                    test_x.append([static_x[i], time_series_x[i]])
                    test_y.append([delta_qs[i], pack_capacities[i], volt_targets[i]])
                    test_SNs.append(self.SNs[i])
        elif form == 'day':
            pass

        return train_x, test_x, train_y, test_y, test_SNs

    def key_volt_selection(self, dis_data, rest_data, chg_data):
        dis_1C_end_index = np.where(dis_data[2]>-51)[0][0]
        mask = np.zeros(dis_data[0].shape[0]+ rest_data[0].shape[0] + chg_data[0].shape[0])
        mask[:self.key_window] = 1
        mask[dis_1C_end_index:dis_1C_end_index+self.key_window] = 1
        mask[dis_1C_end_index+self.key_window:dis_1C_end_index+2*self.key_window] = 1
        mask[dis_data[0].shape[0]-self.key_window: dis_data[0].shape[0]+self.key_window] = 1
        mask[dis_data[0].shape[0]+rest_data[0].shape[0]-self.key_window:
             dis_data[0].shape[0]+rest_data[0].shape[0]+self.key_window] = 1
        mask[-self.key_window:] = 1

        if np.sum(mask) !=400:
            return None

        return mask
    
    def generate_data(self, pack_data, cell_data, deltaq_data):
        static_x= []
        time_series_x = []
        delta_qs = []
        pack_capacities = []
        volt_targets = []

        for SN in pack_data.keys():
            dis_data = pack_data[SN]['dis_data'] # V, T, I, Q_C, Q_D
            rest_data = pack_data[SN]['rest_data'] # V, T, I
            chg_data = pack_data[SN]['chg_data'] # V, T, I, Q_C, Q_D
            cell_data_ = cell_data[cell_data['PRO_SN'] == SN]


            pack_capacity = chg_data[3][-1]

            delta_q = deltaq_data.item()[SN]
            delta_q = delta_q.reshape(-1,1)

            volt_target = chg_data[0][-1].reshape(-1,1)

            chg_cutoff_idx = np.where(chg_data[3] >= self.chg_cutoff_Ah)[0][0]
            chg_data = [chg_data_[:chg_cutoff_idx] for chg_data_ in chg_data]

            _cell_capacity, _cell_resistance = self._cell_feature_extraction(cell_data_)

            _start_volt, _end_volt, _volt_diff, _dis_capacity, _dis_start_temp, _dis_end_temp = \
                self._dis_feature_extraction(dis_data)

            _chg_start_volt, _chg_end_volt, _chg_end_volt_diff, _chg_end_temp, _chg_end_temp_diff = self._chg_feature_extraction(chg_data)

            _dis_relax_volt = self._rest_feature_extraction(rest_data)

            feat = np.concatenate((_cell_capacity, 
                                   _cell_resistance, 
                                   delta_q,
                                   _start_volt, 
                                   _end_volt, 
                                   _volt_diff, 
                                   _dis_capacity, 
                                   _dis_relax_volt, 
                                   _dis_start_temp, 
                                   _dis_end_temp,
                                   _chg_start_volt, 
                                   _chg_end_volt, 
                                   _chg_end_temp), axis=1)
            
            volt = np.concatenate((dis_data[0], rest_data[0], chg_data[0]), axis=0)


            key_volt_mask = self.key_volt_selection(dis_data, rest_data, chg_data)
            if key_volt_mask is None:
                print(f'{SN} the length of key_volt_mask is not 400')
                continue
            
            static_x.append(feat)
            time_series_x.append((volt, key_volt_mask))

            delta_qs.append(delta_q)
            pack_capacities.append(pack_capacity)
            volt_targets.append(volt_target)
            
        return static_x, time_series_x, delta_qs, pack_capacities, volt_targets
    
    def _cell_feature_extraction(self, cell_data):
        _cell_capacity = cell_data['SUP_CAPACITY'].values.reshape(-1,1)
        _cell_resistance = cell_data['SUP_INTERNAL_CODE'].values.reshape(-1,1)

        return _cell_capacity, _cell_resistance

    def _dis_feature_extraction(self, dis_data):
        dis_volt = dis_data[0]

        _start_volt = dis_volt[0].reshape(-1,1)
        _end_volt = dis_volt[-1].reshape(-1,1)
        _volt_diff = _end_volt - _start_volt

        _dis_capacity = dis_data[4][-1]*(-1)
        _dis_capacity = np.ones_like(_start_volt)*_dis_capacity.reshape(-1,1)

        dis_temp = dis_data[1]
        _dis_start_temp = dis_temp[1].max()
        _dis_start_temp = np.ones_like(_start_volt)*_dis_start_temp

        _dis_end_temp = dis_temp[-1].max()
        _dis_end_temp = np.ones_like(_end_volt)*_dis_end_temp

        return _start_volt, _end_volt, _volt_diff, _dis_capacity, _dis_start_temp, _dis_end_temp

    def _rest_feature_extraction(self, rest_data):
        rest_volt = rest_data[0]

        _dis_relax_volt = rest_volt[-1] - rest_volt[0]
        _dis_relax_volt = _dis_relax_volt.reshape(-1,1)

        return _dis_relax_volt
    
    def _chg_feature_extraction(self, chg_data):
        chg_volt = chg_data[0]

        _chg_start_volt = chg_volt[0].reshape(-1,1)
        _chg_end_volt = chg_volt[-1].reshape(-1,1)

        _chg_end_volt_diff = _chg_end_volt - _chg_start_volt

        _chg_end_temp = chg_data[1][-1].max()
        _chg_end_temp = np.ones_like(_chg_end_volt)*_chg_end_temp

        _chg_end_temp_diff = chg_data[1][-1].max() - chg_data[1][0].max()
        _chg_end_temp_diff = np.ones_like(_chg_end_volt)*_chg_end_temp_diff

        return _chg_start_volt, _chg_end_volt, _chg_end_volt_diff, _chg_end_temp, _chg_end_temp_diff


if __name__ == '__main__':
    data = DataManager(pack_path = 'pack_data.pkl', 
    cell_path = 'cell_data.xlsx', 
    deltaq_path = 'predicted_deltaQ.npy')

    print('ok')
    print(data.max_seq_len)
    