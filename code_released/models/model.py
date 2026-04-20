import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.layers.Embed import StaticEmbedding, PatchEmbedding
from models.layers.Transformer_EncDec import Encoder, EncoderLayer
from models.layers.SelfAttention_Family import FullAttention, AttentionLayer

class GLU(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, output_size)
        self.fc2 = nn.Linear(input_size, output_size)
        self.glu = nn.GLU()

    def forward(self, x):
        a = self.fc1(x)
        b = self.fc2(x)
        return self.glu(torch.cat([a, b], dim=-1))
    
class GateAddNorm(nn.Module):
    def __init__(self, input_size, output_size):
        super(GateAddNorm, self).__init__()
        self.glu = GLU(input_size, input_size)
        self.projection = nn.Linear(input_size, output_size) if input_size != output_size else nn.Identity()
        self.layer_norm = nn.LayerNorm(output_size)

    def forward(self, x, skip_a):
        x = self.glu(x)
        x = x + skip_a
        return self.layer_norm(self.projection(x))
    
class GRN(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=None, context_size=None, dropout=0.0):
        super(GRN, self).__init__()
        hidden_size = input_size if hidden_size is None else hidden_size
        self.lin_a = nn.Linear(input_size, hidden_size)
        self.lin_c = nn.Linear(context_size, hidden_size) if context_size is not None else None
        self.lin_i = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.project_a = nn.Linear(input_size, hidden_size) if hidden_size != input_size else nn.Identity()
        self.gate = GateAddNorm(hidden_size, output_size)

    def forward(self, a: Tensor, c: Optional[Tensor] = None):
        
        x = self.lin_a(a)
        if c is not None:
            x = x + self.lin_c(c).unsqueeze(1)
        x = F.elu(x)
        x = self.lin_i(x)
        x = self.dropout(x)
        return self.gate(x, self.project_a(a))

class VariableSelectionNetwork(nn.Module):
    def __init__(self, d_model, variable_num, dropout=0.0):
        super(VariableSelectionNetwork, self).__init__()
        self.joint_grn = GRN(d_model*variable_num, variable_num, hidden_size=d_model, dropout=dropout)
        self.variable_grns = nn.ModuleList([GRN(d_model, d_model, dropout=dropout) for _ in range(variable_num)])

    def forward(self, x: Tensor, context: Optional[Tensor] = None):
        x_flattened = torch.flatten(x, start_dim=-2)
        selection_weights = self.joint_grn(x_flattened, context)
        selection_weights = F.softmax(selection_weights, dim=-1)

        x_processed = torch.stack([grn(x[...,i,:]) for i, grn in enumerate(self.variable_grns)], dim=-1)

        selection_result = torch.matmul(x_processed, selection_weights.unsqueeze(-1)).squeeze(-1)
        return selection_result

class StaticEncoder(nn.Module):
    '''
    input: (batch_size, battery_num, static_feat)
    
    layers:
        - embedding
        - encoder   Transformer or VSN+GRN
    '''
    def __init__(self, d_model, enc_in, dropout):
        super(StaticEncoder, self).__init__()

        self.static_embedding = nn.ModuleList([StaticEmbedding(1, d_model, dropout) for _ in range(enc_in)])

        self.vsn = VariableSelectionNetwork(d_model, enc_in, dropout)
        self.grn = GRN(d_model, d_model, dropout = dropout)
    
    def forward(self, x_enc):
        x_enc = torch.stack([embed(x_enc[:,:,i].unsqueeze(-1)) for i, embed in enumerate(self.static_embedding)], dim=-2)
        x_enc = self.vsn(x_enc) # b, 16, d 
        x_enc = self.grn(x_enc) # b, 16, d
        return x_enc

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x
    
class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)

# # static MAE: 0.1096 MAX E: 1.0776
# # static MAE: 0.1142 MAX E: 0.6784
# class our_model(nn.Module):
#     def __init__(self, configs):
#         super(our_model, self).__init__()
#         self.d_model = configs.d_model
#         self.enc_in = configs.enc_in
#         self.dropout = configs.dropout
#         self.e_layers = configs.e_layers
#         self.n_heads = configs.n_heads
#         self.d_ff = configs.d_ff
#         self.factor = configs.factor
#         self.output_attention = configs.output_attention
#         self.activation = configs.activation

#         self.static_encoder = StaticEncoder(self.d_model, self.enc_in, self.dropout)

#         self.multi_head_attention = Encoder(
#             [
#                 EncoderLayer(
#                     AttentionLayer(
#                         FullAttention(False, self.factor, attention_dropout=self.dropout,
#                                       output_attention=self.output_attention), self.d_model, self.n_heads),
#                     self.d_model,
#                     self.d_ff,
#                     dropout=self.dropout,
#                     activation=self.activation
#                 ) for l in range(self.e_layers)
#             ],
#             norm_layer=nn.LayerNorm(self.d_model)
#         )

#         self.decoder_static = nn.Linear(self.d_model, 1, bias=True)

#     def forward(self, static_x, time_series_x, key_volt_x, mask=None):
#         static_x_enc = self.static_encoder(static_x)
#         static_x_enc, attns = self.multi_head_attention(static_x_enc, attn_mask=None)
#         out = self.decoder_static(static_x_enc).squeeze(-1)
#         return out, out


class our_model(nn.Module):
    def __init__(self, configs):
        super(our_model, self).__init__()
        self.d_model = configs.d_model
        self.enc_in = configs.enc_in
        self.dropout = configs.dropout
        self.e_layers = configs.e_layers
        self.n_heads = configs.n_heads
        self.d_ff = configs.d_ff
        self.factor = configs.factor
        self.output_attention = configs.output_attention
        self.activation = configs.activation
        self.patch_len = configs.patch_len
        

        ### static 
        self.static_encoder = StaticEncoder(self.d_model, self.enc_in, self.dropout)

        ### time series
        # glb embedding
        self.glb_embedding = PatchEmbedding(d_model = self.d_model, patch_len = self.patch_len, stride = self.patch_len, padding = 0, dropout = 0)
        self.glb_lstm = nn.LSTM(input_size = self.d_model, hidden_size = self.d_model, num_layers = 2, batch_first = True)

        # part embedding
        self.part_embedding = PatchEmbedding(d_model = self.d_model, patch_len = self.patch_len//2, stride = self.patch_len//2, padding = 0, dropout = 0)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, self.factor, attention_dropout=self.dropout,output_attention=False), 
                                      self.d_model, self.n_heads),
                    self.d_model,
                    self.d_ff,
                    dropout=self.dropout,
                    activation=self.activation
                ) for l in range(self.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(self.d_model)
        )

        self.t_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, self.factor, attention_dropout=self.dropout,output_attention=False), 
                                      self.d_model, self.n_heads),
                    self.d_model,
                    self.d_ff,
                    dropout=self.dropout,
                    activation=self.activation
                ) for l in range(self.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(self.d_model)
        )

        self.decoder = nn.Linear(self.d_model, 1, bias=True)
        self.v_decoder = nn.Linear(self.d_model, 1, bias=True)


    def forward(self, static_x, time_series_x, key_volt_x, mask=None):
        b, n_cells, _ = time_series_x.shape

        ### static
        static_x_enc = self.static_encoder(static_x)#.unsqueeze(2) #(b, n_cells, 1, d_model)


        ts_embed, _ = self.glb_embedding(time_series_x)
        ts_embed = torch.reshape(ts_embed, 
                                 (ts_embed.shape[0] * ts_embed.shape[1], ts_embed.shape[2], ts_embed.shape[3]))
        ts_embed, _ = self.glb_lstm(ts_embed)
        ts_embed = ts_embed[:, -1, :]      
        # ts_embed = ts_embed.unsqueeze(1)
        ts_embed = torch.reshape(ts_embed, (b, n_cells, -1)).unsqueeze(2)
        
        part_embed, _ = self.part_embedding(key_volt_x)  #(b, n_cells, n_patches, d_model)

        ts_embed = torch.cat([ts_embed, part_embed, static_x_enc.unsqueeze(2), ], dim = 2)   #(b, n_cells, n_patches + 1, d_model)
        ts_embed = ts_embed.view(b*n_cells, -1, self.d_model)
        ts_enc, _ = self.t_encoder(ts_embed)
        ts_enc = ts_enc.view(b, n_cells, -1, self.d_model)[:,:,-1,:]    #(b, n_cells, d_model)
        out_volt = self.v_decoder(ts_enc)

        # out_volt = out_volt * stdev + means
        out_volt = out_volt.squeeze(-1)


        enc,_ = self.encoder(static_x_enc, ts_enc)
        out_q = self.decoder(enc).squeeze(-1)
        
        return out_volt, out_q


    
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Training')
    parser.add_argument('--e_layers', type=int, default=4, help='num of layers')
    parser.add_argument('--n_heads', type=int, default=4, help='num of head')
    parser.add_argument('--dropout', type=float, default=0., help='dropout rate')
    parser.add_argument('--d_model', type=int, default=64, help='feature size')
    parser.add_argument('--enc_in', type=int, default=9, help='encoder input size')
    parser.add_argument('--c_out', type=int, default=1, help='output size')
    parser.add_argument('--output_attention', type=bool, default=False, help='whether to output attention')
    parser.add_argument('--activation', type=str, default='relu', help='activation')
    parser.add_argument('--factor', type=int, default=5, help='factor')
    parser.add_argument('--d_ff', type=int, default=128, help='d_ff')
    parser.add_argument('--patch_len', type=int, default=10, help='patch length')

    configs = parser.parse_args()

    model = our_model(configs)
    static_x = torch.ones((64, 16, 9))
    time_series_x = torch.ones((64, 16, 2000))
    key_volt_x = torch.ones((64, 16, 400))
    out = model(static_x, time_series_x, key_volt_x)
    print(out.shape)