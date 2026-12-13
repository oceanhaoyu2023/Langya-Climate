import torch
import torch.nn as nn
import torch.nn.functional as F 

def gpe_parameters(Mlat, Mlon, Mt, num_heads, show_init_gpe=True):
    pe = torch.zeros(((Mlat**2) * (2 * Mlon - 1) * (2 * Mt - 1), num_heads))
    gpe = GeoPositionEmbedding(pe)
    return gpe._init_gpe_index(Mlat, Mlon, Mt, show_init_gpe)


class GeoPositionEmbedding(nn.Parameter):
    def __init__(self, data, requires_grad=True):
        super(GeoPositionEmbedding, self).__init__()
        # Initialize the parameter tensor
        nn.init.uniform_(self, -0.1, 0.1)
        self.geo_coords = None

    def _init_gpe_index(self, Mlat, Mlon, Mt, show_init_gpe=True):
        # Handle longitude wrapping
        coord_t = torch.arange(Mt)
        coord_t = coord_t[:,None] - coord_t[None,:] + Mt - 1
        coord_t = coord_t.flatten()
        if show_init_gpe:
            print(f'Relative position index of time:\n{coord_t}\nshape is: {coord_t.shape}\n')
            
        coord_lon = torch.arange(Mlon)
        coord_lon = coord_lon[:,None] - coord_lon[None,:] + Mlon - 1
        coord_lon = coord_lon.flatten()
        if show_init_gpe:
            print(f'Relative position index of longitude:\n{coord_lon}\nshape is: {coord_lon.shape}\n')

        coord_lat = torch.arange(Mlat*Mlat)
        coord_lat = coord_lat.flatten()
        if show_init_gpe:
            print(f'Absolute position index of latitude:\n{coord_lat}\nshape is: {coord_lat.shape}\n')
 
        # Create the geo position index table
        self.geo_coords = coord_lat[:,None,None] + coord_lon[None,:,None] *Mlat**2 + coord_t[None,None,:] *Mlat**2 * (Mlon*2-1)
        self.geo_coords = self.geo_coords.flatten()
        self.geo_coords.requires_grad_(False)
        if show_init_gpe:
            print(f'GeoPositionEmbedding learnable parameters with shape: {self.shape}, coords shape: {self.geo_coords.shape}\n')
            print(f'unique index size: {self.geo_coords.unique().shape}\n')
            print(f'maxium index is: {self.geo_coords.max()}\nminium index is: {self.geo_coords.min()}\n')
            print(f'Position index of elements is:\n{self.geo_coords[:100]} ([:100])\n')
        return self
    def embed(self, ):
        return self[self.geo_coords]

if __name__ == '__main__':
    a = gpe_parameters(7,7,4,num_heads=3,show_init_gpe=True)
    print(a.shape)
