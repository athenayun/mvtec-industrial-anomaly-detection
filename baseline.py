from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

def image_tensor(image, size=256):
    image = image.convert('RGB').resize((size,size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, dtype=np.float32)/255).permute(2,0,1).contiguous()

class BottleDataset(Dataset):
    def __init__(self, df, root, size=256):
        self.df, self.root, self.size = df.reset_index(drop=True), Path(root), size
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(self.root / row.image_path) as im: x = image_tensor(im,self.size)
        mask = torch.zeros((self.size,self.size),dtype=torch.bool)
        if int(row.is_anomaly):
            with Image.open(self.root / row.mask_path) as im:
                mask = torch.from_numpy(np.array(im.convert('L').resize((self.size,self.size),Image.Resampling.NEAREST)) > 0)
        return x, mask, int(row.is_anomaly), str(row.image_path), str(row.defect_type)

def make_loader(df, root, size=256, batch=16, shuffle=False):
    return DataLoader(BottleDataset(df,root,size),batch_size=batch,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(42))

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,16,4,2,1),nn.ReLU(),nn.Conv2d(16,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Conv2d(64,64,4,2,1),nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(64,64,4,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.ConvTranspose2d(16,3,4,2,1),nn.Sigmoid())
    def forward(self,x): return self.decoder(self.encoder(x))

def score_map(x,recon):
    error = (x-recon).square().mean(dim=1)
    flat = error.flatten(1)
    return flat.topk(max(1,int(flat.shape[1]*0.01)),dim=1).values.mean(1), error
