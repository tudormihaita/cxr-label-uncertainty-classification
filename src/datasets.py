import os
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

class CheXpertMultiLabelDataset(Dataset):
    def __init__(self, df, img_dir, target_labels, transform=None):
        self.df = df.reset_index(drop=True)
        self.df = self.df.fillna(0)
        self.img_dir = img_dir
        self.target_labels = target_labels
        self.transform = transform

        self.y_cols = [col + "_y" for col in target_labels]
        self.u_cols = [col + "_u" for col in target_labels]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.img_dir, row['Path'])
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        labels = torch.tensor(row[self.y_cols].values.astype('float32'))
        uncertainty = torch.tensor(row[self.u_cols].values.astype('float32'))

        return image, labels, uncertainty