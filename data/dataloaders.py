from .dataset import Vimeo90kDataset
from torch.utils.data import DataLoader
import os

class get_dataloaders():

    def __init__(self,root_dir:str, batch_size:int, num_workers:int, crop_size:tuple):

        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.crop_size = crop_size


        self.train_dataset = Vimeo90kDataset(root_dir=self.root_dir, 
                             list_file = 'tri_trainlist.txt',
                             crop_size = self.crop_size,
                             train = True)

        self.val_dataset = Vimeo90kDataset(root_dir=self.root_dir, 
                             list_file = 'tri_testlist.txt',
                             crop_size = self.crop_size,
                             train = False)

    def get_trainloader(self)->DataLoader:

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
            drop_last=True
        )

    def get_valloader(self)->DataLoader:

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
            drop_last=False
        )
        

