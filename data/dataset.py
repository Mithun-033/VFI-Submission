import torch
import random 
import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as tf


class Vimeo90kDataset(Dataset):
    def __init__(self,root_dir:str,list_file:str, crop_size=(256,256), train:bool = True):
        super().__init__()
        self.root_dir = root_dir
        self.sequence_dir = os.path.join(root_dir,"sequences")
        self.crop_size = crop_size
        self.train = train

        with open(os.path.join(root_dir,list_file),'r') as filo:
            self.tri_list = [line.strip() for line in filo if line.strip()]

    def __len__(self):
        return len(self.tri_list)

    def __getitem__(self, index):
        path = self.tri_list[index]
        
        folder_path = os.path.join(self.sequence_dir,path)

        # here now we load the images after setting up the path for the dataset

        im1 = Image.open(os.path.join(folder_path,'im1.png')).convert('RGB')
        im2 = Image.open(os.path.join(folder_path,'im2.png')).convert('RGB')
        im3 = Image.open(os.path.join(folder_path,'im3.png')).convert('RGB')

        # Here we are now converting teh images to tensors

        im1 = tf.to_tensor(im1)
        im2 = tf.to_tensor(im2)
        im3 = tf.to_tensor(im3)

        if self.train:
            # now here we crop the image to be fed into the Neural Network. This is done to make the model learn universal motion graphics,
            # as from different, different parts of a single image the model goes through rigourous training and does not overfit by training from fixed positions
            # We randomly choose the cropped part
            _,h,w = im1.shape
            th, tw = self.crop_size

            i = random.randint(0,h-th)
            j = random.randint(0, w-tw)

            im1 = tf.crop(im1,i,j,th,tw)
            im2 = tf.crop(im2,i,j,th,tw)
            im3 = tf.crop(im3,i,j,th,tw)

            # Now we horizontaly or vertically flip the image, so the model learns from every angle, not only in a single particular provided configuration of image

            # RANDOMLY CHOOSING THE CONFIGURATION ON A 50% chance
            if random.random() > 0.5:
                im1 = tf.hflip(im1)
                im2 = tf.hflip(im2)
                im3 = tf.hflip(im3)


            if random.random() > 0.5:
                im1 = tf.vflip(im1)
                im2 = tf.vflip(im2)
                im3 = tf.vflip(im3)

            # we also randomly flip the images, so that the model not only learns in one single direction, 
            # so this increases the training data (by a factor of 2 on large dataset), and also makes the model to learn INTERPOLATE(I0,I3) = INTERPOLATE(I3,I0)
            if random.random() > 0.5:
                im1, im3 = im3, im1

        else:
            # if we are not training, we just center crop the image to the required size
            im1 = tf.center_crop(im1,self.crop_size)
            im2 = tf.center_crop(im2,self.crop_size)
            im3 = tf.center_crop(im3,self.crop_size)

        x = torch.cat([im1,im3],dim=0)#concatinating (6,H,W)

        # this is target frame (3,H,W)
        y = im2
        return x,y

