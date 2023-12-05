
import numpy as np
import pandas as pd
import random

from PIL import Image
import mindspore as ms
import mindspore.dataset as ds
import mindspore.dataset.vision as py_trans
from mindspore.dataset.transforms import Compose

import os



'''
data structure:
--root_dir
    --C1_crop
        --1-1-1-submit-00000
            --1.png
            --2.png
    --C2_crop
    --C3_crop

--label_dir
    --train_set.csv
'''
MEAN=(0.485*255., 0.456*255., 0.406*255.)
STD=(0.229*255., 0.224*255., 0.225*255.)

def build_transform(input_size=(224,224), train=False):
    if train:
        transforms_list = [
            py_trans.Resize(size=input_size),
            py_trans.HorizontalFlip(),
            #py_trans.Affine(degrees=5, translate=[0.04, 0.04], scale=1.04, shear=0),
            #py_trans.Rotate(degrees=90),
            py_trans.Normalize(mean=MEAN, std=STD),
            py_trans.HWC2CHW(),
            py_trans.ToType(ms.float32)]
    if not train:
        transforms_list = [
            py_trans.Resize(size=input_size),
            py_trans.Normalize(mean=MEAN, std=STD),
            py_trans.HWC2CHW(),
            py_trans.ToType(ms.float32)]
    return transforms_list

def build_image_dataset(root_dir, video_list, mos_list=None, sample=5, seq=False):
    image_list = []
    mos_list_image = []
    for i, video in enumerate(video_list):
        images = os.listdir(os.path.join(root_dir, video))
        images.sort()

        if not seq:
            if len(images)<sample: sample = len(images)
            image_sampled = random.sample(images, sample)
            for image in image_sampled: 
                image_list.append(os.path.join(root_dir, video, image))
                if mos_list is not None:
                    mos_list_image.append(mos_list[i])
            
        elif seq:
            start = random.randint(0, len(images)-sample)
            image_sampled = images[start: start+sample]
            sampled_list = []
            for image in image_sampled:
                sampled_list.append(os.path.join(root_dir, video, image))
            image_list.append(sampled_list)
            mos_list_image.append(mos_list[i])

    return image_list, mos_list_image    



class DFGCFrameDataset():

    def __init__(self, root_dir, label_dir, seq=False, sample=5, extra_data=None):
        self.seq = seq

        label_dfgc = pd.read_csv(label_dir)
        video_list_dfgc = list(label_dfgc['file'])
        video_list_dfgc = [v.replace('/', '_crop/').replace('.mp4', '') for v in video_list_dfgc]
        mos_list_dfgc = list(label_dfgc['mos'])

        self.video_list = []
        self.img_list = []
        self.mos_list = []

        # proceed DFGC data
        image_list_dfgc, mos_image_list_dfgc = build_image_dataset(root_dir, video_list_dfgc, mos_list_dfgc, sample=sample, seq=seq)
        self.video_list += video_list_dfgc
        self.img_list += image_list_dfgc
        self.mos_list += mos_image_list_dfgc

        # proceed extra data
        if extra_data is not None:
            extra_file = pd.read_csv(extra_data)
            video_list_extra = list(extra_file['file'])
            mos_list_extra = list(extra_file['mos'])
            
            image_list_extra, mos_image_list_extra = build_image_dataset(root_dir, video_list_extra, mos_list_extra, sample=sample, seq=seq)
            self.video_list += video_list_extra
            self.img_list += image_list_extra
            self.mos_list += mos_image_list_extra


    def __getitem__(self, index):

        if self.seq:
            img_path = self.img_list[index]
            img = []
            for p in img_path:
                img.append(np.array(Image.open(p).resize((500,500))))
            img = np.stack(img, axis=0)

        if not self.seq:  # uses each image independently
            img_path = self.img_list[index]
            img = Image.open(img_path)
            
        if len(self.mos_list)==len(self.img_list): label = self.mos_list[index]
        else: label=None
            
        return (img, label)


    def __len__(self):
        return len(self.img_list)


# for test data without label, also return img path for futher score fusion
class DFGCFrameTestDataset():

    def __init__(self, root_dir, csv_dir, seq=False, sample=5):
        self.seq = seq

        label_dfgc = pd.read_csv(csv_dir, names=['file'])
        video_list_dfgc = list(label_dfgc['file'])
        video_list_dfgc = [v.replace('/', '_crop/').replace('.mp4', '') for v in video_list_dfgc]

        self.video_list = []
        self.img_list = []

        # proceed DFGC data
        image_list_dfgc, _ = build_image_dataset(root_dir, video_list_dfgc, None, sample=sample, seq=seq)
        self.video_list += video_list_dfgc
        self.img_list += image_list_dfgc
            

    def __getitem__(self, index):

        if self.seq:
            img_path = self.img_list[index]
            img = []
            for p in img_path:
                img.append(np.array(Image.open(p).resize((500,500))))
            img = np.stack(img, axis=0)

        if not self.seq:  # uses each image independently
            img_path = self.img_list[index]
            img = Image.open(img_path)
            
        return (img, img_path)


    def __len__(self):
        return len(self.img_list)


# code test
if __name__=='__main__':

    root_dir = r'/hd2/sunxianyun/DFGC2023_code/2-achilles10/data'
    label_dir = r'/hd2/sunxianyun/DFGC2023_code/2-achilles10/data/label/train_set.csv'
    extra_data = r'/hd2/sunxianyun/DFGC2023_code/2-achilles10/data/label/train_set_plus_img1.csv'

    test_file = r'/hd2/sunxianyun/DFGC2023_code/2-achilles10/data/label/test_set1.txt'

    dataset_generator = DFGCFrameTestDataset(root_dir, test_file, seq=False, sample=50)
    dataset = ds.GeneratorDataset(dataset_generator, ['img', 'path'], shuffle=True, python_multiprocessing=True)

    transform_list = Compose(build_transform(input_size=(224,224), train=False))
    dataset = dataset.map(operations=transform_list, input_columns=['img'])
    dataset = dataset.batch(batch_size=10, drop_remainder=True)
    #train_set, val_set = dataset.split([0.7, 0.3])


    for data in dataset.create_tuple_iterator():
        print(type(data))
        print(data[0].shape)
        print(data[1])
        break

    # 打印数据条数
    print("data size:", dataset.get_dataset_size())
