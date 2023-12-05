import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore.dataset.transforms import Compose

from mindcv.models import create_model

import pandas as pd
from tqdm import tqdm
import os
import argparse

from datasets import DFGCFrameTestDataset, build_transform
from uilts.view import view_pred_result



def predict(args):
    # create dataset
    root_dir = args.root_dir
    label_dir = os.path.join(root_dir, 'label', 'test_set'+args.phase+'.txt')

    dataset_generator = DFGCFrameTestDataset(root_dir, label_dir, seq=False, sample=20)
    dataset = ds.GeneratorDataset(dataset_generator, ['img', 'path'], shuffle=False, python_multiprocessing=True)

    transform_list = Compose(build_transform(input_size=(384,384), train=False))
    dataset = dataset.map(operations=transform_list, input_columns=['img'])
    dataset = dataset.batch(batch_size=args.batch_size, drop_remainder=False)

    num_batches = dataset.get_dataset_size()
    print(f'test set size: {num_batches}, with batch size {args.batch_size}')

    # create model
    network = create_model(
        model_name='convnext_tiny',
        num_classes=1,
        in_channels=3,
        drop_rate=None,
        drop_path_rate=None,
        pretrained=False,
        checkpoint_path=args.ckpt_url,
        ema=False,
    )

    model = ms.Model(network)

    image_path_list = []
    pred_list = []
    for batchdata in tqdm(dataset.create_tuple_iterator()):
        pred = list(model.predict(batchdata[0]).asnumpy().squeeze())
        path = list(batchdata[1].asnumpy())
        
        pred_list += pred
        image_path_list += path
    
    view_pred_result(image_path_list, pred_list, label_dir, root_dir, output_path=args.out_dir, phase=args.phase)
    


if __name__=='__main__':
    ms.set_seed(42)
    ms.set_context(mode=ms.GRAPH_MODE, device_target='GPU')

    parser = argparse.ArgumentParser(description='DFGC training')
    parser.add_argument('--root_dir', default="/dataset/data" ,help='path to train dataset')
    parser.add_argument('--out_dir', default="/result" ,help='path to output trained models')
    parser.add_argument('--batch_size', type=int, default=32, help='how much batch_size in epoch')
    parser.add_argument('--phase', type=str, default='1', help='test on testset 1, 2, or 3')    

    parser.add_argument('--ckpt_url', default="", help='load model path')
    args = parser.parse_args()
    
    predict(args)