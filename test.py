import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore.dataset.transforms import Compose

from mindcv.models import create_model

import pandas as pd
from tqdm import tqdm

from datasets import DFGCFrameTestDataset, build_transform
from uilts.view import view_pred_result



def predict():
    # create dataset
    root_dir = r'/hd2/sunxianyun/DFGC2023_code/2-achilles10/data'
    label_dir = r'/hd2/sunxianyun/DFGC2023_code/2-achilles10/data/label/test_set3.txt'

    dataset_generator = DFGCFrameTestDataset(root_dir, label_dir, seq=False, sample=20)
    dataset = ds.GeneratorDataset(dataset_generator, ['img', 'path'], shuffle=False, python_multiprocessing=True)

    transform_list = Compose(build_transform(input_size=(384,384), train=False))
    dataset = dataset.map(operations=transform_list, input_columns=['img'])
    dataset = dataset.batch(batch_size=32, drop_remainder=False)

    num_batches = dataset.get_dataset_size()
    print(f'test set size: {num_batches}, with batch size {32}')

    # create model
    network = create_model(
        model_name='convnext_tiny',
        num_classes=1,
        in_channels=3,
        drop_rate=None,
        drop_path_rate=None,
        pretrained=False,
        checkpoint_path=r'/hd2/sunxianyun/convert/model1_from_torch_from_ms.ckpt',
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
    
    view_pred_result(image_path_list, pred_list, label_dir, root_dir, output_path='./pred/', phase='3')
    


if __name__=='__main__':
    ms.set_seed(42)
    ms.set_context(mode=ms.GRAPH_MODE, device_target='GPU')
    predict()