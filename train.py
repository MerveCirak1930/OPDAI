import logging
import os
import argparse

import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore.dataset.transforms import Compose

from mindcv.models import create_model
from mindcv.utils import (
    AllReduceSum,
    StateMonitor,
    create_trainer,
    get_metrics,
    require_customized_train_step,
    set_logger,
    set_seed,
)

from datasets import DFGCFrameDataset, build_transform
from loss import L1RankLoss
from uilts.count import EvaluationCallback, EvaluationCorrelation, EarlyStopCallback
from uilts.lr_scheduler import MultiStepLRCallback

logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('mindcv.train')


def train(args):

    set_logger(name="mindcv_test", output_dir=args.out_dir, color=False)
    logger.info("test log, starting training scrip...")

    # create dataset
    root_dir = args.root_dir
    label_dir = os.path.join(root_dir, 'label', 'train_set.csv')
    extra_data = os.path.join(root_dir, 'label', 'train_set_plus_img1.csv')
    #extra_data = None

    dataset_generator = DFGCFrameDataset(root_dir, label_dir, seq=False, sample=30, extra_data=extra_data)
    dataset = ds.GeneratorDataset(dataset_generator, ['img', 'mos'], shuffle=True, python_multiprocessing=True)
    train_set, val_set = dataset.split([0.8, 0.2])

    train_transform = Compose(build_transform(input_size=(384,384), train=True))
    val_transform = Compose(build_transform(input_size=(384,384), train=False))
    train_set = train_set.map(operations=train_transform, input_columns=['img'])
    train_set = train_set.batch(batch_size=args.batch_size, drop_remainder=True)
    val_set = val_set.map(operations=val_transform, input_columns=['img'])
    val_set = val_set.batch(batch_size=args.batch_size, drop_remainder=True)
    
    
    num_batches = train_set.get_dataset_size()
    logger.info('dataset loaded, train set size:%d, val set size:%d' % (train_set.get_dataset_size(), val_set.get_dataset_size()))

    # create model
    network = create_model(
        model_name='convnext_tiny',
        num_classes=1,
        in_channels=3,
        drop_rate=None,
        drop_path_rate=None,
        #pretrained=True,
        checkpoint_path=args.ckpt_url,
        ema=False,
    )

    logger.info('model loaded, checkpoint: %s' % args.ckpt_url)

    # create loss
    loss = L1RankLoss(l1_w=1.0, rank_w=1.0, use_plcc=0.5)

    # create learning rate schedule
    lr = 1e-4
    lr_scheduler = MultiStepLRCallback(milestones=[3,6,9,12], gamma=0.3)

    # create optimizer
    opt = nn.Adam(params=network.trainable_params(), learning_rate=lr, 
                  weight_decay=5e-4, beta1=0.9, beta2=0.99)
    #opt = create_optimizer(network.trainable_params(), opt='adam', lr=lr_scheduler)

    model = ms.Model(network, loss_fn=loss, optimizer=opt, 
                     metrics={'MSE':ms.train.MSE(), 'corr':EvaluationCorrelation()}, 
                     amp_level="O0")

    # checkpoint settings
    ckpt_save_dir = args.out_dir
    ckpt_config = ms.CheckpointConfig(save_checkpoint_steps=num_batches*args.save_per_epoch)
    ckpt_cb = ms.ModelCheckpoint(prefix='model1_384',
                            directory=ckpt_save_dir,
                            config=ckpt_config)

    # evaluation settings
    eval_cb = EvaluationCallback(model, val_set)

    # early stop settings, the training stops after certain steps 
    early_stop_cb = EarlyStopCallback(-1)

    # training
    model.train(args.epoch_size, train_set, 
                callbacks=[ms.LossMonitor(num_batches//5), ms.TimeMonitor(num_batches//5), 
                           lr_scheduler, eval_cb, ckpt_cb, early_stop_cb], 
                dataset_sink_mode=False)
    #model.eval(val_set, callbacks=[ms.LossMonitor(num_batches//5)], dataset_sink_mode=False)



if __name__=='__main__':
    ms.set_seed(42)
    ms.set_context(mode=ms.GRAPH_MODE, device_target='GPU')

    parser = argparse.ArgumentParser(description='DFGC training')
    parser.add_argument('--root_dir', default="/dataset/data" ,help='path to train dataset')
    parser.add_argument('--out_dir', default="/result" ,help='path to output trained models')
    parser.add_argument('--epoch_size', type=int, default=18, help='how much epoch to train')
    parser.add_argument('--batch_size', type=int, default=32, help='how much batch_size in epoch')
    parser.add_argument('--save_per_epoch', type=int, default=1 ,help='save ckpt every x epochs')

    parser.add_argument('--ckpt_url', default="", help='pretrain model path')
    args = parser.parse_args()

    train(args)