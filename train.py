import logging
import argparse
import os

# GPU 0 ı otomatik seçer
# os.environ["CUDA_VISIBLE_DEVICES"] ="1" 

import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
from mindspore.dataset.transforms import Compose

from mindcv.utils import set_logger

import swintransformerv2 as sv2
from configs import train_config, data_config
from datasets import DFGCFrameDataset, build_transform
from loss import LossList
from uilts.count import EvaluationCallback, EvaluationCorrelation, EarlyStopCallback
from uilts.lr_scheduler import MultiStepLRCallback, WarmupCosineSchedule

import pdb


logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('mindcv.train')


def train(args):

    set_logger(name=args.logger_name, output_dir=args.log_output, color=False)
    logger.info("test log, starting training scrip...")

    # create dataset
    dataset_generator = DFGCFrameDataset(args.root_dir, args.label_file, args.crop_file, crop_ratio=args.crop_ratio,
                                         sample=args.sample, extra_data=args.extra_data)
    dataset = ds.GeneratorDataset(dataset_generator, ['img', 'mos'], shuffle=True, python_multiprocessing=True)
    train_set, val_set = dataset.split([0.8, 0.2])

    train_transform = Compose(build_transform(input_size=args.image_size, aug=args.data_augmentation))
    val_transform = Compose(build_transform(input_size=args.image_size, aug=args.data_augmentation))
    train_set = train_set.map(operations=train_transform, input_columns=['img'])
    train_set = train_set.batch(batch_size=args.batch_size, drop_remainder=True)     # keep drop_remainder=True if using NormInNorm loss
    val_set = val_set.map(operations=val_transform, input_columns=['img'])
    val_set = val_set.batch(batch_size=args.batch_size, drop_remainder=True)   
    
    num_batches = train_set.get_dataset_size()
    logger.info('dataset loaded, train set size:%d, val set size:%d' % (train_set.get_dataset_size(), val_set.get_dataset_size()))

    #pdb.set_trace()

    # creat model
    network = sv2.SwinTransformerV2(in_channels=3, num_classes=1, window_size=16, embed_dim=192, depths=[2,2,18,2], 
                                    num_heads=[6, 12, 24, 48])
    if args.ckpt is not None:
        ckpt = ms.load_checkpoint(args.ckpt)
        _, _ = ms.load_param_into_net(network, ckpt)
    logger.info('model loaded...')

    

    # create loss
    loss = LossList(args.loss_list, args.loss_weight, args.batch_size)

    # create learning rate schedule
    if args.scheduler=='MultiStep':
        lr_scheduler = MultiStepLRCallback(milestones=args.mile_stone, gamma=args.gamma)
    elif args.scheduler=='WarmupCos':
        total_steps = num_batches*args.total_epoches
        if args.warmup_type=='epoch': warmup_step = num_batches*args.warmup
        else: warmup_step = args.warmup
        start_step = num_batches*args.start_epoch
        lr_scheduler = WarmupCosineSchedule(warmup_step, total_steps, args.lr, start_step=start_step)
    #pdb.set_trace()

    # create optimizer
    if args.opt=='Adam':
        opt = nn.Adam(params=network.trainable_params(), learning_rate=args.lr, 
                        weight_decay=args.weight_decay, beta1=args.betas[0], beta2=args.betas[1])
    elif args.opt=='AdamW':
        opt = nn.AdamWeightDecay(params=network.trainable_params(), learning_rate=args.lr,
                                weight_decay=args.weight_decay, beta1=args.betas[0], beta2=args.betas[1])        

    
    # train model
    model = ms.Model(network, loss_fn=loss, optimizer=opt, 
                     metrics={'MSE':ms.train.MSE(), 'corr':EvaluationCorrelation()}, 
                     amp_level="O2")

    # checkpoint settings
    ckpt_save_dir = args.save_path
    os.makedirs(ckpt_save_dir, exist_ok=True)
    ckpt_config = ms.CheckpointConfig(save_checkpoint_steps=int(num_batches*0.5), keep_checkpoint_max=20)
    ckpt_cb = ms.ModelCheckpoint(prefix='epoch_',
                            directory=ckpt_save_dir,
                            config=ckpt_config)

    # evaluation settings
    eval_cb = EvaluationCallback(model, val_set, os.path.join(args.save_path,'sota.ckpt'))

    # early stop settings, the training stops after certain steps 
    if args.earlystop_type=='epoch': earlystop_step = num_batches*args.earlystop
    else: earlystop_step = args.earlystop
    early_stop_cb = EarlyStopCallback(earlystop_step)

    # training
    model.train(args.total_epoches, train_set, 
                callbacks=[ms.LossMonitor(num_batches//5), ms.TimeMonitor(num_batches//5), 
                           lr_scheduler, eval_cb, ckpt_cb, early_stop_cb], 
                dataset_sink_mode=False)
    #model.eval(val_set, callbacks=[ms.LossMonitor(num_batches//5)], dataset_sink_mode=False)



if __name__=='__main__':
    ms.set_seed(42)
    ms.set_context(mode=ms.GRAPH_MODE, device_target="GPU", device_id=0)
    # ms.set_context(mode=ms.GRAPH_MODE, device_target='GPU')

    train_args = train_config.build_parser()
    data_args = data_config.build_parser()
    parser = argparse.ArgumentParser(parents=[train_args, data_args])
    args = parser.parse_args()

    train(args)


#     çalıştırma: 
#     python train.py \
#   --root_dir /mnt/data_storage/commons \
#   --label_file /home/merve/projelerim/OPDAI/DFGC2023-1st/label/train_set.csv \
#   --crop_file /home/merve/projelerim/OPDAI/DFGC2023-1st/label/train_crop_frame.csv \
#   --save_path ./outputs \
#   --batch_size 16 \
#   --total_epoches 20