import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "1"):
        return True
    elif v.lower() in ("no", "false", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


# fmt: off
def build_parser():
    parser = argparse.ArgumentParser(description='Training Config', add_help=False)

    ### env
    parser.add_argument('--logger_name', type=str, default='mindcv_test')
    parser.add_argument('--log_output', type=str, default='./')

    ### data
    parser.add_argument('--root_dir', type=str, default='path to your data')
    parser.add_argument('--label_dir', type=str, default='./label/')
    parser.add_argument('--test_phase', type=str, default='3', choices=['1', '2', '3'])

    parser.add_argument('--crop_file', type=str, default='./crop/')
    parser.add_argument('--crop_type', type=str, default='frame', choices=['frame', 'video'])
    parser.add_argument('--crop_ratio', type=float, default=1.3)
    
    parser.add_argument('--image_size', default=(256, 256))
    parser.add_argument('--sample', type=int, default=10, help='# frames sampled from each video')
    parser.add_argument('--augmentation', type=str, default='group1_test', choices=['group1_test', 'test'])
    
    
    # test
    parser.add_argument('--batch_size', type=int, default=128)

    # load model
    parser.add_argument('--ckpt', type=str, default='./weights/swinv2_pytorch.pth')

    # save results
    parser.add_argument('--output_path', type=str, default='./pred/1st')
    

    #args = parser.parse_args()
    return parser