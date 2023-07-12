import numpy as np

from mindspore import Tensor
import mindcv as cv
from mindspore.train.serialization import load_checkpoint
from mindcv.models.helpers import load_pretrained

'''
defult weight:
"/home/sunxianyun/.mindspore/models/convnext_tiny-ae5ff8d7.ckpt"
'''


net = cv.create_model('convnext_tiny', pretrained=True, num_classes=1)

ckpt_path = "/home/sunxianyun/.mindspore/models/convnext_tiny-ae5ff8d7.ckpt"
#para = load_checkpoint(ckpt_path)

#print(para.keys())
'''
#pr = Tensor(np.random.randn(96,3,4,4).astype(np.float32))
p_list = net.get_parameters()
for p in p_list:
    if 'adam_v.'+str(p.name) in para.keys():
        try:
            p.set_data(para['adam_v.'+str(p.name)])
        except:
            p.init_data()
            print(p.name, p.is_init)
'''