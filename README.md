# DFGC-VRA 1st-place solution reimplemention with MindSpore

 This code is a MindSpore (v2.0 or later) reimplementation of the 1st-place solution of the DeepFake Game Competition on Visual Realism Assessment [(DFGC-VRA)](https://codalab.lisn.upsaclay.fr/competitions/10754) held with IJCB2023. The model is a Swin-Transformer pretrained on the DFDC deepfake detection dataset and then finetuned on the competition dataset. The used loss is a combination of Norm-in-norm loss and KL divergence loss. More details about training this model can be found in the competition summary [paper](https://ieeexplore.ieee.org/document/10448757) and in our code.

 

Dataset should contains extracted frames at the original size without cropping, and the bounding box for cropping is saved in the ```crop``` folder. Cropping will be processed when loading the dataset. I saved 1 frame in every 6 frames. The DFGC-VRA dataset can be requested [here](https://github.com/NiCE-X/DFGC-2022), and the labels and protocols can be downloaded [here](https://github.com/bomb2peng/DFGC-VRA-benckmark/blob/main/label.zip).

Dataset structure:
```
- root dir
--- C1_frame
----- 1-1-3-submit-00000
------- 000.png
------- 006.png
-------  ...
-----  ...
--- C2_frame
--- C3_frame
```

Some pretrained weights, training settings and reproduced results can be found [here](https://drive.google.com/drive/folders/1aQGIZaFAYf-azJ7P6Gt4w20J11-50QaN?usp=sharing). 

results:
|leader board results| our reimplementation result|
|:------:|:------:|
|0.8851| 0.8578 |

the gap in the reproduced results may be caused by using a different way to process the training data.

For detailed information of the settings in the ```config``` files, please refer to the comments in the code. You may need to changes the path to suit your own environment.

If you find our work useful or inspiring, please cite as:
@INPROCEEDINGS{10448757,  
  author={Peng, Bo and Sun, Xianyun and Wang, Caiyong and Wang, Wei and Dong, Jing and Sun, Zhenan and Zhang, Rongyu and Cong, Heng and Fu, Lingzhi and Wang, Hao and Zhang, Yusheng and Zhang, Hanyuan and Zhang, Xin and Liu, Boyuan and Ling, Hefei and Dragar, Luka and Batagelj, Borut and Peer, Peter and Štruc, Vitomir and Zhou, Xinghui and Liu, Kunlin and Feng, Weitao and Zhang, Weiming and Wang, Haitao and Diao, Wenxiu},  
  booktitle={2023 IEEE International Joint Conference on Biometrics (IJCB)},    
  title={DFGC-VRA: DeepFake Game Competition on Visual Realism Assessment},    
  year={2023},   
  }