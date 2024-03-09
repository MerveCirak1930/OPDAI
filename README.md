# DFGC-VRA 1st solution reproduced with MindSpore

 This code is a MindSpore (v2.0 or later) implementation of the 1st-place solution of the DeepFake Game Competition on Visual Realism Assessment [(DFGC-VRA)](https://codalab.lisn.upsaclay.fr/competitions/10754) held with IJCB2023.

 

Dataset should contains extracted frames at the original size without cropping, and the bounding box for cropping is saved in the ```crop``` folder. Cropping will be processed when loading the dataset. I saved 1 frame for every 6 frames.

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

Some pretrained parameters and training settings and reproduced results can be found [here](https://drive.google.com/drive/folders/1aQGIZaFAYf-azJ7P6Gt4w20J11-50QaN?usp=sharing). 

results:
|leader board results| reproduced with pytorch | reproduced with MindSpore|
|:------:|:--------------:|:------:|
|0.8851| 0.8825 | 0.8578 |

the gap in the results may be caused by that I used a different way to process the training data.

For detailed information of the settings in the ```config``` files, please refer to the comments. You may need to changes the path to suit your environment change their values for better results.
