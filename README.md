# DFGC-VRA 1st solution reproduced with MindSpore

 This code is a MindSpore (v2.0 or later) implementation of the 1st-place solution of the DeepFake Game Competition on Visual Realism Assessment [(DFGC-VRA)](https://codalab.lisn.upsaclay.fr/competitions/10754) held with IJCB2023.

 
**Note:** I rewrote most of the code to include the implementation of the 1st solution and adopted a new way to arrange the dataset. Please redownload this project if you are using older versions.
Dataset now contains extracted frames at the original size without cropping, and the bounding box for cropping is saved in the ```crop``` folder. Cropping will be processed when loading the dataset. I saved 1 frame for every 6 frames.

Some pretrained parameters and training settings and reproduced results can be found [here](https://drive.google.com/drive/folders/1aQGIZaFAYf-azJ7P6Gt4w20J11-50QaN?usp=sharing). More will be added.

For detailed information of the settings in the ```config``` files, please refer to the comments. You may need to changes the path to suit your environment change their values for better results.
