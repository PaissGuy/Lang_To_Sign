## Lang2Sign - Text to Gloss
This folder contains the codes and models to load the pre-trained models from the [Lang2Sign](https://github.com/monkeyhippies/lang2sign) repository.

It loads the pre-trained models, takes an english text as an input and then give the Gloss as an output. (Text to Gloss)

### Run inference
1) Clone the repository:

```
! git clone https://github.com/monkeyhippies/lang2sign.git
```
2) Install dependencies:
```
%cd /content/lang2sign/
! pip install -e .
! pip uninstall -y tensorflow tensorflow-gpu tensorflow-cpu tensorflow-addons keras
! pip install keras==2.9.0
! sudo apt-get install -y python3.10 python3.10-distutils
! pip install tensorflow==2.13.1 tensorflow-addons==0.21.0
```
3) Download the pre-trained models and embeddings:
```
%cd /content/
! gdown https://drive.google.com/uc?id=1-4peAKJdw7QOqyK8S9B1wGV6dERIpe5G -O lang2gloss-transformer.tar.gz
! tar -xzf lang2gloss-transformer.tar.gz -C /content/

%cd /content/lang2sign
! make data pretrained-embeddings preprocess
```
4) Create and prepare the input text:
```
%cd /content/lang2sign

! echo "You are my friend." > infile.txt
! python3 scripts/tokenize_file.py --input-file infile.txt
```
5) Run the inference:
```
import numpy as np
np.dtypes = np.dtype # fix numpy
.
.
.
. 
```
6) The raw output is stored in `raw_gloss.txt`.
```
X- YOU X- MY UNK
```
