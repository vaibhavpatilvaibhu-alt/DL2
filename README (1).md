# Dataset
Download "Concrete Crack Images for Classification" (Özgenel, Mendeley Data):
https://data.mendeley.com/datasets/5y9wdsg2zt/2
Unzip so you have `dataset/raw/Positive` (cracks) and `dataset/raw/Negative` (no cracks), then run:
    python prepare_dataset.py
This builds `dataset/split/{train,val,test}/{no_crack,crack}`. Data is not committed to Git.
