### Datasets
**Synthetic Data**\
We use the synthetic dataset (~3000 motorbike images) provided by LFE.
You can download here:[Google Drive](https://drive.google.com/file/d/1FdL1McLwf8ULVltrSiT06nwv5_UGnOcA/view?usp=sharing)

**Real-world Data**\
We use the real-world data provided by FK and NLOST.
You can download here:[Google Drive](https://drive.google.com/file/d/1hRwxwW0BmkjkG_p0WL0A4JkKpPhpZQo_/view?usp=sharing)

### Install Dependencies
pip install -r requirements.txt
cd kernels/selective_scan && pip install .

### Experiment
We first train the network on **Synthetic Data**, and then directly test on **Real-world Data**

#### Training
Modify the data path and then run `bash train.sh`

#### Testing
1, [Synthetic] Modify the data path and then run `python validate_syn.py`\
2, [Real-world] Modify the data path and then run `python validate_fk.py` and `python validate_cvpr2023.py`



