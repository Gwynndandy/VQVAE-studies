import os
import sys
import re
import pathlib
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
import numpy as np
import copy
import scripts.src.data_handling as data
from numpy.fft import rfft,irfft,fftfreq
import torch

from pylatex import (
    Alignat,
    Axis,
    Document,
    Figure,
    Math,
    Matrix,
    Plot,
    Section,
    Subsection,
    Tabular,
    TikZ,
    SubFigure,
    NoEscape
)
from pylatex.utils import italic 
import scripts.src.autoencoders as ac
import scripts.src.cnns as cnn
import scripts.src.training as trn
import scripts.src.data_handling as data
import argparse

def add_current_plot(path,name,caption):
    name = name.replace(" ", "_")
    name = name.replace(".", ",")
    image_filename = os.path.join(path,"images",f"{name}.png")
    print(image_filename)
    plt.savefig(image_filename)
    with doc.create(Figure(position="h!")) as plot:
        plot.add_image(image_filename, width="120px")
        plot.add_caption(caption)
    plt.clf()

if __name__ == "__main__":
    geometry_options = {"tmargin": "5cm", "lmargin": "5cm"}
    doc = Document(geometry_options=geometry_options)

    try:
        os.chdir(sys.argv[1])
    except FileNotFoundError:
        print("File Path Not Found, Check Path")

    geometry_options = {"tmargin": "5cm", "lmargin": "5cm"}
    doc = Document(geometry_options=geometry_options)

    path = pathlib.Path().resolve()
    os.makedirs(os.path.dirname(f"{path}/images/"), exist_ok=True)
    os.chdir(path)
    vq_config = ac.read_yaml_vqvae(r"/home/kanderso/VQVAE-studies/scripts/yamls/0128.yaml")
    model,opt,sched,history = ac.get_vqvae(vq_config)
    train_loader,val_loader,test_loader = data.make_np_ds(vq_config,"AE")
    
    with doc.create(Section("Plots of Data:")):
        i=0
        num_plots=6
        fig, ax = plt.subplots(num_plots, figsize=(10, 10))
        for batch in train_loader:
            x = batch["x"][i][0]
            y = batch["y"][i][0]
            ax[i].plot(x, label=f"noise", alpha=0.3)
            ax[i].plot(y, label=f"target", alpha=0.5)
            i += 1
            if i>=num_plots:
                break
        [(axes.set_ylabel("output"),axes.set_xlabel("ticks"),axes.legend()) for axes in ax]
        plt.tight_layout()
        add_current_plot(path,f"outputs_base",f"Simple Plotting of Samples")
    with doc.create(Section("Model Ouput:")):
        j=0
        for batch in train_loader:
            x = batch["x"]
            print(len(x))
            with torch.no_grad():
                    y_hat, vq_loss, codes = model(x)
            i=0
            num_plots=6
            while i < num_plots:
                fig, ax = plt.subplots(num_plots, figsize=(10, 10))
                x_item = batch["x"][i][0]
                y_item = batch["y"][i][0]
                y_hat_item = y_hat[i][0]
                ax[i].plot(x_item, label=f"noise", alpha=0.3)
                ax[i].plot(y_item, label=f"target", alpha=0.5)
                ax[i].plot(y_hat_item, label=f"target", alpha=0.5)
                i += 1
            [(axes.set_ylabel("output"),axes.set_xlabel("ticks"),axes.legend()) for axes in ax]
            plt.tight_layout()
            add_current_plot(path,f"outputs_model_{i}_{j}",f"Simple Plotting of Model Output")
            j += 1
            if j > 6:
                break
    doc.generate_pdf("full", clean_tex=False)
