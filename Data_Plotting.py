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

    path = r"/home/maniacalm/bin/VQVAE_studies/post_processing/BasicDataLook"
    os.chdir(path)
    x_train_data_path = r"/home/maniacalm/bin/VQVAE_studies/C:\Users\vanth\Desktop\Workspace\AUTOENCODER\processed_data_LATEST\x_train_U.npy"
    y_train_data_path = r"/home/maniacalm/bin/VQVAE_studies/C:\Users\vanth\Desktop\Workspace\AUTOENCODER\processed_data_LATEST\y_train_AE_U.npy"
    x_test_data_path = r"/home/maniacalm/bin/VQVAE_studies/C:\Users\vanth\Desktop\Workspace\AUTOENCODER\processed_data_LATEST\x_test_U.npy"
    y_test_data_path = r"/home/maniacalm/bin/VQVAE_studies/C:\Users\vanth\Desktop\Workspace\AUTOENCODER\processed_data_LATEST\y_test_AE_U.npy"
    train_loader,val_loader,test_loader = data.npy_ds(x_train_data_path,y_train_data_path,x_test_data_path,y_test_data_path,batch_size=10)
    
    with doc.create(Section("Data Analysis Plots:")):
        with doc.create(Subsection(f"Data From Dataset")):
            i=0
            num_plots=6
            fig, ax = plt.subplots(num_plots, figsize=(10, 10))
            for batch in train_loader:
                x = batch["x"][i][0]
                y = batch["y"][i][0]
                ax[i].plot(y, label=f"target", alpha=0.5)
                ax[i].plot(x, label=f"noise", alpha=0.3)
                i += 1
                if i>=num_plots:
                    break
            [(axes.set_ylabel("output"),axes.set_xlabel("ticks"),axes.legend()) for axes in ax]
            plt.tight_layout()
            add_current_plot(path,f"outputs_base",f"Simple Plotting of Samples")
        with doc.create(Subsection(f"Fourier Plots")):
            i=0
            num_plots=6
            fig, ax = plt.subplots(num_plots, figsize=(10, 10))
            for batch in train_loader:
                x = batch["x"][i][0]
                fft_x = rfft(x)[0:100]
                N=len(x)
                freq_x = fftfreq(N, 1 / 44100)[0:100]
                ax[i].plot(freq_x,fft_x, label=f"noise", alpha=0.3)
                y = batch["y"][i][0]
                fft_y = rfft(y)[0:100]
                N=len(y)
                freq_y = fftfreq(N, 1 / 44100)[0:100]
                ax[i].plot(freq_y,fft_y, label=f"signal", alpha=0.3)
                i += 1
                if i>=num_plots:
                    break
            [(axes.set_ylabel("output"),axes.set_xlabel("Frequency"),axes.legend()) for axes in ax]
            plt.tight_layout()
            add_current_plot(path,f"outputs_fourier",f"FFT Frequencies Plots")
        with doc.create(Subsection(f"Basic Recon Attempt")):
            i=0
            num_plots=6
            fig, ax = plt.subplots(num_plots, figsize=(10, 10))
            for batch in train_loader:
                x = batch["x"][i][0]
                y = batch["y"][i][0]
                ax[i].plot(y, label=f"target", alpha=0.5)
                ax[i].plot(x, label=f"noise", alpha=0.3)
                coeff = rfft(x)
                N = int(len(coeff)*0.02)
                coeff[N:] = 0
                reconstruction = irfft(coeff)
                ax[i].plot(reconstruction, label=f"recon", alpha=0.3)
                i += 1
                if i>=num_plots:
                    break
            [(axes.set_ylabel("output"),axes.set_xlabel("ticks"),axes.legend()) for axes in ax]
            plt.tight_layout()
            add_current_plot(path,f"outputs_recon",f"Simple FFT Reconstruction")
        # with doc.create(Subsection(f"Data From Simulation")):
        # with doc.create(Subsection(f"Dataset Fourier Analysis")):


    doc.generate_pdf("full", clean_tex=False)