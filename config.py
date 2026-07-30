import time
import io
import os
import shutil
import torch
import random as rd
import numpy as np
import pandas as pd
from pathlib import Path
import nevergrad as ng

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from scipy.linalg import expm
from scipy.optimize import least_squares
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

from dataclasses import dataclass

np.set_printoptions(precision=3, suppress=True, linewidth=100)
torch.set_printoptions(precision=3, sci_mode=True, linewidth=1000)


def get_torch_device_and_dtype():
	"""
	if torch.cuda.is_available():
		return torch.device("cuda"), torch.float64
	if torch.backends.mps.is_available():
		return torch.device("mps"), torch.float32
	"""
	return torch.device("cpu"), torch.float64


DEVICE, DTYPE = get_torch_device_and_dtype()

#Для ошибок, связанных с нулём
DELTA = 1e-5
