
import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

import tensorflow as tf
from tensorflow.keras.applications import Xception,ResNet50, DenseNet201,MobileNet, EfficientNetB0, ResNet101
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Input, Conv2D, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.layers import Activation, MaxPooling2D, Add, AveragePooling2D, Flatten,Dense
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from tensorflow.keras.layers import Layer,Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Flatten
from tensorflow.keras.layers import Dense, Dropout, Activation, BatchNormalization, SeparableConv2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


SEED = 10
IMG_SIZE = 256, 256
BATCH_SIZE = 64
