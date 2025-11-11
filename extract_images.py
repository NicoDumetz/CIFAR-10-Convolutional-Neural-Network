import pickle
import os
import numpy as np
from PIL import Image

def unpickle(file): # load and open bianry contain 2 files, data and labels
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

data_dir = './data/cifar-10-batches-py'
output_dir = './cifar10_images'
os.makedirs(output_dir, exist_ok=True)

# labels of CIFAR-10
label_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Read each batch
for batch_id in range(1, 6):
    batch = unpickle(os.path.join(data_dir, f'data_batch_{batch_id}'))
    images = batch[b'data']
    labels = batch[b'labels']

    for i, img_flat in enumerate(images): # Image reconstruction and preservation
        img = img_flat.reshape(3, 32, 32).transpose(1, 2, 0) # puts the 3072 values into 3 colour channels (R, G, B) of size 32×32.
        label = label_names[labels[i]]
        label_dir = os.path.join(output_dir, label)
        os.makedirs(label_dir, exist_ok=True)
        img_path = os.path.join(label_dir, f'{batch_id}_{i}.png')
        Image.fromarray(img).save(img_path) # save images on folder according to classes

print('Extraction complete! The images are located in ./cifar10_images/')
