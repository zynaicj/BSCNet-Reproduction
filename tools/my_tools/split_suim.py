import os
import random





IMG_DIR = 'data/SUIM/JPEGImages'

SAVE_DIR = 'data/SUIM/splits'

TRAIN_RATIO = 0.8

SEED = 42





os.makedirs(SAVE_DIR, exist_ok=True)





img_list = []

for file in os.listdir(IMG_DIR):

    if file.endswith('.jpg'):

        name = os.path.splitext(file)[0]

        img_list.append(name)





random.seed(SEED)

random.shuffle(img_list)





train_num = int(len(img_list) * TRAIN_RATIO)

train_list = img_list[:train_num]

val_list = img_list[train_num:]





train_path = os.path.join(SAVE_DIR, 'train.txt')

val_path = os.path.join(SAVE_DIR, 'val.txt')

with open(train_path, 'w') as f:

    for item in train_list:

        f.write(item + '\n')

with open(val_path, 'w') as f:

    for item in val_list:

        f.write(item + '\n')

print('=================================')
print(f'Total: {len(img_list)}')
print(f'Train: {len(train_list)}')
print(f'Val: {len(val_list)}')
print('=================================')

print('SUIM split done!')