import torch
import sys
from torch import nn
import numpy as np
from tqdm import tqdm
from CNNTransformer import CNNTransformer
from torch.utils.data import Dataset, DataLoader

from depends import preprocess_genome
from depends import extract_nn_training_features
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from depends import plot_confusion_matrix
from sklearn.model_selection import train_test_split


class Sequence(Dataset):
        def __init__(self, train=True): # 读取加载数据
            if train:
                self._x=torch.tensor(np.array(X_train).astype(np.float32))
                self._y=torch.tensor(np.array(y_train).astype(np.float32))
                self._len=len(y_train)
            else:
                self._x=torch.tensor(np.array(X_test).astype(np.float32))
                self._y=torch.tensor(np.array(y_test).astype(np.float32))
                self._len=len(y_test)
            
        def __getitem__(self,item):
            return self._x[item],self._y[item]
        
        def __len__(self):# 返回整个数据的长度 
            return self._len



infile = './input/train.txt'
SEED   = 8    # set to number (for reproducibility) or None

# 从数据库中获取训练数据
print('========> start to fetch data from Entrez Database')
CDS, NCS = preprocess_genome(filename = infile, \
                                   n_genomes = 1, \
                                   e = 0.05, \
                                   tol = 0.9, \
                                   random_state=SEED, \
                                   email = 'vignesh.ravindranath@gmail.com')




Data = CDS + NCS

NN_features, NN_y = extract_nn_training_features(Data)

nn_input = np.stack(NN_features)
nn_y = np.stack(NN_y)

X_train, X_test, y_train, y_test = train_test_split(nn_input, nn_y, test_size=0.2, random_state=SEED)


train_set = Sequence(train=True)
test_set = Sequence(train=False)

batch_size = 32

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_set, batch_size=batch_size)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNNTransformer().to(device)

model.load_state_dict(torch.load('outputs/best.pt'))

loss_fn = nn.CrossEntropyLoss().to(device)
print(model)


correct = 0
acc = 0.0
y_true = np.empty(shape=(0,))
y_pred = np.empty(shape=(0,))

test_loss = 0.0
with torch.no_grad():
    test_bar = tqdm(test_loader, file=sys.stdout)
    for _, (test_data, test_label) in enumerate(test_bar):
        test_data = test_data.float().to(device)
        test_label = test_label.to(device)
        output = model(test_data)
        output = output.squeeze()
        test_loss += loss_fn(output, test_label)
        pred = torch.tensor([1 if num.item() >= 0.5 else 0 for num in output]).to(device)
        y_true = np.append(y_true, test_label.cpu().numpy())
        y_pred = np.append(y_pred, pred.cpu())
        correct += pred.eq(test_label).sum().item()

    acc = correct/len(test_loader.dataset)
    avg_loss = test_loss/len(test_data)
    print('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(avg_loss, correct, len(test_loader.dataset), 100.0*acc))


# make predictions + convert predictions to 1 or 0 (cutoff = 0.5)
accuracy = accuracy_score(y_true, y_pred)
print("accuracy:" + str(accuracy))
# plot confusion matrix
cm = confusion_matrix(y_true=y_true, y_pred=y_pred)
plot_confusion_matrix(cm=cm, figname='eval_fig.png', classes=['ncs','cds'], normalize=False)

print(classification_report(y_true, y_pred))

