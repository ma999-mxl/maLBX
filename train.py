import torch
import sys
from torch import nn
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from modules.transformer import TransformerBlock
from matplotlib import  pyplot as plt
from torch import optim
import numpy as np

from sklearn.metrics import confusion_matrix
from depends import preprocess_genome
from depends import extract_nn_training_features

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



infile = '/home/sun/ma/gene/input/train.txt'
SEED   = 8    # set to number (for reproducibility) or None

# 从数据库中获取训练数据
print('========> start to fetch data from /home/sun/ma/gene/input/tmp.fna')
CDS, NCS = preprocess_genome(filename = infile, \
                                   n_genomes = 2, \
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

# 定义CNNTransformer网络结构
class CNNTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(4, 64, kernel_size=3, padding=1)
        self.maxpool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 200, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool1d(kernel_size=2)
        self.drop1 = nn.Dropout(p=0.2)
        self.faltten1 = nn.Flatten()
        self.fc1 = nn.Linear(35000, 4096)
        self.trans = TransformerBlock(32, 32, 8, 1)
        self.faltten2 = nn.Flatten()
        self.fc2 = nn.Linear(4096, 128)
        self.drop2 = nn.Dropout(p=0.2)
        self.fc3 = nn.Linear(128, 1)
        self.act = nn.Sigmoid()


    def forward(self, x):
        b, l, c = x.shape
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.drop1(x)
        x = self.faltten1(x)
        x = self.fc1(x)
        x = x.reshape(b, -1, 128)
        x = self.trans(x)
        x = self.faltten2(x)
        x = self.fc2(x)
        x = self.drop2(x)
        x = self.fc3(x)
        x = self.act(x)
        x = x.squeeze()
        return x


# 模型训练超参数..。

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNNTransformer().to(device)

epochs = 60
lr = 0.001
wd = 0.00003
# optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
optimizer = optim.SGD(model.parameters(), lr=lr)
loss_fn = nn.CrossEntropyLoss().to(device)
print(model)

metric = {'acc' : [], 
          'train_loss': [], 
          'val_loss':[]}

# 开始训练
for epoch in range(epochs):
    model.train()
    best_acc = 0.0
    runing_loss=0.0
    train_bar = tqdm(train_loader, file=sys.stdout)
    for _, (data, label) in enumerate(train_bar):
        data= data.float().to(device)
        label = label.to(device)
        out = model(data)
        loss = loss_fn(out, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        runing_loss += loss.item()

        train_bar.desc="train epoch[{}/{}] loss:{:.3f} avg_loss:{:.2f}".format(epoch+1, epochs, loss.item(), runing_loss/len(train_loader.dataset))

    metric['train_loss'].append((runing_loss/len(train_loader.dataset)))
   # 评估阶段
best_acc = 0.0
metric = {
    'acc': [], 
    'train_loss': [], 
    'val_loss': [],
    'sensitivity': [],
    'specificity': []
}

with open('PRE.txt', 'w') as f_txt:
    for epoch in range(epochs):
        model.train()
        runing_loss = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout)

        for _, (data, label) in enumerate(train_bar):
            data = data.float().to(device)
            label = label.to(device)
            out = model(data)
            loss = loss_fn(out, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            runing_loss += loss.item()

            train_bar.desc = f"train epoch[{epoch+1}/{epochs}] loss:{loss.item():.3f} avg_loss:{runing_loss/len(train_loader.dataset):.2f}"

        metric['train_loss'].append(runing_loss / len(train_loader.dataset))

        # ====== 验证阶段 ======
        model.eval()
        correct = 0
        test_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for _, (test_data, test_label) in enumerate(test_loader):
                test_data = test_data.float().to(device)
                test_label = test_label.to(device)
                output = model(test_data)
                test_loss += loss_fn(output, test_label)

                pred = torch.tensor([1 if num.item() >= 0.5 else 0 for num in output]).to(device)
                correct += pred.eq(test_label).sum().item()

                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(test_label.cpu().numpy())

        acc = correct / len(test_loader.dataset)
        cm = confusion_matrix(all_labels, all_preds)
        TN, FP, FN, TP = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
        avg_loss = test_loss.item() / len(test_loader.dataset)

        # 保存每轮指标
        metric['acc'].append(acc)
        metric['val_loss'].append(avg_loss)
        metric['sensitivity'].append(sensitivity)
        metric['specificity'].append(specificity)

        # 输出与保存
        print(f"Epoch [{epoch+1}/{epochs}] Accuracy: {acc:.4f}, Sensitivity: {sensitivity:.4f}, Specificity: {specificity:.4f}")
        f_txt.write(f"Epoch {epoch+1}: Accuracy={acc:.4f}, Sensitivity={sensitivity:.4f}, Specificity={specificity:.4f}\n")

        # 模型保存
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'outputs/best.pt')
        torch.save(model.state_dict(), 'outputs/last.pt')