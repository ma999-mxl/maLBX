import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertPreTrainedModel, BertForSequenceClassification
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import os
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import TrainerCallback
import pandas as pd
import csv
from transformers import BertForMaskedLM, BertTokenizer, pipeline, BertForSequenceClassification
from transformers import BertTokenizer, EarlyStoppingCallback
from transformers import TrainingArguments, Trainer
import datasets
from sklearn.model_selection import train_test_split
import Getmetrics
import getDataset
from transformers import BertModel, BertPreTrainedModel, BertForSequenceClassification
import numpy as np
import torch.nn.functional as F
from transformers import BertTokenizer
from transformers import BertConfig
import pandas as pd
from transformers import BertTokenizer
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, accuracy_score
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.feature_extraction.text import CountVectorizer
import os
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import TrainerCallback
import pandas as pd
import csv
from transformers import BertForMaskedLM, BertTokenizer, pipeline, BertForSequenceClassification
from transformers import BertTokenizer, EarlyStoppingCallback
from transformers import TrainingArguments, Trainer
import datasets
from sklearn.model_selection import train_test_split
import Getmetrics
import getDataset
from transformers import BertModel, BertPreTrainedModel, BertForSequenceClassification
import torch.nn as nn
import torch
import torch.nn.functional as F
from transformers import BertTokenizer
from transformers import BertConfig
from transformers import TrainerCallback
from tqdm import tqdm
import os
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import TrainerCallback
import pandas as pd
import csv
from transformers import BertForMaskedLM, BertTokenizer, pipeline, BertForSequenceClassification
from transformers import BertTokenizer, EarlyStoppingCallback
from transformers import TrainingArguments, Trainer
import datasets
from sklearn.model_selection import train_test_split
import Getmetrics
import getDataset
from transformers import BertModel, BertPreTrainedModel, BertForSequenceClassification
import torch.nn as nn
import torch
import torch.nn.functional as F
from transformers import BertTokenizer
from transformers import BertConfig
from transformers import TrainerCallback
from tqdm import tqdm
from transformers import TrainingArguments, Trainer
import numpy as np
from evaluate import load
from sklearn.metrics import confusion_matrix  # 导入 confusion_matrix
from evaluate import load
from sklearn.metrics import f1_score, matthews_corrcoef
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertPreTrainedModel, BertTokenizer, BertConfig
from transformers import TrainingArguments, Trainer, EarlyStoppingCallback
from evaluate import load
import numpy as np
from datasets import load_dataset
import pandas as pd
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import matplotlib.pyplot as plt
class CustomBertBiLSTMModel(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = 2
        self.hidden_size = config.hidden_size
        self.bert = BertModel(config)
        
        # CNN 层
        self.conv1 = nn.Conv1d(in_channels=self.hidden_size, out_channels=256, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=256, out_channels=128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=3, padding=1)
        
        # BiLSTM 层
        self.lstm = nn.LSTM(input_size=self.hidden_size, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True)
        
        # 计算卷积和LSTM后的输出尺寸
        self.cnn_output_size = 64  # CNN最后一层的输出大小
        self.lstm_output_size = 128 * 2  # BiLSTM的双向输出（hidden_size * 2）
        self.fc_input_size = self.cnn_output_size + self.lstm_output_size  # 拼接后的输入大小

        # 多层感知器（MLP）
        self.fc1 = nn.Linear(self.fc_input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, self.num_labels)
        
        # Dropout和批归一化
        self.dropout = nn.Dropout(0.5)
        self.batch_norm = nn.BatchNorm1d(320)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        # BERT的输出
        outputs = self.bert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        sequence_output = outputs[0]  # shape: (batch_size, seq_len, hidden_size)

        # CNN层
        cnn_output = sequence_output.transpose(1, 2)  # 转置为 (batch_size, hidden_size, seq_len)
        cnn_output = F.relu(self.conv1(cnn_output))
        cnn_output = F.relu(self.conv2(cnn_output))
        cnn_output = F.relu(self.conv3(cnn_output))
        cnn_output = cnn_output.mean(dim=2)  # 池化操作，取每个通道的平均

        # BiLSTM层
        lstm_output, _ = self.lstm(sequence_output)  # (batch_size, seq_len, hidden_size*2)
        lstm_output = lstm_output[:, -1, :]  # 取最后一个时间步的输出作为特征

        # 连接CNN和LSTM的输出
        combined_output = torch.cat((cnn_output, lstm_output), dim=1)
        combined_output = self.batch_norm(combined_output)

        # 多层感知器（MLP）
        x = F.relu(self.fc1(combined_output))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(x.view(-1, self.num_labels), labels.view(-1))
        
        return (loss, x)

# 训练参数设置
modelpath = '/home/sun/ma/ACP-DRL-main/model_main'
tokenizer = BertTokenizer.from_pretrained(modelpath, do_lower_case=False)
config = BertConfig.from_pretrained(modelpath)
config.max_position_embeddings = 2048  # 将 max_position_embeddings 设置为 2048
model = CustomBertBiLSTMModel(config)

print('Bert CNN BiLSTM Model has been loaded.')

dataset = datasets.load_dataset("csv", cache_dir='/home/sun/ma/ACP-DRL-main/cache', data_files="/home/sun/ma/ACP-DRL-main/cache/ACP20AltTrain.csv")
dataset = dataset.shuffle(seed=702)

# 分词序列
tokenized_dataset = dataset.map(lambda x: tokenizer(
    ' '.join(x["sequence"]), max_length=512,
    padding="max_length", truncation=True))

train_dataset = tokenized_dataset['train']
test_dataset = getDataset.getDataset(modelpath=modelpath, tkpath=modelpath,
                                     datapath="/home/sun/ma/ACP-DRL-main/cache/ACP20AltTest.csv", max_len=512)

# 设置训练参数
outPutDir = '/home/sun/ma/ACP-DRL-main/output' + os.getenv("CUDA_VISIBLE_DEVICES", "")
training_args = TrainingArguments(
    output_dir=outPutDir,
    num_train_epochs=20,
    per_device_train_batch_size=4,
    warmup_ratio=0.1,
    weight_decay=0.01,
    learning_rate=2e-5,
    logging_dir=outPutDir + os.sep + 'logs',
    logging_steps=50,
    save_strategy='epoch',
    save_total_limit=3,
    seed=1020,
    remove_unused_columns=True,
    lr_scheduler_type="cosine_with_restarts",
    optim='adafactor',
    dataloader_drop_last=False,
)

# 评估指标
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = torch.argmax(torch.tensor(logits), dim=-1).numpy()
    labels = np.array(labels)

    accuracy = (predictions == labels).sum() / len(labels)

    true_positive = ((predictions == 1) & (labels == 1)).sum()
    true_negative = ((predictions == 0) & (labels == 0)).sum()
    false_positive = ((predictions == 1) & (labels == 0)).sum()
    false_negative = ((predictions == 0) & (labels == 1)).sum()

    sensitivity = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
    specificity = true_negative / (true_negative + false_positive) if (true_negative + false_positive) > 0 else 0
    f1 = f1_score(labels, predictions)
    mcc = matthews_corrcoef(labels, predictions)

    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'f1_score': f1,
        'mcc': mcc
    }

# 保存每轮评估结果的回调函数
class SaveMetricsCallback(TrainerCallback):
    def __init__(self):
        self.metrics_history = []

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        self.metrics_history.append({
            'epoch': state.epoch,
            'eval_accuracy': metrics.get("eval_accuracy", "N/A"),
            'eval_sensitivity': metrics.get("eval_sensitivity", "N/A"),
            'eval_specificity': metrics.get("eval_specificity", "N/A"),
            'eval_f1_score': metrics.get("eval_f1_score", "N/A"),
            'eval_mcc': metrics.get("eval_mcc", "N/A"),
        })
        
        # 每个评估后保存到 CSV 文件
        metrics_df = pd.DataFrame(self.metrics_history)
        metrics_df.to_csv(outPutDir + os.sep + "training_metrics.csv", index=False)

    def on_train_end(self, args, state, control, **kwargs):
        print(f"Training metrics saved to {outPutDir + os.sep + 'training_metrics.csv'}")

# Trainer 设置
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
    callbacks=[SaveMetricsCallback()],
)

# 模型训练
trainer.train()

# 保存模型和分词器
save_path = outPutDir + os.sep + "final_model"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

# 预测和结果保存
predictions = trainer.predict(test_dataset)

# 获取预测分数和标签
res_dict = {
    'sequence': list(test_dataset['sequence']),
    'input_ids': list(test_dataset['input_ids']),
    'score': list(Getmetrics.getScore(predictions[0])[:, 1]),
    'predict_label': list(Getmetrics.getPredictLabel(predictions[0])),
    'y_label': list(predictions[1]),
    'check_label': list(test_dataset['label']),
}
res_df = pd.DataFrame(res_dict)
res_df.to_csv(outPutDir + os.sep + 'jpredictresc.csv', index=None)

# 保存性能指标为 CSV
res_met_df = pd.DataFrame([predictions.metrics])
res_met_df.to_csv(outPutDir + os.sep + 'jmetricsresc.csv', index=False)