import os
import torch
import torch.nn.functional as F  # ✅ 添加这一行
import numpy as np
import pandas as pd
from torch.utils.data import Dataset  # ✅ 已正确导入
import argparse
from transformers import BertTokenizer, BertConfig, TrainingArguments, Trainer
from transformers import BertPreTrainedModel, BertModel
from torch import nn
from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score

# -------------------- 模型定义（与训练完全一致） --------------------
class CustomBertBiLSTMModel(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = getattr(config, 'num_labels', 2)
        self.hidden_size = config.hidden_size
        self.bert = BertModel(config)

        # CNN
        self.conv1 = nn.Conv1d(self.hidden_size, 256, 3, padding=1)
        self.conv2 = nn.Conv1d(256, 128, 3, padding=1)
        self.conv3 = nn.Conv1d(128, 64, 3, padding=1)

        # BiLSTM
        self.lstm = nn.LSTM(self.hidden_size, 128,
                            num_layers=2, batch_first=True, bidirectional=True)

        # MLP
        cnn_out, lstm_out = 64, 128 * 2
        self.fc1 = nn.Linear(cnn_out + lstm_out, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, self.num_labels)

        self.dropout = nn.Dropout(0.5)
        self.batch_norm = nn.BatchNorm1d(cnn_out + lstm_out)
        self.init_weights()

    def forward(self,
                input_ids=None,
                attention_mask=None,
                token_type_ids=None,
                labels=None,
                **kwargs):
        outputs = self.bert(input_ids,
                            attention_mask=attention_mask,
                            token_type_ids=token_type_ids)
        seq_out = outputs[0]                      # (B, L, H)

        # CNN
        cnn_in = seq_out.transpose(1, 2)
        cnn_in = torch.relu(self.conv1(cnn_in))
        cnn_in = torch.relu(self.conv2(cnn_in))
        cnn_in = torch.relu(self.conv3(cnn_in))
        cnn_vec = F.adaptive_avg_pool1d(cnn_in, 1).squeeze(-1)

        # BiLSTM
        lstm_out, _ = self.lstm(seq_out)
        lstm_vec = lstm_out[:, -1, :]

        # Fusion
        fused = torch.cat([cnn_vec, lstm_vec], dim=1)
        fused = self.batch_norm(fused)
        logits = self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(fused)))))

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return (loss, logits) if loss is not None else logits

# -------------------- 数据封装 --------------------
class CsvDataset(torch.utils.Dataset):
    def __init__(self, tokenizer, file_path, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        df = pd.read_csv(file_path)
        self.seqs = df['sequence'].astype(str).tolist()
        self.labels = df['label'].tolist()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.seqs[idx],
                             padding='max_length',
                             truncation=True,
                             max_length=self.max_len)
        item = {k: torch.tensor(v) for k, v in enc.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        item['sequence'] = self.seqs[idx]
        return item

# -------------------- 参数解析 --------------------
def parse_args():
    parser = argparse.ArgumentParser(description='CNN-BiLSTM Test')
    parser.add_argument('--model_path', required=True, help='dir with config.json & pytorch_model.bin')
    parser.add_argument('--test_path', required=True, help='csv with sequence/label')
    parser.add_argument('--out_dir', default='test_result', help='output folder')
    parser.add_argument('--max_len', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=16)
    return parser.parse_args()

# -------------------- 指标计算 --------------------
def compute_metrics(pred):
    logits, labels = pred
    preds = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1': f1_score(labels, preds),
        'mcc': matthews_corrcoef(labels, preds),
    }

# -------------------- main --------------------
def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tokenizer = BertTokenizer.from_pretrained(args.model_path)
    model = CustomBertBiLSTMModel.from_pretrained(args.model_path)

    test_dataset = CsvDataset(tokenizer, args.test_path, args.max_len)

    training_args = TrainingArguments(
        output_dir=args.out_dir,
        per_device_eval_batch_size=args.batch_size,
        do_train=False, do_predict=True,
        dataloader_drop_last=False,
    )

    trainer = Trainer(model=model, args=training_args, compute_metrics=compute_metrics)
    pred = trainer.predict(test_dataset)

    # 保存预测结果
    df = pd.DataFrame({
        'sequence': test_dataset.seqs,
        'true_label': test_dataset.labels,
        'predict_label': np.argmax(pred.predictions, axis=1),
        'score_class1': torch.softmax(torch.tensor(pred.predictions), dim=1)[:, 1].numpy(),
    })
    df.to_csv(os.path.join(args.out_dir, 'predict_res.csv'), index=False)

    # 保存指标
    pd.DataFrame([pred.metrics]).to_csv(os.path.join(args.out_dir, 'metrics_res.csv'), index=False)
    print(pred.metrics)

if __name__ == '__main__':
    main()