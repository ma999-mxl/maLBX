import torch
from depends import from_genome
from sklearn import metrics
from depends import plot_confusion_matrix
from Bio import SeqIO  # 确保导入 SeqIO 模块

from CNNTransformer import CNNTransformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNNTransformer().to(device)
model.load_state_dict(torch.load('outputs/best.pt'))

# 预测任务参数
gb_file = '/home/sun/ma/gene/input/trains.txt'      # txt file of genbank accession numbers
num = 1                            # number of genomes to extract from input txt file
seq = 'cds'                        # only getting CDS sequences 
out_dir = '/home/sun/ma/gene/results' # location of prediction results

# 确保 outfile 是文件路径，而不是目录路径
outfile = f'{out_dir}/predictions.fasta'

pg = from_genome(filename=gb_file, \
                    n_genomes=num, \
                    model=model, \
                    outfile=outfile, \
                    seq=seq, \
                    email='vignesh.ravindranath@gmail.com', \
                    device=device)

# create confusion matrix
y_true_op2 = [1] * len(pg)
cm_op2 = metrics.confusion_matrix(y_true=y_true_op2, y_pred=pg)

# plot confusion matrix
# plot_confusion_matrix(cm=cm_op2, figname='pred_fig.png', classes=['ncs', 'cds'], normalize=False)
