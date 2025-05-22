import random
import sys
import re
import torch
import itertools
import six
import seaborn as sns
import pandas as pd
from math import log
import numpy as np
from Bio import SeqIO, Entrez
from scipy import stats
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils import GC
from Bio.SeqFeature import SeqFeature, FeatureLocation
from scipy.stats import norm
from torch import nn
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from modules.transformer import TransformerBlock
from torch import optim
import matplotlib.pyplot as plt


class TestSet(Dataset):
        def __init__(self, data): # 读取加载数据
                self._x=torch.tensor(np.array(data).astype(np.float32))
                self._len=len(data)
            
        def __getitem__(self,item):
            return self._x[item]
        
        def __len__(self):# 返回整个数据的长度 
            return self._len


# from tensorflow.keras.utils import to_categorical

def pad_sequences(sequences, maxlen=None, dtype='int32',
                  padding='pre', truncating='pre', value=0.):
    if not hasattr(sequences, '__len__'):
        raise ValueError('`sequences` must be iterable.')
    num_samples = len(sequences)

    lengths = []
    sample_shape = ()
    flag = True

    # take the sample shape from the first non empty sequence
    # checking for consistency in the main loop below.

    for x in sequences:
        try:
            lengths.append(len(x))
            if flag and len(x):
                sample_shape = np.asarray(x).shape[1:]
                flag = False
        except TypeError:
            raise ValueError('`sequences` must be a list of iterables. '
                             'Found non-iterable: ' + str(x))

    if maxlen is None:
        maxlen = np.max(lengths)

    is_dtype_str = np.issubdtype(dtype, np.str_) or np.issubdtype(dtype, np.unicode_)
    if isinstance(value, six.string_types) and dtype != object and not is_dtype_str:
        raise ValueError("`dtype` {} is not compatible with `value`'s type: {}\n"
                         "You should set `dtype=object` for variable length strings."
                         .format(dtype, type(value)))

    x = np.full((num_samples, maxlen) + sample_shape, value, dtype=dtype)
    for idx, s in enumerate(sequences):
        if not len(s):
            continue  # empty list/array was found
        if truncating == 'pre':
            trunc = s[-maxlen:]
        elif truncating == 'post':
            trunc = s[:maxlen]
        else:
            raise ValueError('Truncating type "%s" '
                             'not understood' % truncating)

        # check `trunc` has expected shape
        trunc = np.asarray(trunc, dtype=dtype)
        if trunc.shape[1:] != sample_shape:
            raise ValueError('Shape of sample %s of sequence at position %s '
                             'is different from expected shape %s' %
                             (trunc.shape[1:], idx, sample_shape))

        if padding == 'post':
            x[idx, :len(trunc)] = trunc
        elif padding == 'pre':
            x[idx, -len(trunc):] = trunc
        else:
            raise ValueError('Padding type "%s" not understood' % padding)
    return x


def padding(onehotenc):
    # make the lenght 700 so the padding becomes 700
    if len(onehotenc[0]) < 700:
        addition = [[0, 0, 0, 0] for i in range(0, 700 - len(onehotenc[0]), 1)]
        onehotenc[0] = np.concatenate([onehotenc[0], addition])
    return np.stack(pad_sequences(onehotenc, maxlen=700, padding="post"))

def onehote(sequence):
    mapping = {"A": [1, 0, 0, 0], "C": [0, 1, 0, 0], "G": [0, 0, 1, 0], "T": [0, 0, 0, 1]}
    seq2 = [mapping[i] for i in sequence]
    return seq2

def to_categorical(y, num_classes=None, dtype='float32'):
    y = np.array(y, dtype='int')
    input_shape = y.shape
    if input_shape and input_shape[-1] == 1 and len(input_shape) > 1:
        input_shape = tuple(input_shape[:-1])
    y = y.ravel()
    if not num_classes:
        num_classes = np.max(y) + 1
    n = y.shape[0]
    categorical = np.zeros((n, num_classes), dtype=dtype)
    categorical[np.arange(n), y] = 1
    output_shape = input_shape + (num_classes,)
    categorical = np.reshape(categorical, output_shape)
    return categorical



def populate_codon_idx_dict(nbases=3):
    '''
    Function to create codon:idx dictionary. Converts codons to integers. 
    ex. {AAA:0, AAC:1, ..., TTT:63} for n=3
    '''
    codon_idx_dict = {}
    count = 0
    for i in permutations_with_replacement(nbases):
        key = "".join(i) #codon or dicodon sequence
        codon_idx_dict[key] = count
        count += 1
    return codon_idx_dict

def permutations_with_replacement(n):
    '''
    Produces all tri/hex codon permutations 4^n 
    ex. [AAA, AAC,...,TTT] for n=3
    '''
    for i in itertools.product(("A", "C", "G", "T"), repeat=n):
        yield i

TRICODON_IDX_DICT = populate_codon_idx_dict(nbases=3)
HEXCODON_IDX_DICT = populate_codon_idx_dict(nbases=6)

def get_input_ids(filename):  
    '''
    INPUT: filename (string)
    OUTPUT: prok_ids (list)
    
        filename: txt file containing list of accession numbers
        prok_ids: list of accession numbers parsed from input txt file
    '''
    
    try:
        with open(filename) as file:
            prok_ids = file.readlines()
            prok_ids = [line.rstrip() for line in prok_ids]
        
    except IOError:
        print("Error: File does not appear to exist. Try 'train.txt'.")
        return 0
    
    return prok_ids

def entrez(acc_num, db="sequences", rettype="gbwithparts", file_format="gb"):
    # seq_records (features) from GenBank (or FASTA) file
    handle = Entrez.efetch(db=db, id=acc_num, rettype=rettype, retmode="text")
    seq_record = SeqIO.read(handle, file_format)
    handle.close()    
    return seq_record

def coding_noncoding_strands(seq_record):
    return [seq_record, seq_record.reverse_complement()]


def preprocess_genome(filename, n_genomes=None, seq = 'all', e=0.007, tol=0.2, random_state=None, OFFSET=30, noise=False, LMIN=60, email=None):
    
    Entrez.email = email
    
    # get input genome accession numbers
    prok_ids = get_input_ids(filename)
    
    if n_genomes > len(prok_ids): n_genomes = None
    
    _cds, _ncs = [], []
    for acc_num in prok_ids[0:n_genomes]:
        
        # GET GENOME/DNA USING ENTREZ
        try:
            seq_record = entrez(acc_num, db="sequences", rettype="gbwithparts", file_format="gb")
            print(f'Successfully fetched {acc_num}')
        except Exception:
            print(f'Error: Invalid accession number: {acc_num}')
            continue

        dna = coding_noncoding_strands(seq_record)                

        # GET POSITIVE ORFS (CDS)
        cds = get_cds_records(seq_record, dna, acc_num, LMIN, OFFSET) 
        mu, std = fit_norm(log_norm(sequence_lengths(cds, OFFSET)))
        _cds.extend(cds)
        print(f'\t{len(cds)} CDS Records\n')
        
        # GET NEGATIVE ORFS (NCS)
        if seq.lower() == 'ncs' or seq.lower() == 'all':
            itr = get_interregions(cds, seq_record)
            ncs = get_ncs_records(itr, dna, acc_num,\
                                  [mu,std], e, tol, LMIN, OFFSET, random_state)
            _ncs.extend(ncs)
            print(f'\t{len(ncs)} NCS Records\n')
    
    print(f'{len(_cds)} Total CDS Records')
    print(f'{len(_ncs)} Total NCS Records')
    
    return _cds, _ncs



def get_interregions(coding_records, seq_record):
    cds_list_plus = []
    cds_list_minus = []
    intergenic_records = []
    
    initials = coding_records[0].name[0:2]
    acc_num = seq_record.id

    # Loop over the genome file, get the CDS features on each of the strands
    for record in coding_records:
        feature = record.features[0]
        mystart = feature.location.start.position
        myend = feature.location.end.position
        if feature.strand == -1:
            cds_list_minus.append((mystart,myend,-1))
        elif feature.strand == 1:
            cds_list_plus.append((mystart,myend,1))
        else:
            sys.stderr.write("No strand indicated %d-%d. Assuming +\n" %(mystart, myend))
            cds_list_plus.append((mystart,myend,1))
    buffer = 0
    for i,pospair in enumerate(cds_list_plus[1:]):
        # Compare current start position to previous end position
        last_end = cds_list_plus[i][1]
        this_start = pospair[0]
        if this_start - last_end >= 1:
            intergene_seq = seq_record.seq[last_end:this_start]
            strand_string = +1
            name = initials + '_NC' + str(i).zfill(5)
            feature = [SeqFeature(FeatureLocation(last_end,this_start,strand_string), type='interregion')]
            intergenic_records.append(SeqRecord(intergene_seq, name=name, id=acc_num, features=feature))
        count = i
    for i,pospair in enumerate(cds_list_minus[1:]):
        last_end = cds_list_minus[i][1]
        this_start = pospair[0]
        if this_start - last_end >= 1:
            intergene_seq = seq_record.seq[last_end:this_start]
            strand_string = -1
            name = initials + '_NC' + str(i+buffer).zfill(5)
            feature = [SeqFeature(FeatureLocation(last_end,this_start,strand_string), type='interregion')]
            intergenic_records.append(SeqRecord(intergene_seq, name=name, id=acc_num, features=feature))
    return intergenic_records

def get_cds_records(seq_record, dna, acc_num, LMIN, OFFSET):
    cds = []
    for feature in seq_record.features:
        if feature.type == 'CDS':
            tag    = feature.qualifiers['locus_tag'][0]
            start  = feature.location.start.position
            end    = feature.location.end.position
            strand = feature.strand
             
            m30    = (dna[0][start-OFFSET:start] if strand == 1 else dna[1][::-1][end:end+OFFSET][::-1]).seq
            seq    = (dna[0][start:end] if strand == 1 else dna[1][::-1][start:end][::-1]).seq
            p30    = (dna[0][end:end+OFFSET] if strand == 1 else dna[1][::-1][start-OFFSET:start][::-1]).seq
            
            if len(seq) < LMIN: continue
            
            r = create_seqrecord(start, end, strand, 'CDS', m30+seq+p30, tag, acc_num)
            cds.append(r)
    
    return cds

def log_norm(data):
    return [log(x) for x in data]

def fit_norm(data):
    mu, std = stats.norm.fit(pd.Series(data))
    return mu, std

def sequence_lengths(records, OFFSET=0):
    lengths = []
    for record in records:
        lengths.append(len(record.seq)-(2*OFFSET))
    return lengths

def get_ncs_records(interregions, dna, acc_num, p, e, tol, LMIN, OFFSET, random_state=None):
    
    if random_state: random.seed(random_state)
    
    ncs = []
    mu, std = p
    for i,interregion in enumerate(interregions):
        # get record info
        tag     = interregion.name
        strand  = interregion.features[0].strand
        i_start = interregion.features[0].location.start.position 
        
        # find all orf-sets in longest orf
        orf_sets = extract_orf_sets(interregion.seq)
        if not orf_sets: continue
        
        for orf_set in orf_sets:
            # longest orf in set
            orf = orf_set[0]
            orf_len = orf[1] - orf[0]
            
            # check edge cases
            if orf_len < LMIN: continue
            if pnorm(orf_len, mu, std) < e: continue
            if random.uniform(0,1) < tol: continue
            
            start = i_start+orf[0]
            end   = i_start+orf[1]
            seq = dna[0][start-OFFSET:end+OFFSET].seq 
            
            r = create_seqrecord(start, end, strand, 'NCS', seq, tag, acc_num)
            ncs.append(r)
    return ncs

def create_seqrecord(start, end, strand, typ, seq, name, seqID):
    f = [SeqFeature(FeatureLocation(start, end, strand), type=typ)]
    r = SeqRecord(seq, name=name, id=seqID, features=f)
    return r

def extract_orf_sets(seq):
    '''
    INPUT: seq (Bio.Seq.Seq)
    OUTPUT: returns sets of orfs with same stop codon
    '''
    all_starts = codon_pos(seq, get_start_codons())
    all_stops  = codon_pos(seq, get_stop_codons())

    orfs = []
    for e in all_stops[::-1]:
        # find all orfs with same stop codon
        orf_set = []
        for s in all_starts:
            if (e >= s) and ((e-s)%3 == 0):
                orf_set.append([s,e+3])
            
        # add orf-set to orfs
        if orf_set:
            orfs.append(orf_set)
            
    return orfs

def pnorm(x, loc, scale):
    return stats.norm.pdf(log(x), loc=loc, scale=scale)


def codon_pos(seq, codon_list):
    pos = []
    for codon in codon_list:
        matches = re.finditer(codon, str(seq))
        matches_positions = [match.start() for match in matches]
        pos.extend(matches_positions)
    
    return sorted(pos)

def get_start_codons():
    return ['ATG','CTG','GTG','TTG']

def get_stop_codons():
    return ['TAG','TGA','TAA']


def plot_data_distributions(cds, ncs, x, element='poly'):
    # put data into tidy lists
    labels = ['cds']*len(cds) + ['ncs']*len(ncs)

    if x == 'length':
        features = sequence_lengths(cds) + sequence_lengths(ncs)
    elif x == 'log_length':
        features = log_norm(sequence_lengths(cds)) + log_norm(sequence_lengths(ncs))
    elif x == 'gc':
        features = get_gc_content(cds) + get_gc_content(ncs)
    else:
        print('Input valid feature - ex. length, log_length, gc.')
        return -1

    # add data to pandas dataframe
    data = {'label': labels, x: features}
    df = pd.DataFrame(data)
    sns.histplot(df, x=x, hue="label", element=element)

def get_gc_content(records):
    gc = []
    for record in records:
        gc.append(extract_gc_content(record.seq))
    return gc

def extract_gc_content(seq):
    return (GC(seq) / 100)

def split_training_records(SeqRecords, size=None, random_state=None, shuffle=True):
    if random_state: random.seed(random_state)
    if shuffle: random.shuffle(SeqRecords)
    m = int(len(SeqRecords) * size)
    return SeqRecords[0:m], SeqRecords[m:]

def extract_ld_training_features(seq_records, OFFSET=30):
    _tri, _hex, _yc = [], [], []
    _tis, _yt = [], []
    
    for record in seq_records:        
        seq = record.seq[OFFSET:-OFFSET]
        
        # CODON FEATURES (TRI, HEX)
        _tri.append(extract_codon_usage(seq, 3))
        _hex.append(extract_codon_usage(seq, 6))
        _yc.append(extract_codon_label(record))
                
        # TIS FEATURES
        if record.features[0].type == 'CDS':
            tis, yt = extract_tis_training_frames(record, OFFSET)
            _tis.extend(tis)
            _yt.extend(yt)
        
    return np.array(_tri), np.array(_hex), np.array(_yc), np.array(_tis), np.array(_yt)


def extract_nn_training_features(seq_records, OFFSET=30, SAMPLE=700):    
    # _tri, _hex, _tis, _len, _gc = [], [], [], [], []
    _x = []
    _y = []

    
    for record in seq_records:
        seq = record.seq[OFFSET:OFFSET+SAMPLE]

        _x.append(onehote(seq))

        # # FEATURES (TRI, HEX, TIS, LEN, GC)
        # _tri.append(extract_codon_usage(seq, 3))
        # _hex.append(extract_codon_usage(seq, 6))
        # _tis.append(extract_tis_frame(record, start_pos=OFFSET))
        # _len.append(extract_len(seq))
        # _gc.append(extract_gc_content(seq))
        
        # Y
        _y.append(extract_codon_label(record))

    _x = padding(_x)
    # feat = [_tri, _hex, _tis, _len, _gc]
    return _x, np.array(_y)

def extract_codon_usage(seq, n):
    #ref: https://stackoverflow.com/questions/18524112/norm-along-row-in-pandas
    frame = codon_frequency(seq, n)
    # normalize: faster than np.linalg.norm
    frame_norm = frame / np.sqrt(np.sum(np.square(frame)))
    data = np.array(frame_norm)
    return data

def codon_frequency(seq, nbases): 
    # Returns count of tri/hex codon frequencies in list form
    # Input: Bio.Seq.Seq
    
    codon_idx_dict = TRICODON_IDX_DICT if nbases==3 else HEXCODON_IDX_DICT
    frame = [0]*len(codon_idx_dict)
    
    parsed_codons = codon_parser(seq, nbases)
    for codon in parsed_codons:
        frame[codon_idx_dict[codon]] += 1
    frame[codon_idx_dict[parsed_codons[-1]]] += 1 # add last codon
    
    return frame

def codon_parser(seq, nbases):
    '''
    INPUT:
    OUTPUT:
    
    Ex. Input  - AAATTTGGG
    Output - ['AAA','TTT','GGG'] if nbases=3
           = ['AAATTT','TTTGGG'] if nbases=6
    '''
    # Parse dna sequence into a list of codons separated by nbases
    # Input: Bio.Seq.Seq
    
    codon_seq = [seq[i:i+nbases] for i in range(0,len(seq),3) if (i+nbases)<len(seq)]
    return codon_seq

def extract_tis_frame(record, start_pos, OFFSET=30):
    seq = None
    
    # check if 30 bp before start codon
    if start_pos >= OFFSET:
        seq = record[start_pos-OFFSET : start_pos+OFFSET].seq
    else:
        seq = record[0 : start_pos+OFFSET].seq
    
    # create buffer frame (if incomplete tis frame)
    n = 0 if start_pos >= OFFSET else (OFFSET-start_pos)   
    buffer = [0] * n
    
    # find tis frame
    frame = buffer + [TRICODON_IDX_DICT[seq[i:i+3]] for i in range(0,len(seq)-2)]
    
    # convert to to_categorical and correct buffer (make all zeros)
    tis_frame = to_categorical(frame, num_classes=64)
    for i in range(0,n): 
        tis_frame[i][0] = 0
    
    return np.array(tis_frame).astype(int).reshape(-1)


def extract_codon_label(record):
    y = 0
    try:
        label = record.features[0].type
        if label == 'CDS': 
            y = 1
        else: 
            y = 0
    except Exception:
        return -1
    
    return y

def extract_len(seq):
    return len(seq)

def extract_tis_candidates(seq):
    '''
    INPUT: seq (Bio.Seq.Seq)
    OUTPUT: returns all in-frame start codons within an ORF sequence
    '''
    
    all_starts = codon_pos(seq, get_start_codons())

    # find all ORF
    orfs = []
    e = len(seq)
    for s in all_starts:
        if (e >= s) and (s%3 == 0):
            orfs.append([s,e])
    
    return orfs

def extract_tis_training_frames(record, OFFSET):
    '''
    INPUT: seq_record, OFFSET
    OUTPUT: _tis, _yt
    
        seq_record: list of all discriminant training SeqRecords
        OFFSET: number of basepairs up-stream of start codon/down-stream of stop codon (used for the TIS feature)
        _tis: list of arrays (3712,) of flattened tis features (58,64)
        _yt: corresponding label for _tis feature
    '''
    _tis, _yt = [], []

    # find tis candidates
    orf_set = extract_tis_candidates(record[OFFSET:-OFFSET].seq)

    for i,cand in enumerate(orf_set):
        cand_start = cand[0] + OFFSET

        # find sequence window and populate codon information (58,) at each position
        seq60 = record[(cand_start-OFFSET):(cand_start+OFFSET)].seq 
        frame = [TRICODON_IDX_DICT[seq60[i:i+3]] for i in range(0,len(seq60)-2)]

        # convert frame to (58,64) using to_categorical and flatten to 1D array
        tis_data = np.array(to_categorical(frame, num_classes=64).astype(int).reshape(-1))

        _tis.append(tis_data)
        if i == 0: 
            _yt.append(1)
        else: 
            _yt.append(0)
                
    return _tis, _yt

def tis_gaussian(LD_tis, LD_yt, wT):
    '''
    INPUT: LD_tis, LD_yt, wT, OFFSET
    OUTPUT: ((pi_pos, pi_neg), (mu_pos, mu_neg), (sd_pos, sd_neg))
    
        Fits a Gaussian distribution around positive tis features (start codon = start of gene) and 
        negative tis features (start codon = within gene). Function returns the prior (pi), mean (mu),
        and standard deviation (sd) of the corresponding Gaussians. 
    '''
    tis_pos, tis_neg = tis_pos_neg(LD_tis, LD_yt, wT)
    
    pos_y = len(tis_pos)
    neg_y = len(tis_neg)
    tis_y = pos_y + neg_y
    
    # prior probabilities
    pi_pos = pos_y/tis_y
    pi_neg = neg_y/tis_y

    # gaussian mean and sd
    mu_pos = np.mean(tis_pos)
    sd_pos = np.std(tis_pos)

    mu_neg = np.mean(tis_neg)
    sd_neg = np.std(tis_neg)
    
    pi = np.array([pi_pos, pi_neg])
    mu = np.array([mu_pos, mu_neg])
    sd = np.array([sd_pos, sd_neg])

    return [pi, mu, sd]


def tis_pos_neg(tis, y, wT):
    '''
    INPUT: tis, y, wT
    OUTPUT: LD_tis_pos, LD_tis_neg
    
        tis: list of tis features (58x64) from coding sequences only
        y: positive (1) or negative (0) feature
        wT: discriminant weight vector for tis feature
        LD_tis_pos: list of positive tis features (start codon = start of gene)
        LD_tis_neg: list of negative tis features (start codon = within gene)
    '''
    
    LD_tis_pos = []
    LD_tis_neg = []
    
    LD_tis_red = tis @ wT
    for element in zip(LD_tis_red, y):
        if element[1] == 1: 
            LD_tis_pos.append(element[0])
        else: 
            LD_tis_neg.append(element[0])
            
    return LD_tis_pos, LD_tis_neg


def dimensional_reduction(features, w, p):
    '''
    INPUT: features (5,), w (3,), p (3,2)
    OUTPUT: reduced_features_nn_input
    
        features: (tri, hex, tis, len, gc)
        w (weights): (wM, wD, wT)
        p (params): ((pi_pos, pi_neg), (mu_pos, mu_neg), (sd_pos, sd_neg))
    '''

    # x1 = reduced tri (Monocodon) feature
    x1 = features[0] @ w[0]
    
    # x2 = reduced hex (Dicodon) feature
    x2 = features[1] @ w[1]
    
    # x3 = positive tis score (s, p)
    x3 = pos_score(features[2] @ w[2], p)
    
    # x4 = negative tis score (s, p)
    x4 = neg_score(features[2] @ w[2], p)
    
    # x5 = length (doesn't need to be reduced)
    x5 = features[3]
    
    # x7 = GC content (doesn't need to be reduced)
    x7 = features[4]
    
    reduced_features_nn_input = np.stack((x1,x2,x3,x4,x5,x7)).T
    
    return reduced_features_nn_input


def pos_score(s, gaus_params):
    '''
    INPUT:
    OUTPUT:
    '''
    # returns probability that tis sequence is tis positive (from a gene)
    pi = gaus_params[0]
    mu = gaus_params[1]
    sd = gaus_params[2]
    
    likelihood = norm.pdf(s, mu[0], sd[0])
    marginal = pi[0]*norm.pdf(s, mu[0], sd[0]) + pi[1]*norm.pdf(s, mu[1], sd[1])
    
    return (pi[0] * likelihood) / marginal

def neg_score(s, gaus_params):
    '''
    INPUT:
    OUTPUT:
    '''
    # returns probability that tis sequence is tis negative (not from a gene)
    pi = gaus_params[0]
    mu = gaus_params[1]
    sd = gaus_params[2]
    
    likelihood = norm.pdf(s, mu[1], sd[1])
    marginal = pi[0]*norm.pdf(s, mu[0], sd[0]) + pi[1]*norm.pdf(s, mu[1], sd[1])
    
    return (pi[1] * likelihood) / marginal


def predict(nn_loader, model, device):
    predictions = []
    for data in nn_loader:
        data = data.to(device)
        out = model(data)
        predictions.extend(out)
    y_pred = [1 if val >= 0.5 else 0 for val in predictions]
    return y_pred

def from_genome(filename, model, outfile, n_genomes=None, seq='all', OFFSET=30, LMIN=60, email=None, device=None):
    # preprocess genome
    print('========> start to fetch data from /home/sun/ma/gene/input/sequence.fasta')
    CDS, NCS = preprocess_genome(filename=filename,\
                                 n_genomes=n_genomes, seq=seq, \
                                 OFFSET=OFFSET, LMIN=LMIN, email=email)
    
    # seqrecord2fasta
    records = CDS + NCS
    
    # extract features
    feat, _ = extract_nn_training_features(records)

    data = torch.from_numpy(np.stack(feat))

    nn_data = TestSet(data)

    nn_loader = DataLoader(nn_data, batch_size=32)

    y_pred = predict(nn_loader, model, device)
    
    # save output fasta file
    save_predictions(outfile, y_pred, records)
    
    return y_pred

def fasta2seqrecords(filename):
    seq_records = []
    
    try:
        for frag in SeqIO.parse(filename, "fasta"):
            r = SeqRecord(frag.seq, description=frag.description)
            seq_records.append(r)
        return seq_records
    except Exception:
        print(f"Error: no file named {filename}.")
        return 0


def from_fasta(filename, model, outfile):   
    # extract sequences from fasta file
    records = fasta2seqrecords(filename)
    
    # extract features 
    '''NEED TO FIX THIS FUNCTION SPECIFICALLY'''
    feat, _ = extract_nn_training_features(records)
    
    # dim red features
    data = torch.from_numpy(np.stack(feat))

    nn_data = TestSet(data)

    nn_loader = DataLoader(nn_data, batch_size=32)

    y_pred = predict(nn_loader, model)
    
    # save output fasta file
    save_predictions(outfile, y_pred, records)
    
    return y_pred


def save_predictions(outfile, predictions, seq_records):  
    results = []
    
    for (pred, record) in zip(predictions, seq_records):
        if pred > 0.5:
            orf = extract_longest_orf(record.seq)
            SEQ = record[orf[0]:orf[1]].seq
            r = SeqRecord(SEQ, id=record.id, name=record.name, description=record.description)
            results.append(r)
            
    SeqIO.write(results, outfile, "fasta")
    '''ADD MORE INFO ABOUT NUMBER OF SEQ SAVED'''
    print(f"Saved genome fragments to {outfile}.")


def extract_longest_orf(seq):
    '''
    INPUT: seq (Bio.Seq.Seq)
    OUTPUT: returns start and end position of longest orf in a sequence
    '''
    all_starts = codon_pos(seq, get_start_codons())
    all_stops  = codon_pos(seq, get_stop_codons())

    orfs = []
    found = False;            
    for e in all_stops[::-1]:
        for s in all_starts:
            if (e >= s) and ((e-s)%3 == 0):
                found = True; orfs = [s,e+3];
                break
        if found: break
            
    return orfs

def plot_confusion_matrix(cm, classes, figname, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    print(cm)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j],
            horizontalalignment="center",
            color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    plt.savefig(figname)