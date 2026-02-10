import glob
import json
import os

import torch
from torch.utils.data import Dataset

from bert.modeling_bert import BertModel
from bert.tokenization_bert import BertTokenizer
from model.text_tokenizer import get_text_token

categories = ['carpet','grid','leather','tile','wood', 'bottle', 'cable', 'capsule','hazelnut', 'metal_nut','pill', 'screw',
        'toothbrush','transistor', 'zipper' ]
texture = ['false_ng', 'cut', 'color', 'hole', 'metal_contamination', 'thread', 'glue', 'fold', 'poke', 'crack', 'glue_strip',
           'gray_stroke', 'oil', 'rough', 'combined', 'liquid', 'scratch', 'broken_large', 'broken_small', 'contamination',
           'bent_wire',  'cut_inner_insulation', 'cut_outer_insulation',  'poke_insulation', 'print',
           'scratch_head', 'scratch_neck', 'thread_side', 'thread_top', 'defective','broken_teeth',
           'fabric_border', 'fabric_interior', 'split_teeth', 'squeezed_teeth']
structure = ['bent','broken','cable_swap','missing_cable','missing_wire', 'faulty_imprint',  'squeeze', 'flip', 'pill_type', 'manipulated_front', 'bent_lead', 'cut_lead', 'misplaced',  'damaged_case']
class MVTecTextDataset(Dataset):
    def __init__(self,root='data/mvtec_text'):
        self.sens = []
        self.labels = []
        for c in categories:
            with open(os.path.join(root,f'{c}.json'),'r') as f:
                text_dict = json.load(f)[c]
                for k in text_dict.keys():


                    self.sens.extend(text_dict[k][:40])
                    if k == 'good':
                        self.labels.extend([0]*40)
                    elif k in texture:
                        self.labels.extend([1]*40)
                    elif k in structure:
                        self.labels.extend([2]*40)

        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    def __len__(self):
        return len(self.sens)

    def __getitem__(self, idx):
        with torch.no_grad():
            padded_sent_toks, attention_mask = get_text_token(self.tokenizer, self.sens[idx])


        return padded_sent_toks, attention_mask,self.labels[idx]