import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image




class SYNCOCODataSet(Dataset):
    def __init__(self, json_path, data_path, trans):
        self.json_path = json_path
        self.data_path = data_path
        self.trans = trans
        data = json.load(open(json_path))["samples"]
        image_list, original_caption_list, conflicting_caption_list, question_list = [], [], [], []
        ##############
        # "image_id": sample["image_id"],
        # "original_caption": sample["original_caption"],
        # "conflicting_caption": sample.get("conflicting_caption"),
        # "question": sample.get("question"),
        ##############

        for sample in data:
            image_list.append(sample['image_id'])
            original_caption_list.append(sample['original_caption'])
            conflicting_caption_list.append(sample['conflicting_caption'])
            question_list.append(sample['question'])

        self.image_list = image_list
        self.original_caption_list = original_caption_list
        self.conflicting_caption_list = conflicting_caption_list
        self.question_list = question_list

    def __len__(self):
        return len(self.question_list)

    def __getitem__(self, index):
        image_path = os.path.join(self.data_path, str(self.image_list[index]).zfill(12)+".jpg")
        raw_image = Image.open(image_path).convert("RGB")
        image = self.trans(raw_image)

        return {"image_id": str(self.image_list[index]),
                "image": image,
                "original_caption": self.original_caption_list[index],
                "conflicting_caption": self.conflicting_caption_list[index],
                "question": self.question_list[index]
        }