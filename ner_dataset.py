import torch
from torch.utils.data import Dataset


class NERDataset(Dataset):
    def __init__(self, data, tokenizer, label2id, max_len):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = item['tokens']
        tags = item['tags']
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True, # Значит, что слва уже разделены
            return_tensors='pt', # Возвращаем тензоры PyTorch
            padding='max_length',
            truncation=True, # Обрезаем до max_len
            max_length=self.max_len
        )

        word_ids = encoding.word_ids() # получаем список индексов слов в токенизированном тексте (мы это делаем, потому что нужно сопоставить каждое слово с его тегом, а слова здесь разбиваются на подтокены(части слова))
        label_ids = [self.label2id[tag] for tag in tags] # преобразуем теги в числовые
        labels = [] # создаем список меток для каждого подтокена
        prev_word_id = None # нужно для отслеживания, то же это слово или новое
        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            elif word_id != prev_word_id:
                labels.append(label_ids[word_id])
            else:
                tag = tags[word_id]
                if tag.startswith('B-'):
                    tag = "I-" + tag[2:]
                if tag in self.label2id:
                    labels.append(self.label2id[tag])
                else:
                    labels.append(-100)
            prev_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.long)
        }
