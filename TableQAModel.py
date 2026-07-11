import torch
import pandas as pd
from transformers import TapexTokenizer, BartForConditionalGeneration

# wrapper to setup and use MS TAPEX model with LangGraph
class TableQAModel:
    def __init__(self):
        self.model_name = "microsoft/tapex-large-finetuned-wtq"
        self.tokenizer = TapexTokenizer.from_pretrained(self.model_name)
        self.model = BartForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype = torch.float16 # makes smaller model for gpu
        ).to('cuda')

    def invoke(self, question, table_path):
        table = pd.read_csv(table_path).astype(str)

        # tokenize csv data
        encoding = self.tokenizer(
            table=table,
            query=question,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        )

        # ensure on gpu
        encoding = {k: v.to('cuda') for k, v in encoding.items()}

        # generate answer
        answer = self.model.generate(**encoding, max_length=128)
        answer = self.tokenizer.batch_decode(answer, skip_special_tokens=True)[0]

        return answer