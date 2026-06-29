import pandas as pd
from pathlib import Path
import json
from tqdm import tqdm
import math
from openai import OpenAI
import openai
from dotenv import load_dotenv
import os
import time
from typing import Callable

CHUNK_SIZE = 100
MAX_TOKEN = 500
MAX_ATTEMPT = 3
CHECKPOINT_FILE = Path("embedded-data.json")
DATA_FILE = "WELFake_Dataset.csv"

class EmbeddingPipeline:
    def __init__(self, chunk_size: int=CHUNK_SIZE, max_token:int = MAX_TOKEN):
        load_dotenv()
        openai_api_key = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=openai_api_key)
        self.chunk_size = chunk_size
        self.max_token = max_token

    def data_validation_and_cleaning(self, csv_file: str) -> pd.DataFrame:
        try:
            df = pd.read_csv(csv_file)
        except FileNotFoundError:
            print(f"File not found: {csv_file}")
            return None
        except pd.errors.EmptyDataError:
            print(f"File is empty: {csv_file}")
            return None
        
        if "text" not in df.columns:
            print(f"Column 'text' not found. Available columns: {list(df.columns)}")
            return None

        df["text"] = df["text"].astype(str)
        
        original_data = len(df)

        df = df[df["text"].notna()]
        df = df[df["text"].str.strip() != ""]
        df = df.drop_duplicates(subset=["text"])
        df = df[df["text"].str.len() <= self.max_token]

        clean_data = len(df)
        removed_data = original_data - clean_data

        print(f"Removed {removed_data} rows, occupied {removed_data/original_data:.1%}")

        return df
    
    def load_checkpoint(self, df: pd.DataFrame, data_length: int = None) -> list[str]:
        if CHECKPOINT_FILE.exists():
            with open(CHECKPOINT_FILE) as file:
                results = json.load(file)
                completed_data = results
        else:
            completed_data = {}

        incompleted_data = df[~df["text"].isin(completed_data.keys())]["text"].to_list()

        if data_length is not None:
            incompleted_data = incompleted_data[:data_length]

        return completed_data, incompleted_data
    
    def chunk_text(self, texts: list[str]):
        for i in range(0, len(texts), self.chunk_size):
            yield texts[i: i + self.chunk_size]
    

    def call_embedding_api(self, texts: list[str]) -> dict:
        
        results = {}
        try:
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=texts
            )
            
            for data in response.data:
                text = texts[data.index]
                results[text] = data.embedding

            return results
        except openai.BadRequestError as e:
            print(f"Bad Request: {e}")
            return None
        except openai.AuthenticationError as e:
            print(f"Unauthenticated: {e}")
            return None
        except openai.PermissionDeniedError as e:
            print(f"Permission Denied: {e}")
            return None
        except openai.NotFoundError as e:
            print(f"Model not found: {e}")
            return None
        
    def call_with_retry(self, func: Callable):
        for attempt in range(MAX_ATTEMPT):
            try:
                return func()
            except (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError):
                if attempt == MAX_ATTEMPT - 1:
                    print(f"All {MAX_ATTEMPT} times failed.")
                    return None
                wait = 2 ** attempt
                print(f"Attempt {attempt + 1} failed. Retrying in {wait}s...")
                time.sleep(wait)
    
    def execute(self, data_length: int = None):
        df = self.data_validation_and_cleaning(csv_file = DATA_FILE)
        if df is None:
            return
        
        completed_data, incompleted_data = self.load_checkpoint(df, data_length)

        total_batch = math.ceil(len(incompleted_data)/self.chunk_size)

        for text in tqdm(self.chunk_text(incompleted_data), total=total_batch):
            results = self.call_with_retry(lambda: self.call_embedding_api(text))
            if results is None:
                print("Skipped batch - all retries failed.")
                continue
            completed_data.update(results)

            with open(CHECKPOINT_FILE, "w") as file:
                json.dump(completed_data, file)
                
        print(f"Embedded: {len(incompleted_data)} new texts this run")
        print(f"Total in checkpoint: {len(completed_data)}")
        