import os
import sys
import time
import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
import json

import pandas as pd
import numpy as np
from openai import OpenAI, OpenAIError, RateLimitError, APIError, APIConnectionError, Timeout

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class Config:
    """Configuration for OpenAI sentiment analysis."""
    
    # API Configuration
    api_key: str
    model_name: str = "gpt-3.5-turbo"
    
    # Model Parameters
    temperature: float = 0.0
    max_tokens: int = 10
    
    # Processing Configuration
    batch_size: int = 100
    max_reviews: Optional[int] = None
    rate_limit_delay: float = 0.5
    
    # Retry Configuration
    max_retries: int = 3
    backoff_factor: float = 2.0
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if not self.api_key:
            raise ValueError("API key must be provided")

class ReviewDataLoader:
    """Loads and preprocesses Airbnb review data."""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def load_reviews(self, file_or_path: Union[str, Any], max_rows: Optional[int] = None) -> pd.DataFrame:
        """Load reviews from CSV file or buffer."""
        try:
            if max_rows:
                df = pd.read_csv(file_or_path, nrows=max_rows)
            else:
                df = pd.read_csv(file_or_path)
            
            if df.empty:
                raise ValueError("File is empty")
                
            return df
        except Exception as e:
            self.logger.error(f"Error loading reviews: {e}")
            raise

    def extract_comments(self, df: pd.DataFrame) -> List[str]:
        """Extract comment column and filter out missing values."""
        if 'comments' not in df.columns:
            raise ValueError("'comments' column not found in DataFrame")
            
        comments = df['comments'].dropna().astype(str)
        comments = comments[comments.str.strip() != '']
        return comments.tolist()

class PromptEngine:
    """Manages prompt construction for sentiment analysis."""
    
    def __init__(self, few_shot_examples: Optional[List[Dict]] = None):
        if few_shot_examples is None:
            self.few_shot_examples = self._get_default_examples()
        else:
            self.few_shot_examples = few_shot_examples
            
    def _get_default_examples(self) -> List[Dict[str, Any]]:
        return [
            {
                "comment": "The apartment was amazing! Great location and very clean. The host was super responsive and helpful. Would definitely stay here again!",
                "sentiment": 1
            },
            {
                "comment": "The place was okay, nothing special. It served its purpose for a short stay.",
                "sentiment": 0
            },
            {
                "comment": "Terrible experience. The apartment was dirty and the host was unresponsive. The photos were misleading. Would not recommend.",
                "sentiment": -1
            }
        ]
    
    def get_system_message(self) -> str:
        return (
            "You are a sentiment analysis expert. Your task is to analyze Airbnb review comments "
            "and classify them into one of three sentiment categories:\n\n"
            "- Positive (1): The review expresses satisfaction, praise, or positive experiences\n"
            "- Neutral (0): The review is balanced, factual, or neither clearly positive nor negative\n"
            "- Negative (-1): The review expresses dissatisfaction, complaints, or negative experiences\n\n"
            "Respond with ONLY the sentiment label: 1, 0, or -1. Do not include any explanation or additional text."
        )
    
    def get_few_shot_examples(self) -> str:
        examples_text = "Here are some examples:\n\n"
        for i, example in enumerate(self.few_shot_examples, 1):
            examples_text += f"Example {i}:\n"
            examples_text += f"Comment: {example['comment']}\n"
            examples_text += f"Sentiment: {example['sentiment']}\n\n"
        return examples_text
    
    def build_prompt(self, comment: str) -> List[Dict[str, str]]:
        messages = [
            {
                "role": "system",
                "content": self.get_system_message()
            },
            {
                "role": "user",
                "content": self.get_few_shot_examples() + f"Now analyze this comment:\n\nComment: {comment}\n\nSentiment:"
            }
        ]
        return messages

class OpenAIClient:
    """Wrapper for OpenAI API with error handling."""
    
    def __init__(self, api_key: str, model: str, config: Config):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
    def predict_sentiment(self, comment: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        retry_count = 0
        last_error = None
        
        while retry_count <= self.config.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens
                )
                
                sentiment, input_tokens, output_tokens = self._parse_response(response)
                
                return {
                    "comment": comment,
                    "sentiment": sentiment,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "error": None
                }
            except Exception as e:
                last_error = e
                retry_count += 1
                if retry_count <= self.config.max_retries:
                    time.sleep(self.config.rate_limit_delay * (self.config.backoff_factor ** (retry_count - 1)))
                else:
                    self.logger.error(f"Max retries exceeded: {e}")
                    
        return {
            "comment": comment,
            "sentiment": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": str(last_error)
        }
        
    def _parse_response(self, response: Any) -> Tuple[int, int, int]:
        try:
            content = response.choices[0].message.content.strip()
            # Simple parsing for single integer
            sentiment = int(content)
            if sentiment not in [-1, 0, 1]:
                sentiment = 0
            return sentiment, response.usage.prompt_tokens, response.usage.completion_tokens
        except:
            return 0, 0, 0

class CostTracker:
    """Tracks token usage and estimates costs."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006} # Adding 4o-mini just in case
        }
        self.input_tokens = 0
        self.output_tokens = 0
        
    def add_result(self, result: Dict[str, Any]):
        if not result.get('error'):
            self.input_tokens += result.get('input_tokens', 0)
            self.output_tokens += result.get('output_tokens', 0)
            
    def get_cost(self) -> float:
        pricing = self.pricing.get(self.model_name, self.pricing["gpt-3.5-turbo"])
        input_cost = (self.input_tokens / 1000) * pricing["input"]
        output_cost = (self.output_tokens / 1000) * pricing["output"]
        return input_cost + output_cost
