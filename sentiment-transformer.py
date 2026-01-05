import kfserving
import argparse
import numpy as np
import pickle
import os
from typing import Dict, List
from tensorflow.keras.preprocessing.sequence import pad_sequences

DEFAULT_MODEL_NAME = "sentiment-model"
MAX_LEN = 50

parser = argparse.ArgumentParser(parents=[kfserving.kfserver.parser])
parser.add_argument(
    "--model_name",
    default=DEFAULT_MODEL_NAME,
    help="The name that the model is served under."
)
parser.add_argument(
    "--predictor_host",
    required=True,
    help="The URL for the model predict function"
)

args, _ = parser.parse_known_args()


class SentimentTransformer(kfserving.KFModel):
    def __init__(self, name: str, predictor_host: str):
        super().__init__(name)
        self.predictor_host = predictor_host
        self.ready = False

    def load(self):
        tokenizer_path = "/model/tokenizer.pkl"

        if not os.path.isfile(tokenizer_path):
            raise FileNotFoundError("Tokenizer not found at /model/tokenizer.pkl")

        with open(tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)

        self.ready = True
        print("Tokenizer loaded")

    def preprocess(self, inputs: Dict) -> Dict:
        text = inputs.get("text")
        if not text:
            raise ValueError("Missing 'text' field in request")

        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_LEN)

        return {
            "instances": padded.tolist()
        }


    def postprocess(self, inputs: Dict) -> Dict:
        """
        Model output: sigmoid → probability
        """
        prob = float(inputs["outputs"][0][0])
        label = "positive" if prob >= 0.5 else "negative"

        return {
            "probability": prob,
            "sentiment": label
        }


if __name__ == "__main__":
    transformer = SentimentTransformer(
        args.model_name,
        predictor_host=args.predictor_host
    )

    kfserver = kfserving.KFServer()
    kfserver.start(models=[transformer])
