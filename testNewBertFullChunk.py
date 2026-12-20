import random
import pandas as pd
import numpy as np
import re
import os
import gc
import time
import h5py
import json
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from matplotlib.patches import Patch
import torch
from torch import Tensor
from transformers import BertTokenizer, BertModel
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, GlobalMaxPooling1D, Dense, Dropout
from gensim.models import Word2Vec, FastText
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import LSTM, Bidirectional, Concatenate, Input
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
import optuna
import shap
import shap.maskers
from lime.lime_text import LimeTextExplainer
from alibi.explainers import AnchorText
import spacy
from scipy.stats import spearmanr

# Nepieciešamo NLTK valodu resursu lejupielāde
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

def FastTextPreprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    stemmed = [PorterStemmer().stem(token) for token in tokens if len(token) > 2]
    return ' '.join(stemmed)

def BertPreprocess(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    filtered = [token for token in tokens if token not in set(stopwords.words('english')) and len(token) > 2]
    return ' '.join(filtered)

def XAISimplePreprocess(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    filtered = [token for token in tokens if token not in set(stopwords.words('english')) and len(token) > 2]

    return ' '.join(filtered)

class XAIEvaluator:

    def __init__(self, model, predict_fake_news):
        self.model = model
        self.predict_fake_news = predict_fake_news

    def calculate_comprehensiveness(self, text, explanation, method):

        explanation = {key.strip(): value for key, value in explanation.items()}

        words = text.split()

        sorted_words = [word for word, _ in sorted(explanation.items(), key=lambda x: abs(x[1]), reverse=True)]

        print("Explanation weights for comprehensiveness:", explanation)
        print("Sorted words for comprehensiveness:", sorted_words)

        base_prediction = self.predict_fake_news([text])[0]

        if method == "LIME":
            base_score = base_prediction[1]
        else:
            base_score = base_prediction

        remaining_words = words.copy()
        result_drops = []

        for word in sorted_words:
            remaining_words = [x for x in remaining_words if x != word]

            if len(remaining_words) == 0:
                perturbed_text = "empty"
            else:
                perturbed_text = " ".join(remaining_words)

            perturbed_prediction = self.predict_fake_news([perturbed_text])[0]

            if method == "LIME":
                perturbed_score = perturbed_prediction[1]
            else:
                perturbed_score = perturbed_prediction

            result_drops.append(base_score - perturbed_score)
            # print("Perturbed text after removing", w, ":", perturbed_text)
            # print("Drop in score:", base_score - perturbed_score)

        comprehensiveness = sum(result_drops) / len(result_drops)
        print("Comprehensiveness done")
        return comprehensiveness

    def calculate_deletion_rank_correlation(self, text, explanation, method):
        explanation = {word.strip(): weight for word, weight in explanation.items()}
        base_pred = self.predict_fake_news([text])[0]
        print("explanation is: ", explanation)
        print("text is: ", text)
        feature_impacts = {}
        words = text.split()

        for word in set(words):
            perturbed_text = ' '.join([w for w in words if w != word])
            perturbed_pred = self.predict_fake_news([perturbed_text])[0]
            # print(f"Prediction without word {word}: {perturbed_pred}")

            if method == 'LIME':
                impact = abs(base_pred[1] - perturbed_pred[1])
            else:
                impact = abs(base_pred - perturbed_pred)

            # print(f"Impact of removing {word}: {impact}")
            feature_impacts[word] = impact

        explanation_weights = []
        prediction_impact_weights = []

        for word in set(words):
            explanation_weights.append(float(np.abs(explanation.get(word, 0))))
            prediction_impact_weights.append(float(np.abs(feature_impacts.get(word, 0))))

        rank_correlation, p_value = spearmanr(explanation_weights, prediction_impact_weights)
        print("Rank deletion done")
        return rank_correlation, p_value

    def calculate_identity_and_reliability(self, text, explain_function, runs=30, z=1.96):

        vectors = []
        print("Phase 1")
        for i in range(runs):
            explanation = explain_function(text)
            explanation = {word.strip(): float(weight) for word, weight in explanation.items()}
            vectors.append(explanation)
        print("Phase 2")
        vocabulary = set()
        for vector in vectors:
            vocabulary.update(vector.keys())
        print("Phase 3")
        matrix = np.array([[vector.get(word, 0.0) for word in vocabulary] for vector in vectors])
        print("Phase 4")
        similarities = []
        for i in range(len(matrix)):
            for j in range(i + 1, len(matrix)):

                vector_i = matrix[i]
                vector_j = matrix[j]

                if vector_i is None or vector_j is None:
                    continue

                if len(vector_i) == 0 or len(vector_j) == 0:
                    continue

                similarity = cosine_similarity(vector_i.reshape(1, -1), vector_j.reshape(1, -1))[0][0]
                similarities.append(similarity)

        identity = float(np.mean(similarities))

        standard_deviation = np.std(matrix, axis=0)
        interval_widths = 2 * z * standard_deviation / np.sqrt(runs)
        reliability = float(np.mean(interval_widths))
        print("Identity and reliability done")
        return identity, reliability

def load_dataset(dataset_name):
    if dataset_name == "LIAR":
        df = pd.read_csv("StartDatasets/LiarFullOnlyTF.csv")

        texts = df['text'].fillna('').astype(str).values
        labels = (
            df['label']
            .astype(str)
            .str.strip()
            .str.upper()
            .map({'FALSE': 0, 'TRUE': 1})
            .values
        )
    elif dataset_name == "WELFAKE":
        df = pd.read_csv("StartDatasets/WELFakeCleanUTF8.csv")

        df['label'] = (
            df['label']
            .astype(str)
            .str.strip()
            .map({'0': 0, '1': 1})
        )

        df = df.dropna(subset=['label'])  # remove unmapped labels

        texts = df['text'].fillna('').astype(str).values
        labels = df['label'].astype(int).values

    elif dataset_name == "WELFAKETTL":
        df = pd.read_csv("StartDatasets/WELFake_DatasetWithTitleUTF8.csv")

        df['label'] = (
            df['label']
            .astype(str)
            .str.strip()
            .map({'0': 0, '1': 1})
        )

        df = df.dropna(subset=['label'])  # remove unmapped labels

        texts = (df['title'].fillna('').astype(str) + ' ' +
                 df['text'].fillna('').astype(str)).values
        labels = df['label'].astype(int).values

    else:
        raise ValueError("Unknown dataset")

    print(f"{dataset_name} samples:", len(texts))
    print("Label distribution:", np.bincount(labels))
    print("Texts shape :", texts.shape)
    print("Labels shape:", labels.shape)

    return texts, labels

def extract_features_bert(texts):
    processed_texts = [BertPreprocess(t) for t in texts]

    embeddings_list = get_bert_embeddings(processed_texts, checkpoint_file="embeddings_checkpoint.npy")

    return embeddings_list

def split_overlapping(tensor, chunk_size, stride, minimal_chunk_length):
    step = chunk_size - stride
    result = [tensor[i: i + chunk_size] for i in range(0, len(tensor), step)]
    if len(result) > 1:
        result = [x for x in result if len(x) >= minimal_chunk_length]
    return result

def add_special_tokens_at_beginning_and_end(input_id_chunks, mask_chunks):
    for i in range(len(input_id_chunks)):
        input_id_chunks[i] = torch.cat([Tensor([101]), input_id_chunks[i], Tensor([102])])
        mask_chunks[i] = torch.cat([Tensor([1]), mask_chunks[i], Tensor([1])])

def add_padding_tokens(input_id_chunks, mask_chunks):
    for i in range(len(input_id_chunks)):
        pad_len = 512 - input_id_chunks[i].shape[0]
        if pad_len > 0:
            input_id_chunks[i] = torch.cat([input_id_chunks[i], Tensor([0] * pad_len)])
            mask_chunks[i] = torch.cat([mask_chunks[i], Tensor([0] * pad_len)])

def stack_tokens_from_all_chunks(input_id_chunks, mask_chunks):
    input_ids = torch.stack(input_id_chunks)
    attention_mask = torch.stack(mask_chunks)
    return input_ids.long(), attention_mask.int()

def transform_single_text(text, tokenizer, chunk_size = 510, stride = 51, minimal_chunk_length = 51):

    tokens = tokenizer(text, add_special_tokens=False, truncation=False, return_tensors='pt')
    input_id_list = tokens["input_ids"][0]
    attention_mask_list = tokens["attention_mask"][0]

    if len(input_id_list) <= chunk_size:
        input_id_chunks = [input_id_list]
        mask_chunks = [attention_mask_list]
    else:
        input_id_chunks = split_overlapping(input_id_list, chunk_size, stride, minimal_chunk_length)
        mask_chunks = split_overlapping(attention_mask_list, chunk_size, stride, minimal_chunk_length)

    add_special_tokens_at_beginning_and_end(input_id_chunks, mask_chunks)
    add_padding_tokens(input_id_chunks, mask_chunks)
    input_ids, attention_mask = stack_tokens_from_all_chunks(input_id_chunks, mask_chunks)
    return input_ids, attention_mask


def get_bert_embeddings(sentences, checkpoint_file="embeddings_checkpoint.npy"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased')
    model = model.to(device)
    model.eval()

    if os.path.exists(checkpoint_file):
        print(f"Resuming from checkpoint")
        checkpoint = np.load(checkpoint_file, allow_pickle=True).item()
        all_embeddings = checkpoint['embeddings']
        start_idx = checkpoint['start_idx']
        print(f"Resuming from sample {start_idx}/{len(sentences)}")
    else:
        all_embeddings = []
        start_idx = 0

    try:
        for i in range(start_idx, len(sentences)):
            text = sentences[i]

            tokens = tokenizer(text, add_special_tokens=False, truncation=False, return_tensors='pt')
            input_id_list = tokens["input_ids"][0]

            if len(input_id_list) <= 510:
                tokens = tokenizer([text], padding=True, truncation=True, max_length=512, return_tensors='pt')
                embedder = {key: val.to(device) for key, val in tokens.items()}

                with torch.no_grad():
                    outputs = model(**embedder)
                    cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                all_embeddings.append(cls_embedding)
            else:
                input_ids, attention_mask = transform_single_text(text, tokenizer, chunk_size=510, stride=51, minimal_chunk_length=10)

                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                with torch.no_grad():
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                all_embeddings.append(cls_embeddings)

            if (i + 1) % 100 == 0 or (i + 1) >= len(sentences):
                print(f"Processed {i + 1}/{len(sentences)} samples")

                checkpoint_data = {
                    'embeddings': all_embeddings,
                    'start_idx': i + 1
                }
                np.save(checkpoint_file, checkpoint_data)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
            print("Checkpoint removed")

        return all_embeddings

    except Exception as e:
        print(f"Error occurred: {e}")
        print(f"Progress saved in checkpoint: {checkpoint_file}")
        raise


class ChunkedSVM:

    def __init__(self):
        self.model = LinearSVC()

    def fit(self, embeddings_list, y):

        all_chunks = []
        all_labels = []

        for i, embedding in enumerate(embeddings_list):
            for chunk_embedding in embedding:
                all_chunks.append(chunk_embedding)
                all_labels.append(y[i])

        X_train = np.array(all_chunks)
        y_train = np.array(all_labels)

        print(f"Training on {len(all_chunks)} chunks from {len(embeddings_list)} samples")
        self.model.fit(X_train, y_train)

    def predict(self, embeddings_list):

        predictions = []

        for embedding in embeddings_list:
            chunk_decisions = self.model.decision_function(embedding)
            avg_decision = np.mean(chunk_decisions)
            predictions.append(1 if avg_decision > 0 else 0)

        return np.array(predictions)

    def decision_function(self, embeddings_list):

        decisions = []

        for embedding in embeddings_list:
            chunk_decisions = self.model.decision_function(embedding)
            avg_decision = np.mean(chunk_decisions)
            decisions.append(avg_decision)

        return np.array(decisions)

def extract_features_word2vec(texts, DATASET, min_count=1):

    processed_texts = [FastTextPreprocess(t) for t in texts]

    split_texts = [text.split() for text in processed_texts]

    print("Training Word2Vec model")
    if os.path.exists(f"word2vec_model_{DATASET}.model"):
        print("Loading existing Word2Vec model...")
        w2v_model = Word2Vec.load(f"word2vec_model_{DATASET}.model")
    else:
        w2v_model = Word2Vec(sentences=split_texts, vector_size=200, min_count=min_count, workers=4, epochs=35, sg = 1, window = 10, shrink_windows = True)
        w2v_model.save(f"word2vec_model_{DATASET}.model")

    return w2v_model, split_texts

def extract_features_fasttext(texts, DATASET, min_count=1):
    print("Number of texts for FastText", len(texts))
    processed_texts = [FastTextPreprocess(t) for t in texts]
    split_texts = [text.split() for text in processed_texts]

    model_path = f"fasttext_model_{DATASET}.model"
    if os.path.exists(model_path):
        print("Loading existing FastText model...")
        ft_model = FastText.load(model_path)
    else:
        print("Training FastText model...")
        ft_model = FastText(sentences=split_texts, vector_size=200, min_count=min_count, workers=4, epochs=35, sg=1, window=10, shrink_windows=True, min_n=4, max_n=5)
        ft_model.save(model_path)

    return ft_model, split_texts

def prepare_sequences(tokenized_texts, w2v_model):

    word2vec_idx = {word: idx + 1 for idx, word in enumerate(w2v_model.wv.index_to_key)}

    sequences = []
    for texts in tokenized_texts:
        sequence = [word2vec_idx.get(word, 0) for word in texts]
        sequences.append(sequence)

    lengths = [len(seq) for seq in sequences]

    max_length = np.load(f"fasttext_maxlen_{DATASET}.npy")
    padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post')

    vocabulary_size = len(word2vec_idx) + 1
    embedding_dim = w2v_model.wv.vector_size
    embedding_matrix = np.zeros((vocabulary_size, embedding_dim))

    for word, idx in word2vec_idx.items():
        embedding_matrix[idx] = w2v_model.wv[word]

    return padded_sequences, embedding_matrix, vocabulary_size

def pad_vector_sequences(sequences, max_length, embedding_dim):
    padded = []
    for seq in sequences:
        if len(seq) == 0:
            seq = [np.zeros(embedding_dim)]

        seq = np.array(seq)
        if len(seq) > max_length:
            seq = seq[:max_length]
        elif len(seq) < max_length:
            pad = np.zeros((max_length - len(seq), embedding_dim))
            seq = np.vstack([seq, pad])
        padded.append(seq)

    padded_sequences = np.array(padded)

    return padded_sequences

def prepare_fasttext_sequences_to_hdf5(tokenized_texts, ft_model, DATASET, batch_size=1000):
    embedding_dim = ft_model.wv.vector_size
    max_length = int(np.load(f"fasttext_maxlen_{DATASET}.npy"))
    n_samples = len(tokenized_texts)
    hdf5_path = f"E:/fasttext_embeddings_{DATASET}.h5"

    if os.path.exists(hdf5_path):
        print(f"HDF5 file already exists: {hdf5_path}")
        return hdf5_path, max_length, embedding_dim

    with h5py.File(hdf5_path, "w") as f:
        dataset = f.create_dataset(
            "sequences",
            shape=(n_samples, max_length, embedding_dim),
            dtype="float32",
            chunks=(min(batch_size, n_samples), max_length, embedding_dim)
        )

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_tokens = tokenized_texts[start:end]

            batch_seqs = []
            for tokens in batch_tokens:
                vecs = [ft_model.wv[word] for word in tokens if word in ft_model.wv]
                if len(vecs) == 0:
                    vecs = [np.zeros(embedding_dim)]
                vecs = np.array(vecs, dtype="float32")
                # Truncate or pad
                if len(vecs) > max_length:
                    vecs = vecs[:max_length]
                elif len(vecs) < max_length:
                    pad = np.zeros((max_length - len(vecs), embedding_dim), dtype="float32")
                    vecs = np.vstack([vecs, pad])
                batch_seqs.append(vecs)

            dataset[start:end] = np.array(batch_seqs, dtype="float32")
            print(f"  Saved {end}/{n_samples} samples", end="\r")

    print(f"\nSaved embeddings to {hdf5_path}")
    return hdf5_path, max_length, embedding_dim

class HDF5DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, hdf5_path, indices, labels, batch_size=32, shuffle=True):
        super().__init__()
        self.hdf5_path = hdf5_path
        self.indices = np.array(indices)
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, batch_idx):
        start = batch_idx * self.batch_size
        end = min((batch_idx + 1) * self.batch_size, len(self.indices))

        batch_indices = self.indices[start:end]  # global HDF5 positions → for reading x
        batch_labels = self.labels[start:end]  # local positions → for reading y

        sorted_order = np.argsort(batch_indices)
        sorted_indices = batch_indices[sorted_order]

        with h5py.File(self.hdf5_path, "r") as f:
            x = f["sequences"][sorted_indices]

        x = x[np.argsort(sorted_order)]
        return x, batch_labels

    def on_epoch_end(self):
        if self.shuffle:
            perm = np.random.permutation(len(self.indices))
            self.indices = self.indices[perm]
            self.labels = self.labels[perm]


# def prepare_fasttext_sequences(tokenized_texts, ft_model, DATASET):
#     embedding_dim = ft_model.wv.vector_size
#
#     sequences = []
#     for tokens in tokenized_texts:
#         vecs = [ft_model.wv[word] for word in tokens]
#         sequences.append(vecs)
#
#     lengths = [len(seq) for seq in sequences]
#     max_length = np.load(f"fasttext_maxlen_{DATASET}.npy")
#
#     padded_sequences = pad_vector_sequences(sequences, max_length, embedding_dim)
#
#     return padded_sequences, max_length, embedding_dim

def create_cnn_lstm_model(embedding_dimension, max_length, params):
    input_layer = Input(shape=(max_length, embedding_dimension))
    # embedding = Embedding(input_dim=vocabulary_size, output_dim=embedding_dimension, weights=[embedding_matrix], trainable=True)(input_layer)

    conv1 = Conv1D(filters=params["filters1"], kernel_size=3, activation='relu', name="conv1d_1")(input_layer)
    pool1 = GlobalMaxPooling1D()(conv1)

    conv2 = Conv1D(filters=params["filters2"], kernel_size=5, activation='relu', name="conv1d_2")(input_layer)
    pool2 = GlobalMaxPooling1D()(conv2)

    conv3 = Conv1D(filters=params["filters3"], kernel_size=7, activation='relu', name="conv1d_3")(input_layer)
    pool3 = GlobalMaxPooling1D()(conv3)

    lstm_out = Bidirectional(LSTM(params["lstm_units"]))(input_layer)

    concat = Concatenate()([pool1, pool2, pool3, lstm_out])

    dense1 = Dense(params["dense_units"], activation='relu')(concat)
    dropout1 = Dropout(params["dropout"])(dense1)

    output = Dense(1, activation='sigmoid')(dropout1)

    model = Model(inputs=input_layer, outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', 'precision', 'recall'])

    return model

def train_bert_svm(embeddings_list, labels, xai_texts, xai_labels, DATASET):
    start_time = time.time()
    if os.path.exists(f"SVM_BERT_model_{DATASET}.pkl"):
        print("Loading existing model...")
        final_model = joblib.load(f"SVM_BERT_model_{DATASET}.pkl")
        accuracy, precision, recall, f1, training_time, best_hyperparameters = None, None, None, None, None, None

    else:
        print("Training final model on full dataset for XAI...")

        train_idx, tune_idx = train_test_split(
            np.arange(len(embeddings_list)),
            test_size=0.15,
            stratify=labels,
            random_state=42
        )
        labels = np.array(labels)

        embeddings_tune = [embeddings_list[i] for i in tune_idx]
        labels_tune = labels[tune_idx]

        X_sub = np.vstack([emb for sample in embeddings_tune for emb in sample])
        y_sub = np.repeat(labels_tune, [len(sample) for sample in embeddings_tune])

        embeddings_train = [embeddings_list[i] for i in train_idx]
        labels_train = labels[train_idx]

        def objective(trial):
            C = trial.suggest_float("C", 1e-3, 10, log=True)
            tol = trial.suggest_float("tol", 1e-4, 1e-2, log=True)
            max_iter = trial.suggest_int("max_iter", 200, 300)

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            f1_scores = []

            for inner_train_idx, inner_val_idx in skf.split(X_sub, y_sub):
                X_train, X_val = X_sub[inner_train_idx], X_sub[inner_val_idx]
                y_train, y_val = y_sub[inner_train_idx], y_sub[inner_val_idx]

                model = LinearSVC(C=C, tol=tol, max_iter=max_iter)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                f1_scores.append(f1_score(y_val, y_pred))

            return np.mean(f1_scores)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=15, n_jobs=2)

        best_hyperparameters = study.best_params
        print("Best hyperparameters:", best_hyperparameters)

    #     final_model = ChunkedSVM()
    #     final_model.model = LinearSVC(**best_hyperparameters)
    #     final_model.fit(embeddings_train, labels_train)
    #
    #     k_fold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    #     accuracy, precision, recall, f1 = [], [], [], []
    #
    #     for final_train_idx, final_val_idx in k_fold.split(range(len(embeddings_train)), labels_train):
    #         x_train = [embeddings_train[i] for i in final_train_idx]
    #         x_test = [embeddings_train[i] for i in final_val_idx]
    #         y_train, y_test = labels_train[final_train_idx], labels_train[final_val_idx]
    #
    #         svm = ChunkedSVM()
    #         svm.model = LinearSVC(**best_hyperparameters)
    #         svm.fit(x_train, y_train)
    #
    #         y_pred = svm.predict(x_test)
    #
    #         accuracy.append(accuracy_score(y_test, y_pred))
    #         precision.append(precision_score(y_test, y_pred))
    #         recall.append(recall_score(y_test, y_pred))
    #         f1.append(f1_score(y_test, y_pred))
    #
    #     joblib.dump(final_model, f"SVM_BERT_model_{DATASET}.pkl")
    #     print("Model saved")
    #
    #     training_time = time.time() - start_time
    #
    #     print(f"Training time: {training_time:.2f} seconds")
    #
    # xai_texts = [XAISimplePreprocess(t) for t in xai_texts]
    # print("\n" + "=" * 60)
    # print("Starting SHAP Analysis")
    # print("=" * 60)
    # explain_bert_svm_shap(final_model.model, xai_texts, xai_labels, DATASET)
    #
    # print("\n" + "=" * 60)
    # print("Starting LIME Analysis")
    # print("=" * 60)
    # explain_bert_svm_lime(final_model.model, xai_texts, xai_labels, DATASET)
    #
    print("\n" + "=" * 60)
    print("Starting Anchors Analysis")
    print("=" * 60)
    explain_bert_svm_anchors(final_model.model, xai_texts, xai_labels, DATASET)

    return accuracy, precision, recall, f1, training_time, best_hyperparameters


def explain_bert_svm_shap(model, xai_texts, xai_labels, DATASET):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model = BertModel.from_pretrained('bert-base-uncased')
    bert_model = bert_model.to(device)
    bert_model.eval()

    def predict_for_shap(text_list):
        all_predictions = []

        for text in text_list:
            text = BertPreprocess(text)
            tokens = tokenizer(text, add_special_tokens=False, truncation=False, return_tensors='pt')
            input_id_list = tokens["input_ids"][0]

            if len(input_id_list) <= 510:
                embedder = tokenizer(
                    [text],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                embedder = {key: val.to(device) for key, val in embedder.items()}

                with torch.no_grad():
                    embedded_texts = bert_model(**embedder)
                    cls_embedding = embedded_texts.last_hidden_state[:, 0, :].cpu().numpy()

                prediction = model.decision_function(cls_embedding)[0]
            else:
                input_ids, attention_mask = transform_single_text(
                    text,
                    tokenizer,
                    chunk_size=510,
                    stride=51,
                    minimal_chunk_length=10
                )

                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                with torch.no_grad():
                    outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                    cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                chunk_predictions = model.decision_function(cls_embeddings)
                prediction = np.mean(chunk_predictions)

            all_predictions.append(prediction)

        predictions = np.array(all_predictions)
        # print("Raw model outputs (decision function):", predictions)
        probabilities = 1 / (1 + np.exp(-predictions))
        # print("Predicted probabilities for REAL class:", probabilities)
        return probabilities

    masker = shap.maskers.Text(tokenizer=r"\W+")
    explainer = shap.Explainer(predict_for_shap, masker=masker)

    avg_comprehensiveness = []
    avg_correlation = []
    p_values = []
    avg_identity = []
    avg_reliability = []
    avg_time_per_text = []
    avg_time_per_eval_text = []

    results = []
    for idx, text in enumerate(xai_texts):
        print(f"\n--- Sample {idx + 1} ---")
        print("Text without anything: ", text)
        print(f"Original text: {text[:200]}...")

        predicted_probability = predict_for_shap([text])[0]
        prediction_label = int(predicted_probability > 0.5)
        prediction_text = "REAL" if prediction_label == 1 else "FAKE"

        print(
            f"Prediction: {prediction_label} ({prediction_text}) (probabilities: FAKE={1 - predicted_probability:.4f}, REAL = {predicted_probability:.4f})")

        start_time = time.time()
        shap_weights = explainer([text], max_evals=1000)
        end_time = time.time()
        avg_time_per_text.append(end_time - start_time)

        tokens = shap_weights[0].data
        weights = shap_weights[0].values

        sorted_indices = np.argsort(np.abs(weights))[::-1][:10]
        top_tokens = [tokens[i] for i in sorted_indices]
        top_weights = [weights[i] for i in sorted_indices]

        print(f"\nTop 10 most important tokens:")
        print(f"{'Rank':<5} {'Word':<20} {'Weight':<12} {'Effect'}")
        print("-" * 55)
        for i, (token, weight) in enumerate(zip(top_tokens, top_weights), 1):
            effect = "→ FAKE" if weight < 0 else "→ REAL"
            print(f"{i:<5} {token:<30} {weight:+.6f}   {effect}")

        plt.figure(figsize=(12, 8))

        colors = ['#ff4444' if w < 0 else '#44ff44' for w in top_weights]
        y_pos = range(len(top_tokens))

        plt.barh(
            y_pos,
            top_weights,
            color=colors,
            alpha=0.7,
            edgecolor='black'
        )

        plt.yticks(y_pos, top_tokens, fontsize=10)
        plt.xlabel('Token Weight', fontsize=12, fontweight='bold')

        plt.title(
            f'SHAP token importance (BERT+SVM)\n'
            f'Predicted: {prediction_label} ({prediction_text}) (FAKE: {1 - predicted_probability:.3f}, REAL: {predicted_probability:.3f})',
            fontsize=14,
            fontweight='bold',
            pad=20
        )

        plt.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
        plt.grid(axis='x', alpha=0.3, linestyle='--')

        legend_elements = [
            Patch(facecolor='#44ff44', alpha=0.7, label='Supports REAL'),
            Patch(facecolor='#ff4444', alpha=0.7, label='Supports FAKE')
        ]
        plt.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(
            f'XAI/SHAP/shap_bert_svm_bar_{idx + 1}_{DATASET}.png',
            dpi=200,
            bbox_inches='tight'
        )
        plt.close()

        print(f"\nSaved bar plot: shap_bert_svm_bar_{idx + 1}_{DATASET}.png\n")

        def shap_explain_single(text):
            shap_values = explainer([text], max_evals=1000)
            tokens = shap_values[0].data
            weights = shap_values[0].values
            return {t: float(w) for t, w in zip(tokens, weights)}

        shap_evaluator = XAIEvaluator(model, predict_for_shap)

        explanation_weights = {token: float(weight) for token, weight in zip(tokens, weights)}

        start_evaluation_time = time.time()
        comprehensiveness = shap_evaluator.calculate_comprehensiveness(text=text, explanation=explanation_weights, method="SHAP")
        rank_correlation, p_value = shap_evaluator.calculate_deletion_rank_correlation(text=text, explanation=explanation_weights, method="SHAP")
        identity, reliability = shap_evaluator.calculate_identity_and_reliability(text=text, explain_function=shap_explain_single)
        end_evaluation_time = time.time()

        results.append({
            "actual_text": text,
            "actual_label": xai_labels[idx],
            "predicted_label": prediction_label,
            "predicted_probability_real": round(predicted_probability, 6),
            "explanation_weights": json.dumps(explanation_weights),  # full explanation as JSON
            "comprehensiveness": comprehensiveness,
            "rank_correlation": rank_correlation,
            "p_value": p_value,
            "identity": identity,
            "reliability": reliability,
            "explanation_time_sec": round(end_time - start_time, 4),
            "evaluation_time_sec": round(end_evaluation_time - start_evaluation_time, 4)
        })

        avg_comprehensiveness.append(comprehensiveness)
        avg_correlation.append(rank_correlation)
        p_values.append(p_value)
        avg_identity.append(identity)
        avg_reliability.append(reliability)
        avg_time_per_eval_text.append(end_evaluation_time - start_evaluation_time)

        print("Comprehensiveness:", comprehensiveness)
        print("Correlation:", rank_correlation)
        print("P-value:", p_value)
        print("Identity:", identity)
        print("Reliability:", reliability)
        print("Time taken:", end_time - start_time, "seconds")
        print("Evaluation time taken:", end_evaluation_time - start_evaluation_time, "seconds")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    filename = f"XAI/SHAP/_main_results_/BERT_SHAP_{DATASET}.xlsx"

    p_values = np.array(p_values)
    significant_p_values = np.sum(p_values < 0.05)
    correlation_percentage = (significant_p_values / len(p_values)) * 100

    df_samples = pd.DataFrame(results)
    df_avg = pd.DataFrame({
        "Metric": [
            "Comprehensiveness",
            "Rank Correlation",
            "Identity",
            "Reliability",
            "Explanation Time (s)",
            "Evaluation Time (s)",
            "Significant p<0.05 (%)"
        ],
        "Average": [
            np.mean(avg_comprehensiveness),
            np.mean(avg_correlation),
            np.mean(avg_identity),
            np.mean(avg_reliability),
            np.mean(avg_time_per_text),
            np.mean(avg_time_per_eval_text),
            correlation_percentage
        ]
    })

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_samples.to_excel(writer, sheet_name="Per_Sample_Results", index=False)
        df_avg.to_excel(writer, sheet_name="Average_Metrics", index=False)

    print("\nAverage Comprehensiveness:", np.mean(avg_comprehensiveness))
    print("Average Correlation:", np.mean(avg_correlation))
    print(f"Number of explanations with p-value < 0.05 (significant correlation): {significant_p_values} or in percents: {correlation_percentage:.2f}%")
    print("Average Identity:", np.mean(avg_identity))
    print("Average Reliability:", np.mean(avg_reliability))
    print("Average SHAP time:", np.mean(avg_time_per_text), "seconds")
    print("Average SHAP evaluation time:", np.mean(avg_time_per_eval_text), "seconds")

    return 0


def explain_bert_svm_lime(model, xai_texts, xai_labels, DATASET, class_names=('FAKE', 'REAL')):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model = BertModel.from_pretrained('bert-base-uncased')
    bert_model = bert_model.to(device)
    bert_model.eval()

    def predict_for_lime(text_list):
        all_probabilities = []

        for text in text_list:
            # Tokenize to check length
            tokens = tokenizer(text, add_special_tokens=False, truncation=False, return_tensors='pt')
            input_id_list = tokens["input_ids"][0]

            # If text fits in one chunk, process normally
            if len(input_id_list) <= 510:
                embedder = tokenizer([text], padding=True, truncation=True, max_length=512, return_tensors='pt')
                embedder = {key: val.to(device) for key, val in embedder.items()}

                with torch.no_grad():
                    embedded_texts = bert_model(**embedder)
                    cls_embedding = embedded_texts.last_hidden_state[:, 0, :].cpu().numpy()

                decision = model.decision_function(cls_embedding)[0]
            else:
                input_ids, attention_mask = transform_single_text(text, tokenizer, chunk_size=510, stride=51, minimal_chunk_length=10)

                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                with torch.no_grad():
                    outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                    cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                chunk_decisions = model.decision_function(cls_embeddings)
                decision = np.mean(chunk_decisions)

            probability_real = 1 / (1 + np.exp(-decision))
            probability_fake = 1 - probability_real
            all_probabilities.append([probability_fake, probability_real])

        return np.array(all_probabilities)

    explainer = LimeTextExplainer(class_names=class_names)

    avg_comprehensiveness = []
    avg_correlation = []
    p_values = []
    avg_identity = []
    avg_reliability = []
    avg_time_per_text = []
    avg_time_per_eval_text = []

    results = []
    for idx, text in enumerate(xai_texts):

        print(f"\n--- Sample {idx + 1} ---")
        print(f"Original text: {text[:200]}...")

        predicted_probability = predict_for_lime([text])[0]
        prediction_label = int(np.argmax(predicted_probability))
        prediction_text = class_names[np.argmax(predicted_probability)]

        print(
            f"Prediction: {prediction_label} ({prediction_text}) (probabilities: FAKE={predicted_probability[0]:.4f}, REAL={predicted_probability[1]:.4f})")

        start_time = time.time()
        explanations = explainer.explain_instance(text, predict_for_lime, num_features=len(text.split()), num_samples=1000)
        end_time = time.time()
        avg_time_per_text.append(end_time - start_time)

        explanation_weights = dict(explanations.as_list())
        top_10_features = sorted(explanation_weights.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
        print("Full features:", explanation_weights)
        print("Feature importance (top 10):", top_10_features)

        print(f"\nTop 10 most important words:")
        print(f"{'Rank':<5} {'Word':<30} {'Weight':<12} {'Effect'}")
        print("-" * 70)
        for i, (token, weight) in enumerate(top_10_features, 1):
            effect = "→ REAL" if weight > 0 else "→ FAKE"
            print(f"{i:<5} {token:<30} {weight:+.6f}   {effect}")

        html_file = f'XAI/LIME/HTML/lime_bert_svm_{idx + 1}_{DATASET}.html'
        explanations.save_to_file(html_file)
        print(f"\nSaved HTML explanation: {html_file}")

        top_10_words = [f[0] for f in top_10_features]
        top_10_weights = [f[1] for f in top_10_features]

        plt.figure(figsize=(12, 8))
        colors = ['#ff4444' if w < 0 else '#44ff44' for w in top_10_weights]
        y_pos = range(len(top_10_words))

        plt.barh(y_pos, top_10_weights, color=colors, alpha=0.7, edgecolor='black')
        plt.yticks(y_pos, top_10_words, fontsize=10)
        plt.xlabel('Token Weight', fontsize=12, fontweight='bold')
        plt.title(
            f'LIME token importance (BERT+SVM)\n'
            f'Predicted: {prediction_label} ({prediction_text}) (FAKE: {predicted_probability[0]:.3f}, REAL: {predicted_probability[1]:.3f})',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        plt.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
        plt.grid(axis='x', alpha=0.3, linestyle='--')

        legend_elements = [
            Patch(facecolor='#44ff44', alpha=0.7, label='Supports REAL'),
            Patch(facecolor='#ff4444', alpha=0.7, label='Supports FAKE')
        ]
        plt.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(f'XAI/LIME/lime_bert_svm_bar_{idx + 1}_{DATASET}.png', dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Saved bar plot: lime_bert_svm_bar_{idx + 1}_{DATASET}.png")

        def lime_explain_single(text):
            explanation = explainer.explain_instance(text, predict_for_lime, num_features=len(text.split()),num_samples=1000)
            return dict(explanation.as_list())

        lime_evaluator = XAIEvaluator(model, predict_for_lime)
        start_evaluation_time = time.time()
        comprehensiveness = lime_evaluator.calculate_comprehensiveness(text=text, explanation=explanation_weights, method="LIME")
        rank_correlation, p_value = lime_evaluator.calculate_deletion_rank_correlation(text=text, explanation=explanation_weights, method="LIME")
        identity, reliability = lime_evaluator.calculate_identity_and_reliability(text=text, explain_function=lime_explain_single)
        end_evaluation_time = time.time()

        results.append({
            "actual_text": text,
            "actual_label": xai_labels[idx],
            "predicted_label": prediction_label,
            "predicted_probability_real": round(predicted_probability[1], 6),
            "explanation_weights": json.dumps(explanation_weights),
            "comprehensiveness": comprehensiveness,
            "rank_correlation": rank_correlation,
            "p_value": p_value,
            "identity": identity,
            "reliability": reliability,
            "explanation_time_sec": round(end_time - start_time, 4),
            "evaluation_time_sec": round(end_evaluation_time - start_evaluation_time, 4)
        })

        avg_comprehensiveness.append(comprehensiveness)
        avg_correlation.append(rank_correlation)
        p_values.append(p_value)
        avg_identity.append(identity)
        avg_reliability.append(reliability)
        avg_time_per_eval_text.append(end_evaluation_time - start_evaluation_time)

        print("Comprehensiveness:", comprehensiveness)
        print("Correlation:", rank_correlation)
        print("P-value:", p_value)
        print("Identity:", identity)
        print("Reliability:", reliability)
        print("Time taken:", end_time - start_time, "seconds")
        print("Evaluation time taken:", end_evaluation_time - start_evaluation_time, "seconds")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    filename = f"XAI/LIME/_main_results_/BERT_LIME_{DATASET}.xlsx"

    p_values = np.array(p_values)
    significant_p_values = np.sum(p_values < 0.05)
    correlation_percentage = (significant_p_values / len(p_values)) * 100

    df_samples = pd.DataFrame(results)
    df_avg = pd.DataFrame({
        "Metric": [
            "Comprehensiveness",
            "Rank Correlation",
            "Identity",
            "Reliability",
            "Explanation Time (s)",
            "Evaluation Time (s)",
            "Significant p<0.05 (%)"
        ],
        "Average": [
            np.mean(avg_comprehensiveness),
            np.mean(avg_correlation),
            np.mean(avg_identity),
            np.mean(avg_reliability),
            np.mean(avg_time_per_text),
            np.mean(avg_time_per_eval_text),
            correlation_percentage
        ]
    })

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_samples.to_excel(writer, sheet_name="Per_Sample_Results", index=False)
        df_avg.to_excel(writer, sheet_name="Average_Metrics", index=False)

    print("\nAverage Comprehensiveness:", np.mean(avg_comprehensiveness))
    print("Average Correlation:", np.mean(avg_correlation))
    print(f"Number of explanations with p-value < 0.05 (significant correlation): {significant_p_values} or in percents: {correlation_percentage:.2f}%")
    print("Average Identity:", np.mean(avg_identity))
    print("Average Reliability:", np.mean(avg_reliability))
    print("Average LIME time:", np.mean(avg_time_per_text), "seconds")
    print("Average LIME evaluation time:", np.mean(avg_time_per_eval_text), "seconds")
    return 0


def explain_bert_svm_anchors(model, xai_texts, xai_labels, DATASET, class_names=('FAKE', 'REAL')):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model = BertModel.from_pretrained('bert-base-uncased').to(device)
    bert_model.eval()

    def predict_for_anchor(text_list):
        all_predictions = []

        for text in text_list:
            # Tokenize to check length
            tokens = tokenizer(text, add_special_tokens=False, truncation=False, return_tensors='pt')
            input_id_list = tokens["input_ids"][0]

            # If text fits in one chunk, process normally
            if len(input_id_list) <= 510:
                embedder = tokenizer(text, truncation=True, padding=True, max_length=512, return_tensors='pt')
                embedder = {k: v.to(device) for k, v in embedder.items()}
                with torch.no_grad():
                    embedded_texts = bert_model(**embedder)
                    cls_emb = embedded_texts.last_hidden_state[:, 0, :].cpu().numpy()[0]

                prediction = model.predict([cls_emb])[0]
            else:
                # Text is too long, need to chunk
                input_ids, attention_mask = transform_single_text(text, tokenizer, chunk_size=510, stride=51, minimal_chunk_length=10)

                # Move to device
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                # Get embeddings for all chunks
                with torch.no_grad():
                    outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
                    cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                # Get predictions for each chunk and use majority voting
                chunk_decisions = model.decision_function(cls_embeddings)
                decision = np.mean(chunk_decisions)
                prediction = 1 if decision > 0 else 0

            all_predictions.append(prediction)

        return np.array(all_predictions)

    nlp = spacy.load("en_core_web_sm")

    explainer = AnchorText(predictor=predict_for_anchor, nlp=nlp)

    avg_precision = []
    avg_coverage = []
    avg_identity = []
    avg_reliability = []
    avg_time_per_text = []
    avg_time_per_eval_text = []

    results = []
    for idx, text in enumerate(xai_texts):

        print(f"\n--- Sample {idx + 1} ---")

        prediction_label = predict_for_anchor([text])[0]
        prediction_text = class_names[prediction_label]

        start_time = time.time()
        explanation = explainer.explain(text, threshold=0.90, max_anchor_size=max(int(len(text.split()) / 3), 2), coverage_samples=1000)
        end_time = time.time()
        avg_time_per_text.append(end_time - start_time)

        anchors = explanation.data.get('anchor', [])
        anchor_precision = explanation.data.get('precision', None)
        anchor_coverage = explanation.data.get('coverage', None)

        print(f"Original text: {text[:200]}...")
        print(f"Prediction: {prediction_label} ({prediction_text})")

        if anchors:
            if isinstance(anchor_precision, np.ndarray):
                anchor_precision = float(anchor_precision[0])
            if isinstance(anchor_coverage, np.ndarray):
                anchor_coverage = float(anchor_coverage[0])
            print(f"Anchor: {' AND '.join(anchors)}")
            print(f"Fidelity (Precision): {anchor_precision:.4f}")
            print(f"Coverage: {anchor_coverage:.4f}")
        else:
            print("Anchor: No anchor found that satisfies the precision threshold")
            anchor_precision = 0.0
            anchor_coverage = 0.0

        output_file = f"XAI/Anchors/anchors_bert_svm_{idx + 1}_{DATASET}.txt"

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"Text:\n{text}\n\n")
            f.write(f"Prediction: {prediction_label} ({prediction_text})\n\n")

            if anchors:
                f.write("Anchor rule/s:\n")
                f.write(f"IF {' AND '.join(anchors)}\n")
                f.write(f"THEN prediction is: {prediction_text}\n\n")
                f.write(f"Precision: {anchor_precision:.4f}\n")
                f.write(f"Coverage: {anchor_coverage:.4f}\n")
                visualize_anchor_explanation(text, explanation, prediction_text, idx, DATASET, "bert_svm")
            else:
                f.write("No anchor rule found that satisfies the precision threshold.\n")

        print(f"Saved explanation: {output_file}")

        def anchor_explain_single(text):
            exp = explainer.explain(text, threshold=0.9, max_anchor_size=max(int(len(text.split()) / 3), 2), coverage_samples=1000)
            anchors = exp.data.get("anchor", [])
            return {w: 1.0 for w in anchors}

        anchor_evaluator = XAIEvaluator(model, predict_for_anchor)

        start_eval_time = time.time()
        identity, reliability = anchor_evaluator.calculate_identity_and_reliability(text=text, explain_function=anchor_explain_single)
        identity = float(identity) if identity is not None else 0.0
        reliability = float(reliability) if reliability is not None else 0.0
        end_eval_time = time.time()

        results.append({
            "actual_text": text,
            "actual_label": xai_labels[idx],
            "predicted_label": prediction_label,
            "predicted_text": prediction_text,
            "anchor_rule": " AND ".join(anchors) if anchors else "No anchor found",
            "precision": anchor_precision,
            "coverage": anchor_coverage,
            "identity": identity,
            "reliability": reliability,
            "explanation_time_sec": round(end_time - start_time, 4),
            "evaluation_time_sec": round(end_eval_time - start_eval_time, 4)
        })

        avg_precision.append(anchor_precision)
        avg_coverage.append(anchor_coverage)
        avg_identity.append(identity)
        avg_reliability.append(reliability)
        avg_time_per_eval_text.append(end_eval_time - start_eval_time)

        print(f"Fidelity (Precision): {anchor_precision:.4f}")
        print(f"Coverage: {anchor_coverage:.4f}")
        print("Identity:", identity)
        print("Reliability:", reliability)
        print("Time taken:", end_time - start_time, "seconds")
        print("Evaluation time taken:", end_eval_time - start_eval_time, "seconds")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    filename = f"XAI/Anchors/_main_results_/BERT_Anchors_{DATASET}.xlsx"

    df_samples = pd.DataFrame(results)

    df_avg = pd.DataFrame({
        "Metric": [
            "Precision (Fidelity)",
            "Coverage",
            "Identity",
            "Reliability",
            "Explanation Time (s)",
            "Evaluation Time (s)"
        ],
        "Average": [
            np.mean(avg_precision),
            np.mean(avg_coverage),
            np.mean(avg_identity),
            np.mean(avg_reliability),
            np.mean(avg_time_per_text),
            np.mean(avg_time_per_eval_text)
        ]
    })

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_samples.to_excel(writer, sheet_name="Per_Sample_Results", index=False)
        df_avg.to_excel(writer, sheet_name="Average_Metrics", index=False)

    print("\nAverage precision:", np.mean(avg_precision))
    print("Average coverage:", np.mean(avg_coverage))
    print("Average identity:", np.mean(avg_identity))
    print("Average reliability:", np.mean(avg_reliability))
    print("Average Anchors time:", np.mean(avg_time_per_text), "seconds")
    print("Average Anchors evaluation time:", np.mean(avg_time_per_eval_text), "seconds")

    return 0

def train_w2v_cnn_lstm(texts, labels, xai_texts, xai_labels, DATASET):
    if os.path.exists(f"CNN_LSTM_{DATASET}.keras"):
        print("Loading existing model...")
        max_length = np.load(f"fasttext_maxlen_{DATASET}.npy")
        fast_text = FastText.load(f"fasttext_model_{DATASET}.model")
        final_model = tf.keras.models.load_model(f"CNN_LSTM_{DATASET}.keras")
        accuracy, precision, recall, f1, training_time, best_hyperparameters, embedding_time = None, None, None, None, None, None, None


    else:

        start_time = time.time()

        if os.path.exists(f"E:/fasttext_embeddings_{DATASET}.h5") and os.path.exists(f"fasttext_model_{DATASET}.model"):

            print("Loading existing FastText model and HDF5 embeddings...")

            fast_text = FastText.load(f"fasttext_model_{DATASET}.model")

            embedding_dimension = fast_text.wv.vector_size

            max_length = int(np.load(f"fasttext_maxlen_{DATASET}.npy"))

            hdf5_path = f"E:/fasttext_embeddings_{DATASET}.h5"

            embedding_time = None

        else:

            fast_text, tokenized_texts = extract_features_fasttext(texts, DATASET)

            embedding_time = time.time() - start_time

            print("Embedding time:", embedding_time, "seconds")

            hdf5_path, max_length, embedding_dimension = prepare_fasttext_sequences_to_hdf5(

                tokenized_texts, fast_text, DATASET

            )

        labels = np.array(labels)
        all_indices = np.arange(len(labels))

        train_idx, tune_idx = train_test_split(
            all_indices, test_size=0.15, stratify=labels, random_state=42
        )

        # np.save(f"fasttext_maxlen_{DATASET}.npy", max_length)
        # embedding_dimension = word2vec.wv.vector_size

        def objective(trial):
            params = {
                "filters1": trial.suggest_categorical("filters1", [64, 128, 256]),
                "filters2": trial.suggest_categorical("filters2", [64, 128, 256]),
                "filters3": trial.suggest_categorical("filters3", [64, 128, 256]),
                "lstm_units": trial.suggest_categorical("lstm_units", [64, 128, 256]),
                "dense_units": trial.suggest_categorical("dense_units", [64, 128, 256]),
                "dropout": trial.suggest_float("dropout", 0.2, 0.6)
            }

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            f1_scores = []

            for inner_train_idx, inner_val_idx in skf.split(tune_idx, labels[tune_idx]):
                # Split inner_train further: 90% actual train, 10% for early stopping
                inner_train_split, inner_es_split = train_test_split(inner_train_idx, test_size=0.1, stratify=labels[tune_idx[inner_train_idx]], random_state=42)

                inner_train_set = HDF5DataGenerator(hdf5_path, tune_idx[inner_train_split], labels[tune_idx[inner_train_split]])
                inner_es_set = HDF5DataGenerator(hdf5_path, tune_idx[inner_es_split], labels[tune_idx[inner_es_split]], shuffle=False)
                inner_val_set = HDF5DataGenerator(hdf5_path, tune_idx[inner_val_idx], labels[tune_idx[inner_val_idx]], shuffle=False)

                model = create_cnn_lstm_model(embedding_dimension, max_length, params)
                early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)

                model.fit(inner_train_set, validation_data=inner_es_set, epochs=5, callbacks=[early_stop], verbose=1)

                y_pred = (model.predict(inner_val_set) > 0.5).astype(int).flatten()
                f1_scores.append(f1_score(labels[tune_idx[inner_val_idx]], y_pred))

            return np.mean(f1_scores)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=15, n_jobs=1)
        best_hyperparameters = study.best_params

        print("Best params:", best_hyperparameters)

        final_model = create_cnn_lstm_model(embedding_dimension, max_length, best_hyperparameters)

        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        val_size = int(0.1 * len(train_idx))
        final_train_idx, final_val_idx = train_idx[val_size:], train_idx[:val_size]

        train_gen = HDF5DataGenerator(hdf5_path, final_train_idx, labels[final_train_idx])
        val_gen = HDF5DataGenerator(hdf5_path, final_val_idx, labels[final_val_idx], shuffle=False)

        history = final_model.fit(train_gen, validation_data=val_gen, epochs=30, callbacks=[early_stop], verbose=1)

        plt.figure()
        plt.plot(history.history['loss'], label='train_loss')
        plt.plot(history.history['val_loss'], label='val_loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title(f'Loss over epochs CNN+LSTM ({DATASET})')
        plt.savefig(f'ModelResults/loss_plot_{DATASET}.png', dpi=300, bbox_inches='tight')
        plt.close()

        plt.figure()
        plt.plot(history.history['accuracy'], label='train_accuracy')
        plt.plot(history.history['val_accuracy'], label='val_accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title(f'Accuracy over epochs CNN+LSTM ({DATASET})')
        plt.savefig(f'ModelResults/accuracy_plot_{DATASET}.png', dpi=300, bbox_inches='tight')
        plt.close()

        final_model.save(f"CNN_LSTM_{DATASET}.keras")
        print("Model saved")

        k_fold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        accuracy, precision, recall, f1 = [], [], [], []

        for fold, (fold_train_idx, fold_test_idx) in enumerate(k_fold.split(range(len(train_idx)), labels[train_idx]),1):
            print(f"\nFold {fold}/10")

            global_train = train_idx[fold_train_idx]
            global_test = train_idx[fold_test_idx]

            # Split train further for early stopping
            global_train_fit, global_train_es = train_test_split(global_train, test_size=0.1, stratify=labels[global_train], random_state=42)

            fold_train_gen = HDF5DataGenerator(hdf5_path, global_train_fit, labels[global_train_fit])
            fold_es_gen = HDF5DataGenerator(hdf5_path, global_train_es, labels[global_train_es], shuffle=False)
            fold_test_gen = HDF5DataGenerator(hdf5_path, global_test, labels[global_test], shuffle=False)

            model = create_cnn_lstm_model(embedding_dimension, max_length, best_hyperparameters)
            early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

            model.fit(fold_train_gen, validation_data=fold_es_gen, epochs=30, callbacks=[early_stop], verbose=1)

            y_pred = (model.predict(fold_test_gen) > 0.5).astype(int).flatten()
            y_true = labels[global_test]

            cm = confusion_matrix(y_true, y_pred)
            print(f"Confusion matrix for fold {fold}:")
            print(cm)

            accuracy.append(accuracy_score(y_true, y_pred))
            precision.append(precision_score(y_true, y_pred))
            recall.append(recall_score(y_true, y_pred))
            f1.append(f1_score(y_true, y_pred))

            print(f"Fold {fold} - Acc: {accuracy[-1]:.4f}, F1: {f1[-1]:.4f}")

        training_time = time.time() - start_time

    xai_texts = [XAISimplePreprocess(t) for t in xai_texts]
    # print("\n" + "=" * 60)
    # print("Starting SHAP Analysis")
    # print("=" * 60)
    # explain_w2v_cnn_lstm_shap(final_model, xai_texts, xai_labels, fast_text, max_length, DATASET)
    #
    # print("\n" + "=" * 60)
    # print("Starting LIME Analysis")
    # print("=" * 60)
    # explain_w2v_cnn_lstm_lime(final_model, xai_texts, xai_labels, fast_text, max_length, DATASET)

    print("\n" + "=" * 60)
    print("Starting Anchors Analysis")
    print("=" * 60)
    explain_w2v_cnn_lstm_anchors(final_model, xai_texts, xai_labels, fast_text, max_length, DATASET)


    return accuracy, precision, recall, f1, training_time, best_hyperparameters, embedding_time

def explain_w2v_cnn_lstm_shap(model, xai_texts, xai_labels, fast_text, max_length, DATASET):

    def predict_for_shap(text_list):
        sequences = []
        for text in text_list:
            tokens = FastTextPreprocess(text).split()
            vecs = [fast_text.wv[word] for word in tokens]  # OOV = auto subword!
            sequences.append(vecs)

        padded_sequences = pad_vector_sequences(sequences, max_length, fast_text.wv.vector_size)

        prediction = model.predict(padded_sequences, verbose=0).flatten()
        return prediction

    masker = shap.maskers.Text(tokenizer=r"\W+")
    explainer = shap.Explainer(predict_for_shap, masker)

    avg_comprehensiveness = []
    avg_correlation = []
    p_values = []
    avg_identity = []
    avg_reliability = []
    avg_time_per_text = []
    avg_time_per_eval_text = []

    results = []
    for idx, text in enumerate(xai_texts):
        print(f"\n--- Sample {idx + 1} ---")
        print(f"Original text: {text}")

        predicted_probability = predict_for_shap([text])[0]
        prediction_label = int(predicted_probability > 0.5)
        prediction_text = "REAL" if prediction_label == 1 else "FAKE"

        print(f"Prediction: {prediction_label} ({prediction_text}) (REAL={predicted_probability:.4f}, FAKE={1 - predicted_probability:.4f})")

        start_time = time.time()
        shap_weights = explainer([text], max_evals=1000)
        end_time = time.time()
        avg_time_per_text.append(end_time - start_time)

        tokens = shap_weights[0].data
        weights = shap_weights[0].values

        sorted_indices = np.argsort(np.abs(weights))[::-1][:10]
        top_tokens = [tokens[i] for i in sorted_indices]
        top_weights = weights[sorted_indices]

        print(f"\nTop 10 most important tokens:")
        print(f"{'Rank':<5} {'Word':<25} {'Weight':<12} {'Effect'}")
        print("-" * 60)
        for i, (token, weight) in enumerate(zip(top_tokens, top_weights), 1):
            effect = "→ REAL" if weight > 0 else "→ FAKE"
            print(f"{i:<5} {token:<25} {weight:+.6f}   {effect}")

        plt.figure(figsize=(12, 8))

        colors = ['#ff4444' if w < 0 else '#44ff44' for w in top_weights]
        y_pos = range(len(top_tokens))

        plt.barh(
            y_pos,
            top_weights,
            color=colors,
            alpha=0.7,
            edgecolor='black'
        )

        plt.yticks(y_pos, top_tokens, fontsize=10)
        plt.xlabel('Token Weight', fontsize=12, fontweight='bold')

        plt.title(
            f'SHAP token importance (W2V+CNN+LSTM)\n'
            f'Predicted: {prediction_label} ({prediction_text}) (FAKE: {1 - predicted_probability:.3f}, REAL: {predicted_probability:.3f})',
            fontsize=14,
            fontweight='bold',
            pad=20
        )

        plt.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
        plt.grid(axis='x', alpha=0.3, linestyle='--')

        legend_elements = [
            Patch(facecolor='#44ff44', alpha=0.7, label='Supports REAL'),
            Patch(facecolor='#ff4444', alpha=0.7, label='Supports FAKE')
        ]
        plt.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(
            f'XAI/SHAP/shap_w2v_cnn_lstm_bar_{idx + 1}_{DATASET}.png',
            dpi=200,
            bbox_inches='tight'
        )
        plt.close()
        print(f"\nSaved bar plot: shap_w2v_cnn_lstm_{idx + 1}_{DATASET}.png")

        def shap_explain_single(text):
            shap_values = explainer([text], max_evals=1000)
            tokens = shap_values[0].data
            weights = shap_values[0].values
            return {t: float(w) for t, w in zip(tokens, weights)}

        shap_evaluator = XAIEvaluator(model, predict_for_shap)

        explanation_weights = {token: float(weight) for token, weight in zip(tokens, weights)}

        start_evaluation_time = time.time()
        comprehensiveness = shap_evaluator.calculate_comprehensiveness(text=text, explanation=explanation_weights, method="SHAP")
        rank_correlation, p_value = shap_evaluator.calculate_deletion_rank_correlation(text=text, explanation=explanation_weights, method="SHAP")
        identity, reliability = shap_evaluator.calculate_identity_and_reliability(text=text, explain_function=shap_explain_single)
        end_evaluation_time = time.time()

        results.append({
            "actual_text": text,
            "actual_label": xai_labels[idx],
            "predicted_label": prediction_label,
            "predicted_probability_real": round(predicted_probability, 6),
            "explanation_weights": json.dumps(explanation_weights),
            "comprehensiveness": comprehensiveness,
            "rank_correlation": rank_correlation,
            "p_value": p_value,
            "identity": identity,
            "reliability": reliability,
            "explanation_time_sec": round(end_time - start_time, 4),
            "evaluation_time_sec": round(end_evaluation_time - start_evaluation_time, 4)
        })

        avg_comprehensiveness.append(comprehensiveness)
        avg_correlation.append(rank_correlation)
        p_values.append(p_value)
        avg_identity.append(identity)
        avg_reliability.append(reliability)
        avg_time_per_eval_text.append(end_evaluation_time - start_evaluation_time)

        print("Comprehensiveness:", comprehensiveness)
        print("Correlation:", rank_correlation)
        print("P-value:", p_value)
        print("Identity:", identity)
        print("Reliability:", reliability)
        print("Time taken:", end_time - start_time, "seconds")
        print("Evaluation time taken:", end_evaluation_time - start_evaluation_time, "seconds")

        gc.collect()

    filename = f"XAI/SHAP/_main_results_/CNN_LSTM_SHAP_{DATASET}.xlsx"

    p_values = np.array(p_values)
    significant_p_values = np.sum(p_values < 0.05)
    correlation_percentage = (significant_p_values / len(p_values)) * 100

    df_samples = pd.DataFrame(results)
    df_avg = pd.DataFrame({
        "Metric": [
            "Comprehensiveness",
            "Rank Correlation",
            "Identity",
            "Reliability",
            "Explanation Time (s)",
            "Evaluation Time (s)",
            "Significant p<0.05 (%)"
        ],
        "Average": [
            np.mean(avg_comprehensiveness),
            np.mean(avg_correlation),
            np.mean(avg_identity),
            np.mean(avg_reliability),
            np.mean(avg_time_per_text),
            np.mean(avg_time_per_eval_text),
            correlation_percentage
        ]
    })

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_samples.to_excel(writer, sheet_name="Per_Sample_Results", index=False)
        df_avg.to_excel(writer, sheet_name="Average_Metrics", index=False)

    print("\nAverage Comprehensiveness:", np.mean(avg_comprehensiveness))
    print("Average Correlation:", np.mean(avg_correlation))
    print(f"Number of explanations with p-value < 0.05 (significant correlation): {significant_p_values} or in percents: {correlation_percentage:.2f}%")
    print("Average Identity:", np.mean(avg_identity))
    print("Average Reliability:", np.mean(avg_reliability))
    print("Average SHAP time:", np.mean(avg_time_per_text), "seconds")
    print("Average SHAP evaluation time:", np.mean(avg_time_per_eval_text), "seconds")

    tf.keras.backend.clear_session()
    return 0

def explain_w2v_cnn_lstm_lime(model, xai_texts, xai_labels, fast_text, max_length, DATASET, class_names=('FAKE', 'REAL')):

    def predict_for_lime(text_list):

        sequences = []
        for text in text_list:
            tokens = FastTextPreprocess(text).split()  # or your Word2VecPreprocess if you want
            vecs = [fast_text.wv[word] for word in tokens]  # OOV = auto subword!
            sequences.append(vecs)

        padded_sequences = pad_vector_sequences(sequences, max_length, fast_text.wv.vector_size)

        prediction = model.predict(padded_sequences, verbose=0).flatten()

        probability_real = prediction
        probability_fake = 1 - prediction

        return np.column_stack([probability_fake, probability_real])

    explainer = LimeTextExplainer(class_names=class_names)

    avg_comprehensiveness = []
    avg_correlation = []
    p_values = []
    avg_identity = []
    avg_reliability = []
    avg_time_per_text = []
    avg_time_per_eval_text = []

    results = []
    for idx, text in enumerate(xai_texts):
        print(f"\n--- Sample {idx + 1}--- ")
        print(f"Original text: {text[:200]}...")

        predicted_probability = predict_for_lime([text])[0]
        prediction_label = int(predicted_probability[1] > 0.5)
        predicted_text = class_names[np.argmax(predicted_probability)]

        print(f"Prediction: {prediction_label} ({predicted_text}) (probabilities - REAL: {predicted_probability[1]:.4f}, FAKE: {predicted_probability[0]:.4f})")

        start_time = time.time()
        explanations = explainer.explain_instance(text, predict_for_lime, num_features=len(text.split()), num_samples=1000)
        end_time = time.time()
        avg_time_per_text.append(end_time - start_time)

        explanation_weights = dict(explanations.as_list())
        top_10_features = sorted(explanation_weights.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

        print(f"\nTop 10 most important words:")
        print(f"{'Rank':<5} {'Word':<30} {'Weight':<12} {'Effect'}")
        print("-" * 70)
        for i, (token, weight) in enumerate(top_10_features, 1):
            effect = "→ REAL" if weight > 0 else "→ FAKE"
            print(f"{i:<5} {token:<30} {weight:+.6f}   {effect}")

        html_file = f'XAI/LIME/HTML/lime_w2v_cnn_lstm_{idx + 1}_{DATASET}.html'
        explanations.save_to_file(html_file)
        print(f"\nSaved HTML explanation: {html_file}")

        features = [f[0] for f in top_10_features]
        weights = [f[1] for f in top_10_features]

        plt.figure(figsize=(12, 8))
        colors = ['#ff4444' if w < 0 else '#44ff44' for w in weights]
        y_pos = range(len(features))

        plt.barh(y_pos, weights, color=colors, alpha=0.7, edgecolor='black')
        plt.yticks(y_pos, features, fontsize=10)
        plt.xlabel('Token weight', fontsize=12, fontweight='bold')
        plt.title(
            f'LIME token importance (W2V+CNN+LSTM)\n'
            f'Predicted: {prediction_label} {predicted_text} (FAKE: {predicted_probability[0]:.3f}, REAL: {predicted_probability[1]:.3f})',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        plt.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
        plt.grid(axis='x', alpha=0.3, linestyle='--')

        legend_elements = [
            Patch(facecolor='#44ff44', alpha=0.7, label='Supports REAL'),
            Patch(facecolor='#ff4444', alpha=0.7, label='Supports FAKE')
        ]
        plt.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(f'XAI/LIME/lime_w2v_cnn_lstm_bar_{idx + 1}_{DATASET}.png', dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Saved bar plot: lime_w2v_cnn_lstm_bar_{idx + 1}_{DATASET}.png")

        def lime_explain_single(text):
            explanation = explainer.explain_instance(text, predict_for_lime, num_features=len(text.split()), num_samples=1000)
            return dict(explanation.as_list())

        lime_evaluator = XAIEvaluator(model, predict_for_lime)
        start_evaluation_time = time.time()
        comprehensiveness = lime_evaluator.calculate_comprehensiveness(text=text, explanation=explanation_weights, method="LIME")
        rank_correlation, p_value = lime_evaluator.calculate_deletion_rank_correlation(text=text, explanation=explanation_weights, method="LIME")
        identity, reliability = lime_evaluator.calculate_identity_and_reliability(text=text, explain_function=lime_explain_single, runs=5)
        end_evaluation_time = time.time()

        results.append({
            "actual_text": text,
            "actual_label": xai_labels[idx],
            "predicted_label": prediction_label,
            "predicted_probability_real": round(predicted_probability[1], 6),
            "explanation_weights": json.dumps(explanation_weights),
            "comprehensiveness": comprehensiveness,
            "rank_correlation": rank_correlation,
            "p_value": p_value,
            "identity": identity,
            "reliability": reliability,
            "explanation_time_sec": round(end_time - start_time, 4),
            "evaluation_time_sec": round(end_evaluation_time - start_evaluation_time, 4)
        })

        avg_comprehensiveness.append(comprehensiveness)
        avg_correlation.append(rank_correlation)
        p_values.append(p_value)
        avg_identity.append(identity)
        avg_reliability.append(reliability)
        avg_time_per_eval_text.append(end_evaluation_time - start_evaluation_time)

        print("Comprehensiveness:", comprehensiveness)
        print("Correlation:", rank_correlation)
        print("P-value:", p_value)
        print("Identity:", identity)
        print("Reliability:", reliability)
        print("Time taken:", end_time - start_time, "seconds")
        print("Evaluation time taken:", end_evaluation_time - start_evaluation_time, "seconds")

        gc.collect()

    filename = f"XAI/LIME/_main_results_/CNN_LSTM_{DATASET}.xlsx"

    p_values = np.array(p_values)
    significant_p_values = np.sum(p_values < 0.05)
    correlation_percentage = (significant_p_values / len(p_values)) * 100

    df_samples = pd.DataFrame(results)
    df_avg = pd.DataFrame({
        "Metric": [
            "Comprehensiveness",
            "Rank Correlation",
            "Identity",
            "Reliability",
            "Explanation Time (s)",
            "Evaluation Time (s)",
            "Significant p<0.05 (%)"
        ],
        "Average": [
            np.mean(avg_comprehensiveness),
            np.mean(avg_correlation),
            np.mean(avg_identity),
            np.mean(avg_reliability),
            np.mean(avg_time_per_text),
            np.mean(avg_time_per_eval_text),
            correlation_percentage
        ]
    })

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_samples.to_excel(writer, sheet_name="Per_Sample_Results", index=False)
        df_avg.to_excel(writer, sheet_name="Average_Metrics", index=False)

    print("\nAverage Comprehensiveness:", np.mean(avg_comprehensiveness))
    print("Average Correlation:", np.mean(avg_correlation))
    print(f"Number of explanations with p-value < 0.05 (significant correlation): {significant_p_values} or in percents: {correlation_percentage:.2f}%")
    print("Average Identity:", np.mean(avg_identity))
    print("Average Reliability:", np.mean(avg_reliability))
    print("Average LIME time:", np.mean(avg_time_per_text), "seconds")
    print("Average LIME evaluation time:", np.mean(avg_time_per_eval_text), "seconds")

    tf.keras.backend.clear_session()
    return 0


def explain_w2v_cnn_lstm_anchors(model, xai_texts, xai_labels, fast_text, max_length, DATASET, class_names=('FAKE', 'REAL')):

    def predict_for_anchor(text_list):
        sequences = []
        for text in text_list:
            tokens = FastTextPreprocess(text).split()
            vecs = [fast_text.wv[word] for word in tokens]
            sequences.append(vecs)

        padded_sequences = pad_vector_sequences(sequences, max_length, fast_text.wv.vector_size)
        prediction = model.predict(padded_sequences, verbose=0).flatten()
        return (prediction > 0.5).astype(int)

    nlp = spacy.load("en_core_web_sm")

    explainer = AnchorText(predictor=predict_for_anchor, nlp=nlp)

    avg_precision = []
    avg_coverage = []
    avg_identity = []
    avg_reliability = []
    avg_time_per_text = []
    avg_time_per_eval_text = []

    results = []
    for idx, text in enumerate(xai_texts):

        print(f"\n--- Sample {idx + 1} ---")

        prediction_label = predict_for_anchor([text])[0]
        prediction_text = class_names[prediction_label]

        start_time = time.time()
        explanation = explainer.explain(text, threshold=0.90, max_anchor_size=max(int(len(text.split()) / 3), 2), coverage_samples=1000)
        end_time = time.time()
        avg_time_per_text.append(end_time - start_time)

        anchors = explanation.data.get('anchor', [])
        anchor_precision = explanation.data.get('precision', None)
        print("Precision default: ", anchor_precision)
        anchor_coverage = explanation.data.get('coverage', None)

        print(f"Original text: {text[:200]}...")
        print(f"Prediction: {prediction_label} ({prediction_text})")

        if anchors:
            if isinstance(anchor_precision, np.ndarray):
                anchor_precision = float(anchor_precision[0])
            if isinstance(anchor_coverage, np.ndarray):
                anchor_coverage = float(anchor_coverage[0])

            print(f"Anchor: {' AND '.join(anchors)}")
            print(f"Fidelity (Precision): {anchor_precision:.4f}")
            print(f"Coverage: {anchor_coverage:.4f}")
        else:
            print("Anchor: No anchor found that satisfies the precision threshold")
            anchor_precision = 0.0
            anchor_coverage = 0.0

        output_file = f"XAI/Anchors/anchors_w2v_cnn_lstm_{idx + 1}_{DATASET}.txt"

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"Text:\n{text}\n\n")
            f.write(f"Prediction: {prediction_label} ({prediction_text})\n\n")

            if anchors:
                f.write("Anchor rule/s:\n")
                f.write(f"IF {' AND '.join(anchors)}\n")
                f.write(f"THEN prediction is: {prediction_text}\n\n")
                f.write(f"Fidelity (Precision): {anchor_precision:.4f}\n")
                f.write(f"Coverage: {anchor_coverage:.4f}\n")
                visualize_anchor_explanation(
                    text, explanation, prediction_text, idx, DATASET, "w2v_cnn_lstm"
                )
            else:
                f.write("No anchor rule found that satisfies the precision threshold.\n")

        print(f"Saved explanation: {output_file}")

        def anchor_explain_single(text):
            exp = explainer.explain(text, threshold=0.9, max_anchor_size=max(int(len(text.split()) / 3), 2), coverage_samples=1000)
            anchors = exp.data.get("anchor", [])
            return {w: 1.0 for w in anchors}

        anchor_evaluator = XAIEvaluator(model, predict_for_anchor)

        start_eval_time = time.time()
        identity, reliability = anchor_evaluator.calculate_identity_and_reliability(text=text, explain_function=anchor_explain_single)
        if np.isnan(identity):
            identity = 0.0
        if np.isnan(reliability):
            reliability = 0.0
        end_eval_time = time.time()

        results.append({
            "actual_text": text,
            "actual_label": xai_labels[idx],
            "predicted_label": prediction_label,
            "predicted_text": prediction_text,
            "anchor_rule": " AND ".join(anchors) if anchors else "No anchor found",
            "precision": anchor_precision,
            "coverage": anchor_coverage,
            "identity": identity,
            "reliability": reliability,
            "explanation_time_sec": round(end_time - start_time, 4),
            "evaluation_time_sec": round(end_eval_time - start_eval_time, 4)
        })

        avg_precision.append(anchor_precision)
        avg_coverage.append(anchor_coverage)
        avg_identity.append(identity)
        avg_reliability.append(reliability)
        avg_time_per_eval_text.append(end_eval_time - start_eval_time)

        print(f"Fidelity (Precision): {anchor_precision:.4f}")
        print(f"Coverage: {anchor_coverage:.4f}")
        print("Identity:", identity)
        print("Reliability:", reliability)
        print("Time taken:", end_time - start_time, "seconds")
        print("Evaluation time taken:", end_eval_time - start_eval_time, "seconds")
        gc.collect()

    filename = f"XAI/Anchors/_main_results_/CNN_LSTM_Anchors_{DATASET}.xlsx"

    df_samples = pd.DataFrame(results)

    df_avg = pd.DataFrame({
        "Metric": [
            "Precision (Fidelity)",
            "Coverage",
            "Identity",
            "Reliability",
            "Explanation Time (s)",
            "Evaluation Time (s)"
        ],
        "Average": [
            np.mean(avg_precision),
            np.mean(avg_coverage),
            np.mean(avg_identity),
            np.mean(avg_reliability),
            np.mean(avg_time_per_text),
            np.mean(avg_time_per_eval_text)
        ]
    })

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_samples.to_excel(writer, sheet_name="Per_Sample_Results", index=False)
        df_avg.to_excel(writer, sheet_name="Average_Metrics", index=False)

    print("\nAverage precision:", np.mean(avg_precision))
    print("Average coverage:", np.mean(avg_coverage))
    print("Average identity:", np.mean(avg_identity))
    print("Average reliability:", np.mean(avg_reliability))
    print("Average Anchors time:", np.mean(avg_time_per_text), "seconds")
    print("Average Anchors evaluation time:", np.mean(avg_time_per_eval_text), "seconds")

    tf.keras.backend.clear_session()
    return 0


def visualize_anchor_explanation(text, explanation, pred_class, idx, dataset, method):
    words = text.split()

    anchor_words = explanation.data['anchor']
    anchor_precision = explanation.data['precision']
    anchor_coverage = explanation.data['coverage']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

    ax1.axis('off')
    ax1.set_title(f'Anchor explanation for {method.upper()}', fontsize=14, fontweight='bold', pad=20)

    x_pos = 0.05
    y_pos = 0.75

    anchor_set = set(a.lower() for a in anchor_words)

    for word in words[:50]:
        clean_word = word.lower().strip(".,!?;:")

        is_anchor = clean_word in anchor_set

        if is_anchor:
            bbox = dict(
                boxstyle='round,pad=0.4',
                facecolor='#ffeb3b',
                alpha=0.8,
                edgecolor='black',
                linewidth=1.5
            )
        else:
            bbox = dict(
                boxstyle='round,pad=0.3',
                facecolor='white',
                alpha=0.3
            )

        ax1.text(
            x_pos,
            y_pos,
            word + " ",
            fontsize=10,
            transform=ax1.transAxes,
            bbox=bbox
        )

        x_pos += len(word) * 0.012 + 0.02
        if x_pos > 0.9:
            x_pos = 0.05
            y_pos -= 0.12

    ax1.text(
        0.5, 0.95,
        f'Predicted: {pred_class}',
        transform=ax1.transAxes,
        ha='center',
        va='top',
        fontsize=12,
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    )

    ax2.axis('off')

    rule_text = "IF:\n"
    for i, anchor in enumerate(anchor_words, 1):
        rule_text += f"  {i}. {anchor}\n"

    rule_text += f"\nTHEN prediction is: {pred_class}\n\n"
    rule_text += f"Fidelity (Precision): {anchor_precision:.1%}\n"
    rule_text += f"Coverage: {anchor_coverage:.1%}"

    ax2.text(
        0.5, 0.5,
        rule_text,
        transform=ax2.transAxes,
        ha='center',
        va='center',
        fontsize=11,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.4)
    )

    plt.tight_layout()
    filename = f'XAI/Anchors/anchors_{method}_{idx + 1}_{dataset}_IMAGE.png'
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"\nSaved visualization: {filename}")

if __name__ == "__main__":
    DATASET = input("Select the dataset - WELFAKE, WELFAKETTL or LIAR: ")
    MODEL = input("Select the model - BERT_SVM or WV_CNN: ")
    print("Training", MODEL, "on", DATASET, "dataset...")
    random_seed = 42
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    if os.path.exists(f"DividedDatasets/xai_texts_{DATASET}.csv") and os.path.exists(f"DividedDatasets/texts_for_training_{DATASET}.csv"):
        train_df = pd.read_csv(f"DividedDatasets/texts_for_training_{DATASET}.csv")
        texts = train_df["text"].fillna('').astype(str).tolist()
        labels = train_df["label"].dropna().astype(int).tolist()

        xai_df = pd.read_csv(f"DividedDatasets/xai_texts_{DATASET}.csv")
        xai_texts = xai_df["text"].fillna('').astype(str).tolist()
        xai_labels = xai_df["label"].dropna().astype(int).tolist()
    else:
        texts, labels = load_dataset(DATASET)
        texts, xai_texts, labels, xai_labels = train_test_split(texts, labels, test_size=10, stratify=labels, random_state=42)
        text_df = pd.DataFrame({"text": texts, "label": labels})
        text_df.to_csv(f"DividedDatasets/texts_for_training_{DATASET}.csv", index=False)
        xai_df = pd.DataFrame({"text": xai_texts, "label": xai_labels})
        xai_df.to_csv(f"DividedDatasets/xai_texts_{DATASET}.csv", index=False)

    startTime = time.time()

    if MODEL == "BERT_SVM":
        if DATASET == "WELFAKE":
            embeddings_file = "welfake_embeddings_BERT_chunked.npz"
        elif DATASET == "WELFAKETTL":
            embeddings_file = "welfakettl_embeddings_BERT_chunked.npz"
        else:
            embeddings_file = "liar_embeddings_BERT_chunked.npz"

        if os.path.exists(embeddings_file):
            print("Loading precomputed embeddings")
            data = np.load(embeddings_file, allow_pickle=True)
            embeddings_list = data['embeddings'].tolist()
        else:
            print("Generating BERT embeddings")
            print("Number of training samples:", len(texts))
            embeddings_list = extract_features_bert(texts)
            np.savez(embeddings_file, embeddings=np.array(embeddings_list, dtype=object))

        embedding_time = time.time() - startTime
        accuracy, precision, recall, f1, training_time, best_hyperparameters = train_bert_svm(embeddings_list, labels, xai_texts, xai_labels, DATASET)
    elif MODEL == "WV_CNN":
        accuracy, precision, recall, f1, training_time, best_hyperparameters, embedding_time = train_w2v_cnn_lstm(texts, labels, xai_texts, xai_labels, DATASET)
    else:
        raise ValueError("Unknown model")

    if all(v is not None for v in [accuracy, precision, recall, f1, training_time, best_hyperparameters]):
        fold_results = pd.DataFrame({
            "fold": list(range(1, len(accuracy) + 1)),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })
        if MODEL == "BERT_SVM":
            results_df = pd.DataFrame({
                "dataset": [DATASET],
                "accuracy_mean": [np.mean(accuracy)],
                "accuracy_std": [np.std(accuracy)],
                "precision_mean": [np.mean(precision)],
                "precision_std": [np.std(precision)],
                "recall_mean": [np.mean(recall)],
                "recall_std": [np.std(recall)],
                "f1_mean": [np.mean(f1)],
                "f1_std": [np.std(f1)],
                "training_time_sec": [training_time],
                "embedding_time_sec": [embedding_time],
                "best_C": [best_hyperparameters["C"]],
                "best_tol": [best_hyperparameters["tol"]],
                "best_max_iter": [best_hyperparameters["max_iter"]]
            })
        else:
            results_df = pd.DataFrame({
                "dataset": [DATASET],
                "accuracy_mean": [np.mean(accuracy)],
                "accuracy_std": [np.std(accuracy)],
                "precision_mean": [np.mean(precision)],
                "precision_std": [np.std(precision)],
                "recall_mean": [np.mean(recall)],
                "recall_std": [np.std(recall)],
                "f1_mean": [np.mean(f1)],
                "f1_std": [np.std(f1)],
                "training_time_sec": [training_time],
                "embedding_time_sec": [embedding_time],
                "filters1": [best_hyperparameters["filters1"]],
                "filters2": [best_hyperparameters["filters2"]],
                "filters3": [best_hyperparameters["filters3"]],
                "lstm_units": [best_hyperparameters["lstm_units"]],
                "dense_units": [best_hyperparameters["dense_units"]],
                "dropout": [best_hyperparameters["dropout"]]
            })

        full_results_file = f"ModelResults/results_{MODEL}_{DATASET}.csv"
        fold_results_file = f"ModelResults/Folds/fold_results_{MODEL}_{DATASET}.csv"

        if os.path.exists(full_results_file):
            results_df.to_csv(full_results_file, mode='a', header=False, index=False)
        else:
            results_df.to_csv(full_results_file, index=False)

        if os.path.exists(fold_results_file):
            fold_results.to_csv(fold_results_file, mode='a', header=False, index=False)
        else:
            fold_results.to_csv(fold_results_file, index=False)

        if accuracy is not None:
            print("\n" + "=" * 50)
            print("Cross-Validation Results:")
            print("=" * 50)
            print(f"Accuracy : {np.mean(accuracy):.4f} ± {np.std(accuracy):.4f}")
            print(f"Precision: {np.mean(precision):.4f} ± {np.std(precision):.4f}")
            print(f"Recall   : {np.mean(recall):.4f} ± {np.std(recall):.4f}")
            print(f"F1-score : {np.mean(f1):.4f} ± {np.std(f1):.4f}")
            print(f"\nTotal execution time: {time.time() - startTime:.2f}s")
            print("=" * 50)

        # source_log = "logs/log.log"
        # destination_log = f"SavedLogs/log_{MODEL}_{DATASET}.log"

        # if os.path.exists(source_log):
        #     shutil.copy(source_log, destination_log)
        #     print(f"Log file saved to {destination_log}")
        # else:
        #     print("Log file not found!")