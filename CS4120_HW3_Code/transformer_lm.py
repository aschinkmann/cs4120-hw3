# models.py

import numpy as np
import time
import torch
import torch.nn as nn
import numpy as np
import random
from torch import optim
import matplotlib.pyplot as plt
from typing import List
from utils import *


class LanguageModel(object):

    def get_next_char_log_probs(self, context) -> np.ndarray:
        """
        Returns a log probability distribution over the next characters given a context.
        The log should be base e

        NOTE: You should make sure you call model.eval() to determinize inference here (turns off dropout
        layers in TransformerEncoder).
        :param context: the string context that the LM conditions on
        :return: A numpy vector log P(y | context) where y ranges over the output vocabulary.
        """
        raise Exception("Only implemented in subclasses")


    def get_log_prob_sequence(self, next_chars, context) -> float:
        """
        Scores a bunch of characters following context. That is, returns
        log P(nc1, nc2, nc3, ... | context) = log P(nc1 | context) + log P(nc2 | context, nc1), ...
        The log should be base e

        NOTE: You should make sure you call model.eval() to determinize inference here (turns off dropout
        layers in TransformerEncoder).
        :param next_chars:
        :param context:
        :return: The float probability
        """
        raise Exception("Only implemented in subclasses")


class UniformLanguageModel(LanguageModel):
    def __init__(self, voc_size):
        self.voc_size = voc_size

    def get_next_char_log_probs(self, context):
        return np.ones([self.voc_size]) * np.log(1.0/self.voc_size)

    def get_log_prob_sequence(self, next_chars, context):
        return np.log(1.0/self.voc_size) * len(next_chars)


class NeuralLanguageModel(LanguageModel):
    def __init__(self, model, vocab_index):
        self.model = model
        self.vocab_index = vocab_index

    def get_next_char_log_probs(self, context):
        indexed_context = np.array([self.vocab_index.index_of(char) for char in context])

        if len(indexed_context) > 50:
            indexed_context = indexed_context[-50:]

        with torch.no_grad():
            log_probs, attention_maps = self.model(torch.tensor(indexed_context))

        return np.array(log_probs[-1])

    def get_log_prob_sequence(self, next_chars, context):
        curr_substring = ""

        if context == "":
            curr_substring += " "
            
        total = 0

        for char in next_chars:
            log_probs = self.get_next_char_log_probs(context + curr_substring)
            actual = log_probs[self.vocab_index.index_of(char)]
            total += actual
            curr_substring += char

        return total



def train_lm(args, train_text, dev_text, vocab_index):
    """
    :param args: command-line args, passed through here for your convenience
    :param train_text: train text as a sequence of characters
    :param dev_text: dev text as a sequence of characters
    :param vocab_index: an Indexer of the character vocabulary (27 characters)
    :return: a NeuralLanguageModel instance trained on the given data
    """
    # mostly the same as Part 1, some changes though
    vocab_size = 27
    chunk_size = 50
    d_model = 100
    d_internal = 100
    num_output_classes = 27
    num_transformer_layers = 4

    indexed_text = np.array([vocab_index.index_of(char) for char in train_text])
    all_chunks = []

    # creating the chunks
    for i in range(0, len(indexed_text) - chunk_size, chunk_size):
        chunk_of_chars_idxs = torch.tensor(indexed_text[i : i + chunk_size])
        answers_idxs = torch.tensor(indexed_text[i + 1 : i + 1 + chunk_size])

        # put together each sequence of characters and the answers, ie the character 
        # after each chunk's character
        all_chunks.append((chunk_of_chars_idxs, answers_idxs))

    model = Transformer(vocab_size, chunk_size, d_model, d_internal, num_output_classes, num_transformer_layers)
    model.zero_grad()
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    num_epochs = 10

    for i in range(num_epochs):
        loss_this_epoch = 0
        random.shuffle(all_chunks)
        loss_fcn = nn.NLLLoss()

        for char_seq_idxs, answer_idxs in all_chunks:
            log_probs, attn_maps = model.forward(char_seq_idxs)
            loss = loss_fcn(log_probs, answer_idxs)
            model.zero_grad()
            loss.backward()
            optimizer.step()
            loss_this_epoch += loss.item()
        
        print(f"Epoch {i} | Loss: {loss.item()}")

    model.eval()

    neural_lang_model = NeuralLanguageModel(model, vocab_index)
    return neural_lang_model









# Just copying my Transformer class from Part 1
class Transformer(nn.Module):
    def __init__(self, vocab_size, num_positions, d_model, d_internal, num_classes, num_layers):
        """
        :param vocab_size: vocabulary size of the embedding layer
        :param num_positions: max sequence length that will be fed to the model; should be 20
        :param d_model: see TransformerLayer
        :param d_internal: see TransformerLayer
        :param num_classes: number of classes predicted at the output layer; should be 3
        :param num_layers: number of TransformerLayers to use; can be whatever you want
        """
        super().__init__()

        # Embedding layer:
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Positional Encodings:
        self.positional_encoding = PositionalEncoding(d_model, num_positions)

        # Transformer layers (start with num_layers = 1, will try w more later):
        self.transformer_layers = nn.ModuleList([TransformerLayer(d_model, d_internal) for _ in range(num_layers)])

        # Linear and softmax layers:
        self.linear_layer = nn.Linear(d_model, num_classes) # classify 0, 1, or 2
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, indices):
        """
        :param indices: list of input indices
        :return: A tuple of the softmax log probabilities (should be a 20x3 matrix) and a list of the attention
        maps you use in your layers (can be variable length, but each should be a 20x20 matrix)
        """
        # Embedding layer:
        embeddings = self.embedding(indices)
        positional_embeddings = self.positional_encoding(embeddings)
        latest_embeddings = positional_embeddings
        attention_maps = []

        # Transformer layers:
        for transformer_layer in self.transformer_layers:
            latest_embeddings, attention_map = transformer_layer(latest_embeddings)
            attention_maps.append(attention_map)

        # Linear layer:
        linear_output = self.linear_layer(latest_embeddings)
        log_probs = self.softmax(linear_output)

        return log_probs, attention_maps

# copying this over
class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_internal):
        """
        :param d_model: The dimension of the inputs and outputs of the layer (note that the inputs and outputs
        have to be the same size for the residual connection to work)
        :param d_internal: The "internal" dimension used in the self-attention computation. Your keys and queries
        should both be of this length.
        """
        super().__init__()

        # Self attention step 0:
        self.W_q = nn.Linear(d_model, d_internal)
        self.W_k = nn.Linear(d_model, d_internal) 
        self.W_v = nn.Linear(d_model, d_model)

        # Feedforward step 0 (decided to do 5*d_model based off lecture slide):
        self.W_1 = nn.Linear(d_model, 5*d_model)
        self.W_2 = nn.Linear(5*d_model, d_model)
        self.relu = nn.ReLU()

    def forward(self, input_vecs):
        # Self attention step 1 (Define keys, queries, and values for all words in a sequence):
        Q = self.W_q(input_vecs)
        K = self.W_k(input_vecs)
        V = self.W_v(input_vecs)

        # Self attention step 2, 3, 4 (normalized DP between Query and Keys, normalize via Softmax, weighted sum of values):
        qk_t = Q @ K.transpose(-2, -1)
        denominator = K.shape[-1] ** 0.5
        scores =  qk_t / denominator

        # causal mask here 
        length = scores.shape[-1]
        inf_matrix = torch.full((length, length), float('-inf'))
        mask_matrix = torch.triu(inf_matrix, diagonal=1)

        scores = scores + mask_matrix

        normalize_scores = torch.softmax(scores, dim=-1)
        self_attention_qkv = normalize_scores @ V

        # 2 Residual connection 
        z = input_vecs + self_attention_qkv

        # 3 Linear Layer (3.1 Linear layer, 3.2 Nonlinearity, 3.3 Linear layer)
        ffnn_z = self.W_1(z)
        ffnn_z = self.relu(ffnn_z)
        ffnn_z = self.W_2(ffnn_z)

        # 4 Final residual connection 
        y = z + ffnn_z
        return y, normalize_scores


# need to copy this over too 
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, num_positions: int=20, batched=False):
        """
        :param d_model: dimensionality of the embedding layer to your model; since the position encodings are being
        added to character encodings, these need to match (and will match the dimension of the subsequent Transformer
        layer inputs/outputs)
        :param num_positions: the number of positions that need to be encoded; the maximum sequence length this
        module will see
        :param batched: True if you are using batching, False otherwise
        """
        super().__init__()
        # Dict size
        self.emb = nn.Embedding(num_positions, d_model)
        self.batched = batched

    def forward(self, x):
        """
        :param x: If using batching, should be [batch size, seq len, embedding dim]. Otherwise, [seq len, embedding dim]
        :return: a tensor of the same size with positional embeddings added in
        """
        # Second-to-last dimension will always be sequence length
        input_size = x.shape[-2]
        indices_to_embed = torch.tensor(np.asarray(range(0, input_size))).type(torch.LongTensor)
        if self.batched:
            # Use unsqueeze to form a [1, seq len, embedding dim] tensor -- broadcasting will ensure that this
            # gets added correctly across the batch
            emb_unsq = self.emb(indices_to_embed).unsqueeze(0)
            return x + emb_unsq
        else:
            return x + self.emb(indices_to_embed)