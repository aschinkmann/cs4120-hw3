# transformer.py

import time
import torch
import torch.nn as nn
import numpy as np
import random
from torch import optim
import matplotlib.pyplot as plt
from typing import List
from utils import *


# Wraps an example: stores the raw input string (input), the indexed form of the string (input_indexed),
# a tensorized version of that (input_tensor), the raw outputs (output; a numpy array) and a tensorized version
# of it (output_tensor).
# Per the task definition, the outputs are 0, 1, or 2 based on whether the character occurs 0, 1, or 2 or more
# times previously in the input sequence (not counting the current occurrence).
class LetterCountingExample(object):
    def __init__(self, input: str, output: np.array, vocab_index: Indexer):
        self.input = input
        self.input_indexed = np.array([vocab_index.index_of(ci) for ci in input])
        self.input_tensor = torch.LongTensor(self.input_indexed)
        self.output = output
        self.output_tensor = torch.LongTensor(self.output)


# Should contain your overall Transformer implementation. You will want to use Transformer layer to implement
# a single layer of the Transformer; this Module will take the raw words as input and do all of the steps necessary
# to return distributions over the labels (0, 1, or 2).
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


# Your implementation of the Transformer layer goes here. It should take vectors and return the same number of vectors
# of the same length, applying self-attention, the feedforward layer, etc.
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


# Implementation of positional encoding that you can use in your network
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


# This is a skeleton for train_classifier: you can implement this however you want
def train_classifier(args, train, dev):
    vocab_size = 27
    num_positions = 20
    num_classes = 3
    num_transformer_layers = 4 # 1 # will change to try w/ more later 
    d_model = 100 # debug tips says try 100 or less so thats what im starting with
    d_internal = 100

    # Some suggested snippets to use:
    model = Transformer(vocab_size, num_positions, d_model, d_internal, num_classes, num_transformer_layers)
    model.zero_grad()
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    num_epochs = 10
    
    for t in range(0, num_epochs):
        loss_this_epoch = 0.0
        random.seed(t)
        # You can use batching if you'd like
        ex_idxs = [i for i in range(0, len(train))]
        random.shuffle(ex_idxs)
        loss_fcn = nn.NLLLoss()
        for ex_idx in ex_idxs:
            # get the example sentence tensor, pass it through
            ex = train[ex_idx]
            log_probs, attn_maps = model.forward(ex.input_tensor)
            loss = loss_fcn(log_probs, ex.output_tensor)
            model.zero_grad()
            loss.backward()
            optimizer.step()
            loss_this_epoch += loss.item()
        
        print(f"Epoch {t} | Loss: {loss.item()}")
    model.eval()
    return model


####################################
# DO NOT MODIFY IN YOUR SUBMISSION #
####################################
def decode(model: Transformer, dev_examples: List[LetterCountingExample], do_print=False, do_plot_attn=False):
    """
    Decodes the given dataset, does plotting and printing of examples, and prints the final accuracy.
    :param model: your Transformer that returns log probabilities at each position in the input
    :param dev_examples: the list of LetterCountingExample
    :param do_print: True if you want to print the input/gold/predictions for the examples, false otherwise
    :param do_plot_attn: True if you want to write out plots for each example, false otherwise
    :return:
    """
    num_correct = 0
    num_total = 0
    if len(dev_examples) > 100:
        print("Decoding on a large number of examples (%i); not printing or plotting" % len(dev_examples))
        do_print = False
        do_plot_attn = False
    for i in range(0, len(dev_examples)):
        ex = dev_examples[i]
        (log_probs, attn_maps) = model.forward(ex.input_tensor)
        predictions = np.argmax(log_probs.detach().numpy(), axis=1)
        if do_print:
            print("INPUT %i: %s" % (i, ex.input))
            print("GOLD %i: %s" % (i, repr(ex.output.astype(dtype=int))))
            print("PRED %i: %s" % (i, repr(predictions)))
        if do_plot_attn:
            for j in range(0, len(attn_maps)):
                attn_map = attn_maps[j]
                fig, ax = plt.subplots()
                im = ax.imshow(attn_map.detach().numpy(), cmap='hot', interpolation='nearest')
                ax.set_xticks(np.arange(len(ex.input)), labels=ex.input)
                ax.set_yticks(np.arange(len(ex.input)), labels=ex.input)
                ax.xaxis.tick_top()
                # plt.show()
                plt.savefig("plots/%i_attns%i.png" % (i, j))
        acc = sum([predictions[i] == ex.output[i] for i in range(0, len(predictions))])
        num_correct += acc
        num_total += len(predictions)
    print("Accuracy: %i / %i = %f" % (num_correct, num_total, float(num_correct) / num_total))
