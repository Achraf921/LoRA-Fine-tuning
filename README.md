<div align="center">
<h1> LoRA Fine-Tuning : DistilBERT on AG News </h1>
</div>

# Abstract

In this project, I fine-tuned a pretrained DistilBERT (https://arxiv.org/pdf/1910.01108) to classify news articles from the AG News dataset into four topics (World, Sports, Business, Sci/Tech), and then compared three ways of post-training it : full fine-tuning (all 66,956,548 parameters), a frozen encoder where only the classification head trains (593,668 parameters), and LoRA (https://arxiv.org/pdf/2106.09685) at ranks 1, 4, 16 and 64 (0.6M to 1.8M trainable parameters).

Everything ran on a T4 GPU for 3 epochs. Full fine-tuning remains the most accurate at 94.59% test accuracy for about 22 minutes of training, the frozen encoder takes 2.5 minutes but drops to 90.80%, and LoRA sits in between at 93.43% to 93.99% for about 13 minutes while only training 0.9% to 2.6% of the model.

# Table of Contents :

- [Model and training setup](#model-and-training-setup)
- [Results](#results)
- [Error analysis](#error-analysis)
- [Frozen encoder](#frozen-encoder)
- [LoRA](#lora)
- [Rank as a hyperparameter](#rank-as-a-hyperparameter)
- [Parameter and compute efficiency](#parameter-and-compute-efficiency)
- [Comparison against full fine-tuning](#comparison-against-full-fine-tuning)
- [Conclusion](#conclusion)
- [What's next](#whats-next)
- [Sources](#sources)


# Model and training setup

The model is distilbert-base-uncased with a new 4-class classification head (pre_classifier + classifier) on top, so 66,956,548 parameters in total. We kept the same set up across the three approaches so that they stay comparable, the only thing that changes is the learning rate :

| Hyperparameter | Value |
|---|---|
| Epochs | 3 |
| Optimizer | AdamW |
| Weight decay | 0.05 |
| Batch size | 16 |
| Max sequence length | 128 |
| Precision | fp16 mixed precision |
| Hardware | Colab T4 |
| lr (full fine-tuning) | 2e-5 |
| lr (frozen encoder) | 1e-3 |
| lr (LoRA) | 2e-4 |

The learning rate is constant (no schedule) and we used no gradient clipping, so the only regularization was weight decay and DistilBERT's built-in dropout. After each epoch we recorded training loss, validation loss, validation accuracy and runtime.

# Results

| Method | Trainable parameters | Val (best / final) | Test | Training time |
|---|---|---|---|---|
| Full fine-tuning | 66,956,548 | 94.80% / 94.48% | <b>94.59%</b> | 22.0 min |
| Frozen encoder | 593,668 | 91.08% / 91.08% | 90.80% | 2.5 min |
| LoRA (rank 4) | 667,396 | 94.12% / 94.12% | 93.71% | 13.0 min |

Full fine-tuning got its best validation accuracy at epoch 2 (94.80%, val loss 0.164), at epoch 3 the train loss kept going down (0.13 → 0.09) but the val loss went back up (0.164 → 0.172) and val accuracy dipped to 94.48%, so the model was starting to (mildly) overfit. The 94.59% test accuracy is the one of the final (epoch 3) model.

<div align="center"> <img src="./assets/full_ft_vs_frozen.jpg" width="800"></div><br>

<div align="center"><sub>Train and val loss (left) and val accuracy (right) per epoch for full fine-tuning (All layers) and the frozen encoder (Head only)</sub></div><br>

# Error analysis

Out of the 411 test errors of the fully fine-tuned model, 226 (55%) were confusions between Business and Sci/Tech, on the other hand Sports was at 99.05% accuracy with barely any errors, probably because it uses very distinctive words. Here is a sample of the misclassified examples :

| Article (excerpt) | True label | Prediction |
|---|---|---|
| Intel drops prices on computer chips | Sci/Tech | Business |
| Gateway Reports Smaller Quarterly Loss | Sci/Tech | Business |
| 34 tech firms sued for alleged LCD patent theft | Business | Sci/Tech |
| Gas prices up 5 cents after Hurricane Ivan | Sci/Tech | Business |
| Stability Control Systems Can Save Lives | World | Business |
| Oil Companies In Nigeria Say They Won't Give In To Threats | World | Business |

Most errors are on articles that sit between two topics, like business news about tech companies where both labels make sense. Some labels also look questionable (gas prices labeled as Sci/Tech ?), and in other cases keywords like "oil companies" distracted the model from the actual topic (threats from armed groups). So part of those errors come from the ambiguity of the task itself.

# Frozen encoder

Here the whole encoder of a fresh DistilBERT is frozen and only the classification head (pre_classifier, classifier) trains, i.e 593,668 parameters (0.89% of the model). Only the learning rate was changed, to 1e-3, as at 2e-5 the randomly initialized head barely learns within 3 epochs.

Since the encoder is frozen it outputs the same thing for the same input, so the [CLS] vectors were computed and cached once and the head was trained on them directly (the training time includes both the feature extraction and the head training).

Compared to full fine-tuning, this divides the trainable parameters by 113 and the training time by 9, for a 3.8 points drop in test accuracy.

What it has going for it :

- No backprop through the encoder and no optimizer states for it
- A head training epoch takes about 11 seconds
- Only a 2.4 MB head needs to be saved per task, against the entire 268 MB model for full fine-tuning

What limits it :

- The representations are never adapted to the task
- DistilBERT was pretrained without next sentence prediction, so [CLS] was never trained to summarize the input during pre-training
- Val loss was still going down over the 3 epochs (0.270 → 0.254) so a longer run might help slightly, but closing the 3.8 points gap would require adapting the representations, which is what LoRA does (below)

# LoRA

We then attempted to fine-tune the model with a more parameter (and compute) efficient technique, to do so we used LoRA (Low-Rank Adaptation, https://arxiv.org/pdf/2106.09685) which in some ways is kind of analogous to some of the concepts regarding PCA we've seen in class. The approach is to fine tune an extra "layer" of weights that sits additively on top of every tensor or only attention mechanism tensors (in our case I only added the layer to the Qx and Vx matrices of the attention mechanism, q_lin and v_lin in DistilBERT), and applied parallely in the forward pass

This extra layer though is not a full matrix but actually the result of either the outer product of two vectors (at rank one) or the matrix product of two smaller matrices which we can view as the matrix factorization (that we learn here) of the update we'd want fine-tuning to provide to the transformer, it is also advised to use a higher lr, often on the order of 10x the full FT lr (we used 2e-4 against 2e-5), this extra layer training happens while the initial transformer's weights are fully frozen and one of the two matrices is zero initialized

Such a technique actually provides many computational and memory advantages which on a larger project could help with OOM errors such as the fact that since the initial transformer is frozen we don't need to compute the AdamW update value and EMAs for all transformer weights (saving both flops and MBs) and furthermore since we are working with both a matrix factorization and also only on some of the attention matrices, it reduces the amount of extra LoRA weights and hence also ties efficiency (both memory wise and flop wise) to rank. We probed for different ranks (1, 4, 16, 64) to see the effect of rank on accuracy

Implementation wise we used the HF PEFT library with alpha = 2r, and the classification head is kept fully trainable next to the LoRA weights as it is randomly initialized, which is why even rank 1 sits at 612,100 trainable parameters (593,668 of those being the head). Everything else is copied over from the full fine-tuning set up

# Rank as a hyperparameter

Surprisingly, rank 64 outperformed other ranks on test accuracy sitting at <b>93.99%</b> but the difference was only marginal, we can notice that backtracking to <b>rank 4</b> only drops test accuracy to <b>93.71%</b> which performs as well as rank 16.

<div align="center"> <img src="./assets/lora_ranks.jpg" width="800"></div><br>

<div align="center"><sub>Loss and accuracy in function of rank</sub></div><br>

| Rank | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| Trainable parameters | 612,100 | 667,396 | 888,580 | 1,773,316 |
| Val accuracy (epoch 3) | 93.71% | 94.12% | 94.10% | 94.17% |
| Test accuracy | 93.43% | 93.71% | 93.71% | <b>93.99%</b> |

Rank 4 seems to have the best "bang for your buck" as it performs as good as 16 and marginally worse than 64 with better parameter efficiency. Keep in mind this is a single seed on 7,600 test examples, the gap between rank 4 and rank 64 is 21 articles, so the ordering between ranks is within noise.

# Parameter and compute efficiency

As mentioned above, keeping the whole transformer frozen and only updating LoRA weights that themselves only sit above the Qx and Vx matrices allows for a lot less weight update and optimizer step computations and hence less flops than a full fine-tuning would when calling .backward().

| Kind | Full FT | Rank 1 LoRA | Rank 4 LoRA | Rank 16 LoRA | Rank 64 LoRA |
|---|---|---|---|---|---|
| GPU Time | 22 min | 12.8 min | 13.0 min | 12.5 min | 12.6 min |

No weight gradients or optimizer states stored for the frozen transformer (activations are still kept though, as backprop still has to go through every block to reach the LoRA weights) also makes the memory efficiency of LoRA scale with the size of the model, we would hence guess that applying it on a larger model would have yielded an even bigger training time gap, nonetheless we still get about 1.7x faster training time with LoRA on the same dataset against full FT. Training time is basically flat across ranks here, so at this model size rank does not really show up in GPU time.

# Comparison against full fine-tuning

Unsurprisingly, full fine-tuning remains the most accurate approach, reaching 94.59% test accuracy against 93.43% to 93.99%. However LoRA only trains 0.6M to 1.8M parameters (0.9% to 2.6% of the model) and finishes in about 12.5 to 13 minutes instead of 22, roughly 1.7x faster on the same GPU and addresses issues such as memory efficiency which are often the bottleneck when training larger models which hints at potentially better performance in a scenario when provided with more data (we used the same dataset for both full ft and lora here) and where compute is the bottleneck if accuracy holds at larger scale as an interesting experiment.

We also noticed it significantly outperformed the frozen encoder approach as we can see in the results table at a similar number of trainable parameters but nonetheless at around 5x times the training time.

# Conclusion

Full fine-tuning is the most accurate but it is also the slowest and uses the most memory as it updates every parameter of the model, freezing the encoder is by far the cheapest but loses the most accuracy, and LoRA sits in between, keeping most of the accuracy for about 40% less training time, at the cost of some extra settings to tune like the rank and a higher learning rate.

# What's next

We would stop full fine-tuning at epoch 2, repeat the runs with different seeds (the differences between ranks are too small to conclude anything on a single one), and check the questionable labels. I would also like to see if LoRA's accuracy holds on a larger model, where memory actually is the bottleneck.

# Sources

LoRA paper : https://arxiv.org/pdf/2106.09685

DistilBERT paper : https://arxiv.org/pdf/1910.01108

BERT paper : https://arxiv.org/pdf/1810.04805

AG News dataset : https://huggingface.co/datasets/fancyzhx/ag_news

HF PEFT docs : https://huggingface.co/docs/peft

HF LoRA training doc : https://huggingface.co/docs/diffusers/training/lora
