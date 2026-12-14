# Baselines

One section per baseline: its config (`configs/<id>.yaml`), what it computes in this repository, and how it differs
from the paper it stands for. Only differences that can be read off the code and configs are listed; where a
baseline has no source paper to differ from, the section says so.

## Shared protocol

Every baseline, tabular ones included, uses the same samples, labels and threshold protocol as the main model:

- Samples are the anchor records whose 12 h window has at least 6 valid records; train 2011-2014, validation
  2015-2016, test 2022-2025, split by HARP.
- Primary task: at least M1.0 in the next 24 h (`label_rank >= 2`).
- The decision threshold is the TSS maximiser on validation, frozen for test.
- Seeds 0, 1 and 2 for every baseline (B1 and B8 are deterministic, so their seeds coincide).
- Neural baselines: 20 epochs, AdamW (lr 1e-3, weight decay 1e-4), batch 256, cosine schedule with one warm-up
  epoch, class-balanced focal loss (gamma 2, beta 0.999); the epoch with the best validation TSS is the model.
- Descriptor features: 112 values per record (4 tiers x 16 descriptors, plus 48 adjacent-tier differences),
  rescaled to original pixels, log1p-transformed where extensive and z-scored with train statistics.
- Image encoder where one is used: the ResNet-18-style CNN of the main model (stem plus four stages of two basic
  blocks, widths 32/64/128/256, GroupNorm, global average pooling, 256-dim output).

## B1: logistic regression on last-frame descriptors

- Config: `kind: tabular`, `tabular: logreg`, `input: none`.
- Features: the 64 tier descriptors of the anchor record (without the 48 adjacent-tier differences).
- Model: `StandardScaler` followed by `LogisticRegression(class_weight="balanced", max_iter=2000)`.
- Source paper: none. It is a linear floor defined by this repository, so there is no difference to list.

## B2: XGBoost on descriptors and tier differences

- Config: `kind: tabular`, `tabular: xgboost`, `input: none`.
- Features: all 112 values of the anchor record.
- Model: `XGBClassifier` with at most 2,000 trees, depth 6, learning rate 0.05, `scale_pos_weight = neg / pos`
  of the train split, early stopping after 50 rounds on validation log-loss, `random_state` = seed.
- Source paper: none. It is a tabular baseline defined by this repository.

## B3: LSTM on the 12 h descriptor sequence

- Config: `input: none`, `temporal: lstm` (neural, no image input, no fusion).
- Model: one-layer LSTM with 128 hidden units over the 12 hourly steps; each step is the 112 z-scored features
  with missing hours zeroed, plus a validity flag (113 inputs). The final hidden state goes through the standard
  prediction head (Linear-ReLU-Dropout-Linear).
- Source paper: none. It is the temporal-only counterpart of the main model's temporal branch, which uses a
  transformer in its place.

## B4: single-tier CNN at +-100 G

- Config: `input: tier2`.
- Input: the three masks (RoPI, MPIL, convex hull) of the +-100 G tier of the anchor record, 3 channels, one frame.
- Model: the shared CNN encoder, a linear layer with ReLU to 128 values, and the prediction head. No gate, no
  temporal branch, no descriptor input.
- Source paper: none is re-implemented. It stands for fixed-threshold image models on +-100 G masks. The only
  differences to the main model are the single tier and the missing gate and temporal branch.

## B5: single-tier CNN at the best of +-50, +-250, +-500 G

- Configs: `B5_t1` (`input: tier1`), `B5_t3` (`input: tier3`), `B5_t4` (`input: tier4`), each with `seeds: [0]`.
- Model: as B4 with the chosen tier as input.
- Selection: the three candidates run with seed 0; the one with the best validation TSS wins
  (`queue.resolve_b5`); seeds 1 and 2 are then trained for the winner only. The B5 row of the results tables is the
  winner's seeds 0 to 2.
- Source paper: none is re-implemented. The tier choice on validation makes it an oracle-like fixed-threshold model.

## B6: low-rank multimodal fusion

- Config: `input: tier2`, `fusion: lmf`.
- Source papers: Khani et al. 2025 for the baseline this one stands for, and Liu et al. 2018 for the fusion
  operator (low-rank multimodal fusion). This is a re-implementation inside this repository, not a reproduction of
  the paper's code or numbers. The rank, the modalities and the loss are this repository's choices and do not come
  from the paper.
- Fusion operator: low-rank multimodal fusion with rank 4 over two modalities, output 128 values, then the
  standard prediction head.
- Modalities: the +-100 G mask CNN embedding (256 values, the shared encoder on the 3 masks of the anchor record)
  and the 112 z-scored descriptor features of the anchor record.
- Loss: class-balanced focal loss, gamma 2, beta 0.999, as for every model here.
- Training and evaluation: the shared protocol above (our own splits, labels, threshold rule and seeds).
- Not part of this model: any temporal branch or gate.

## B7: raw line-of-sight magnetogram CNN

- Config: `input: raw`.
- Input: the clipped raw magnetogram of the anchor record, 128 x 128, stored as float16 and divided by the 2,000 G
  clip, one channel.
- Model: the shared CNN encoder with a 1-channel stem, a linear layer with ReLU to 128 values, and the prediction
  head. No tier masks, no gate, no temporal branch.
- Source paper: none is re-implemented. It stands for raw-magnetogram CNNs; the encoder is the main model's, so
  that any gap to the main model comes from the tier-band input and the cutoff gate, not from the architecture.
- It is the baseline of the go/no-go rule and the frozen member of A9.

## B8: size-only logistic regression

- Config: `kind: tabular`, `tabular: size_logreg`, `input: none`.
- Features: `log1p` of the patch height, patch width and total unsigned flux of the anchor record.
- Model: `StandardScaler` followed by `LogisticRegression(class_weight="balanced", max_iter=2000)`.
- Source paper: none. It tests whether patch size and flux alone explain the skill of the other models.
