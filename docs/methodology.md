# Research methodology

## Problem definition

The unit of prediction is one complete cutting test. The three observed flute
wear values are averaged for the target, matching the quantitative target used
in the classical project. Raw sensor windows are used only as model inputs.

## Leakage control

The outer holdout unit is the cutter (C1, C4, or C6). No cut or window from the
held-out cutter enters scaling, inner training, or early stopping. Channel
normalization is learned on windows from the remaining cutters. During inner
training, one of the remaining cutters is used as an early-stopping validation
cutter and the other is used for optimization.

This design prevents window-level random splitting from mixing windows of the
same cut across train and test partitions.

## Windowing

Windows are sequences shaped `(7 channels, window length)`. The default is
1000 samples with a 500-sample step. Experiment comparison should vary window
size and step size only in documented reruns; the held-out folds remain fixed.

## Model

RawSignalCNN contains two convolutional blocks followed by adaptive average
pooling, dropout, and dense regression layers. Batch normalization improves
optimization stability. MSE is the loss. Adam performs backpropagation.
ReduceLROnPlateau decreases the learning rate after validation stagnation, and
early stopping restores the lowest validation-loss state.

## Evaluation

Window predictions are mean-aggregated within each cut. Reported metrics are
calculated on cut-level predictions:

- MAE: mean absolute difference
- RMSE: root mean squared difference
- R-squared: variance explained

LOCO estimates are summarized across C1, C4, and C6. A mean-baseline is also
trained only on held-in cutter targets.
