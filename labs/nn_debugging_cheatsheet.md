# Neural network debugging cheat sheet and rules of thumb for real problems

**Neural Networks Online · reference sheet (Weeks 2–4)**

This sheet collects the practical rules used throughout the course. The first part covers moving from toy problems (XOR, the star, two moons) to real data; the second part is a symptom → check → fix table for training problems. Where a rule comes from a measurement in the course, the notebook is named. The remaining rules are common starting points, not laws: treat each one as a default to be checked on your own validation data.

Related material: [`week2/03_how_networks_learn.ipynb`](../week2/03_how_networks_learn.ipynb) (optimizers, schedules, batch size, initialization, seeds), [`week2/04_mlp_validation_and_hpo.ipynb`](../week2/04_mlp_validation_and_hpo.ipynb) (pipelines, cross-validation, nested CV), [`labs/leakage_lab.ipynb`](leakage_lab.ipynb) (leakage), [`labs/star_origami_lab.ipynb`](star_origami_lab.ipynb) (representation vs. optimization).

---

## Part A · Rules of thumb for real problems

### A1. Start with the data, not the model

| Toy problem (star, XOR) | Real problem |
| --- | --- |
| The true function is known | The function is unknown and the data are messy |
| 2 clean inputs, exact labels | Tens to thousands of features, label noise, missing values, drift |

1. **Look at the data first.** Histogram every feature, plot pairs, count missing values and duplicates, check units and ranges. Networks cannot take `NaN` and train poorly on features with very different scales.
2. **Fit a baseline first.** A logistic or linear regression and a random forest (or gradient boosting) take minutes. A network is worth its cost only if it beats them on the same validation design. If the baselines are near chance, the problem may be hard or the features uninformative; a network rarely rescues that.
3. **Check the class balance.** The star has 17% positives, and "always outside" already scores 83% accuracy with IoU = 0. Real data can be 1:100. Use metrics that expose the minority class (recall, F1, PR-AUC, IoU) and consider class weights or resampling of the training folds; increase weights moderately and check their effect on validation data.
4. **Check for leakage** before believing a good score: is every input available at prediction time, and was every fitted step fitted on training data only? ([`labs/leakage_lab.ipynb`](leakage_lab.ipynb).)

### A2. Architecture: start simple, add complexity only when needed

The star lab shows that a shallow network *can represent* a star but that the default training recipe does not find it, while a small deep network finds it with the same recipe. On real data, follow this order:

1. One hidden layer of 64–256 ReLU units. This is the baseline network.
2. If it underfits (training and validation error both high), add a second or third layer.
3. Tabular data: compare with gradient boosting (XGBoost, LightGBM, CatBoost) before going deeper; on small and medium tabular data sets boosting is often as good or better.
4. Images: use a CNN, not an MLP on raw pixels (Week 3).
5. Text and sequences: use an LSTM or a transformer (Week 4).

Further defaults:

- **Width vs. depth.** Width adds simultaneous folds; depth composes them (Week 3). With little data, prefer the smaller model and stronger regularization; deep networks need more data or strong priors (pretraining, convolution).
- **Normalization.** BatchNorm (or LayerNorm in transformers) usually helps deeper networks train. It is rarely needed for one or two hidden layers, and with very small batches the batch statistics are noisy.
- **Residual connections.** Essential for deep stacks: in the star lab, plain 10-block networks often collapse to a constant output while residual ones train (Week 3). Little benefit for 2–3 layers.
- **Activation.** ReLU by default; GELU or SiLU are common in transformers; sigmoid and tanh belong in output layers and gates, not in deep stacks of hidden layers.

### A3. Optimization: the settings that matter most

| Hyperparameter | Common starting point | When to change |
| --- | --- | --- |
| Learning rate | Adam, `1e-3` | Loss diverges or becomes `NaN`: divide by 10. Loss falls very slowly: multiply by 3. Tune it first; its good range depends on the optimizer (`03_how_networks_learn`, Section 5). |
| Schedule | Cosine decay, or `ReduceLROnPlateau` | Validation loss noisy at the end of training: decay the rate. |
| Batch size | 32–128 | Larger batches need a larger learning rate or more epochs to make the same progress. |
| Epochs | Generous maximum + `EarlyStopping(patience=10–20, restore_best_weights=True)` | Let early stopping choose; remember that the stopping epoch was chosen on validation data. |
| Optimizer | Adam; AdamW when using weight decay | SGD with momentum is competitive when well tuned, especially for CNNs. |
| Weight decay / L2 | `1e-4` to `1e-3` | Increase if training performance is much better than validation performance. |
| Initialization | Keras defaults (Glorot uniform, zero bias); He for deep ReLU stacks | Low-dimensional inputs: zero biases put every first-layer crease through the origin; random biases spread them (`03_how_networks_learn`, Section 9; star lab). |

```python
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=1e-6),
]
```

### A4. Regularization: fight overfitting in this order

1. **More data** (or data augmentation for images, audio and text).
2. **Early stopping**: the cheapest regularizer.
3. **Weight decay / L2**: `kernel_regularizer=keras.regularizers.l2(1e-4)` or AdamW.
4. **Dropout** 0.2–0.5 after hidden dense layers.
5. **A smaller model.**

Diagnosis: training accuracy 99% and validation 80% indicates overfitting (regularize, get data). Both around 70% indicates underfitting (larger model, longer training, better features), unless 70% is the best the inputs allow.

### A5. The real-world checklist

1. **Split first.** Train/validation/test (e.g. 60/20/20), stratified for classification; by time for time series; by group when rows share a source (patient, cell, batch). Do not touch the test set until the end.
2. **Clean** using training statistics: impute missing values, handle outliers (clip or transform long tails), remove duplicates across the split.
3. **Scale** inside a `Pipeline` (or a Keras `Normalization` layer adapted on the training data). Images: divide by 255. Leave one-hot columns unscaled.
4. **Baseline**: logistic/linear regression and a tree ensemble. Record their validation scores.
5. **Simple network**: one hidden layer of 128 units, Adam `1e-3`, batch 64, early stopping.
6. **Diagnose with curves**: training and validation loss per epoch (see Part B).
7. **Tune few things**: learning rate first, then size and regularization. Use random search or a tuner; tune on validation folds, not on the test set.
8. **Report correctly**: the metric that matches the goal (PR-AUC or F1 for rare positives, MAE for values), the validation design, and mean ± SD over seeds (and folds). Use the test set once.

### A6. When not to use a neural network

Prefer gradient boosting or a linear model when the data are tabular with fewer than roughly 100k rows and a moderate number of features, when you need a fast, cheap and stable baseline, or when interpretability requirements favour a simpler model. Networks are the default for images, audio, text and other high-dimensional signals, for very large data sets, and when you need learned embeddings or transfer learning.

### A7. From the star to real data

| Observation in the star lab | Real-world counterpart | What to do |
| --- | --- | --- |
| The default recipe plateaus at a pentagon although the network can represent a star | A model stuck at a mediocre solution | Change the training (initialization, learning-rate schedule, restarts), not only the architecture |
| Bias initialization decided where the first creases could start | Poor initialization for the input geometry | Check the initialization; scale inputs; consider random biases for low-dimensional inputs |
| 32 units passed on some seeds only; 48–64 on every seed | Results that depend on the seed | Report mean ± SD over seeds; restarts are a legitimate tool if the selection uses validation data |
| "Always outside" scores ≈ 83% accuracy with IoU = 0 | Imbalance hides failure | Use metrics that expose the minority class |
| Plain deep stacks collapse, residual ones train (Week 3) | Deep model worse than shallow | Add residual connections and normalization; check the gradient norms |

Final rule: *the architecture decides what can be represented; the training decides what is found; the data decide what is worth finding.* On real projects, most of the time goes to data preparation and validation design.

---

## Part B · Debugging cheat sheet: symptom → check → fix

### B1. "The decision boundary is too simple"

*Symptom:* the model draws a convex blob (circle, pentagon) when the data form a star, moons or a spiral; the metric plateaus.

| Check | If true, try | Why |
| --- | --- | --- |
| One hidden layer, all output weights $\ge 0$? `model.layers[-1].get_weights()[0]` | Check that training can produce negative output weights; try other seeds or initializations | With a single ReLU layer and non-negative output weights the output logit is a convex function of the input, so the region where it is *below* a threshold is convex. A non-convex positive region (a star) needs mixed-sign output weights. |
| Biases initialized at zero with low-dimensional inputs? | `bias_initializer=keras.initializers.RandomUniform(-1, 1)` (input scaled to about $[-1, 1]$) | Zero bias puts every first-layer crease through the origin at the start (`03_how_networks_learn`, Section 9). |
| Constant learning rate, short training? | Higher initial rate with cosine decay; more epochs; several restarts | In the star lab, initialization and schedule matter more than width alone. |
| Large class weight on the positive class? | Reduce it, compare on validation IoU/F1 | A heavy positive weight rewards large blobs that cover every positive point. |
| Too few units? | Increase width (with the fixes above), or add depth | Each ReLU adds one straight crease in the first layer. |

*Rule:* if the architecture can represent the answer but training does not find it, change the training before changing the model.

### B2. "The network is not learning at all"

*Symptom:* the loss is flat from the start; accuracy equals the majority-class rate; predictions are almost constant.

| Check | If true, try | Why |
| --- | --- | --- |
| Most ReLU outputs are zero? `(activations == 0).mean() > 0.9` | Lower the learning rate; check the initialization; Leaky ReLU | "Dead" ReLUs have zero gradient and stop learning. |
| Loss equals the entropy of the labels? | Compare with $-\bar y \log \bar y - (1-\bar y)\log(1-\bar y)$ | The network outputs the class prior everywhere (the collapse seen in plain deep stacks, Week 3). |
| Sigmoid or tanh in many hidden layers? | Use ReLU (or GELU) in hidden layers | Saturated activations give vanishing gradients. |
| Inputs unscaled (feature means or SDs far from 0 and 1)? | Standardize, fitting the scaler on training data | Large inputs saturate units and distort the loss surface. |
| Labels shuffled or misaligned with inputs? | Check a few `(x, y)` pairs by hand; try to overfit 10 examples | A network that cannot overfit a tiny subset has a bug. |
| Output activation and loss mismatched? | sigmoid + `binary_crossentropy`; softmax + `(sparse_)categorical_crossentropy`; linear output + `from_logits=True` | See `03_how_networks_learn`, Section 4. |

*Rule:* no gradient, no learning. Check activations, gradient norms and the loss–output pairing first.

### B3. "The loss becomes NaN or explodes"

| Check | If true, try | Why |
| --- | --- | --- |
| Learning rate too high? | Divide by 10; add warmup | Steps overshoot and grow. |
| `inf`/`NaN` in the data? | `np.isfinite(X).all()` | One bad value propagates. |
| Very deep network or recurrent network? | Gradient clipping: `keras.optimizers.Adam(clipnorm=1.0)` | Gradients can grow through many layers or time steps. |
| Custom loss with `log` or division? | Add a small epsilon; use built-in losses with `from_logits=True` | Numerical overflow. |

### B4. "Training accuracy 99%, validation accuracy 60%"

*Symptom:* overfitting.

| Check | If true, try | Why |
| --- | --- | --- |
| Many more parameters than training examples? | Smaller model, dropout, L2, early stopping, more data | The model memorizes the training set. |
| No validation curve? | `validation_data=...` and early stopping | Without it overfitting is invisible. |
| Validation data from a different distribution? | Check how the split was made (time, groups) | A large gap can also mean the validation set is different, not that the model overfits. |
| Validation score much *higher* than plausible? | Look for leakage | See [`labs/leakage_lab.ipynb`](leakage_lab.ipynb). |

*Rule:* if training performance is much better than validation performance, regularize or add data; if validation performance is suspiciously good, look for leakage.

### B5. "The deep network is worse than the shallow one"

| Check | If true, try | Why |
| --- | --- | --- |
| No residual connections in a deep stack? | Residual blocks $y = x + f(x)$ | The Jacobian of a residual block is $I + f'(x)$, so the gradient reaches early layers (Week 3). |
| Deep stack without normalization? | `Dense → BatchNormalization → ReLU` | Normalization usually stabilizes deep training. |
| Glorot initialization in a deep ReLU stack? | `kernel_initializer="he_normal"` | He initialization keeps the activation scale constant through ReLU layers (`03_how_networks_learn`, Section 9.3). |
| Same learning rate as the shallow model? | Lower it or add warmup | Deeper models often need a smaller or warmed-up learning rate. |
| Bottleneck layer narrower than the input? | Widen it | A narrow layer can discard information that later layers cannot recover (Week 3). |

*Rule:* depth needs trainability aids (residual connections, normalization, suitable initialization); one or two hidden layers rarely do.

### B6. "The loss goes down but the result looks wrong"

| Check | If true, try | Why |
| --- | --- | --- |
| Few training points near the decision boundary? | More data in that region | Gradient descent only fits where there are data. |
| Accuracy is the only metric under imbalance? | IoU, F1, PR-AUC, per-class recall | Accuracy can be high while the minority class is missed. |
| MSE used for classification? | Binary or categorical cross-entropy | With a sigmoid output the MSE gradient vanishes when the prediction is confidently wrong. |
| One seed only? | Several seeds; mean ± SD | The single run may be unrepresentative. |

*Rule:* the loss is not the goal. For 2D problems, always plot the decision surface; for real problems, look at the errors.

### Universal debugging workflow

1. **Look at the data.** Is the problem learnable from these inputs? Fit a baseline.
2. **Overfit a tiny subset** (10–100 examples). If the network cannot, there is a bug in data, labels, loss or output layer.
3. **Start simple**: one hidden layer, default optimizer, no tricks.
4. **Inspect** predictions on a few examples (constant? `NaN`?), activations (dead units?) and gradient norms (zero? huge?).
5. **Add complexity one change at a time** (width, depth, normalization, residual connections, regularization), checking validation performance after each.
6. **Always plot**: loss curves, decision surface (2D), confusion matrix, predicted vs. observed.
7. **Repeat over seeds** before concluding.

### Code snippets

```python
import numpy as np
import keras
import tensorflow as tf

# 1. Signs of the output weights (one hidden layer)
w_out = model.layers[-1].get_weights()[0].ravel()
print(f"negative output weights: {(w_out < 0).sum()}/{w_out.size}")

# 2. Fraction of inactive ReLU outputs in a hidden layer
probe = keras.Model(model.inputs, model.get_layer("hidden").output)
h = probe.predict(X_train, verbose=0)
print(f"fraction of zero activations: {(h == 0).mean():.2f}")
print(f"units never active on the training data: {(h.max(axis=0) == 0).sum()}")

# 3. Gradient norm per weight tensor (TensorFlow backend)
loss_fn = keras.losses.BinaryCrossentropy()
with tf.GradientTape() as tape:
    loss = loss_fn(y_train[:256], model(X_train[:256], training=True))
grads = tape.gradient(loss, model.trainable_variables)
for v, g in zip(model.trainable_variables, grads):
    print(f"{v.path:40s} {float(tf.norm(g)):.2e}")   # ~0 everywhere: no learning; very large: exploding

# 4. Decision surface for 2D inputs
xx, yy = np.meshgrid(np.linspace(-1, 1, 300), np.linspace(-1, 1, 300))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()], verbose=0).reshape(xx.shape)
plt.contourf(xx, yy, Z, levels=20, cmap="coolwarm"); plt.contour(xx, yy, Z, levels=[0.5], colors="k")
plt.scatter(X[:, 0], X[:, 1], c=y, s=2, cmap="coolwarm"); plt.gca().set_aspect("equal"); plt.show()
```

### Starting points by problem type

| Problem | Normalization | Residual connections | Class weights | Learning rate (Adam) |
| --- | --- | --- | --- | --- |
| One hidden layer, 2D non-convex toy problem | Not needed | No | Avoid large values | `1e-2` with a decaying schedule |
| MLP with 3+ hidden layers | Usually helpful | Yes if deeper than ~4 layers | If imbalanced; moderate | `1e-3` |
| Image CNN | BatchNorm | Yes (ResNet-style) | Rarely | `1e-3` with a schedule |
| Severe imbalance (1:100) | As for the architecture | As for the architecture | Yes, tuned on validation PR-AUC; or resample the training folds | As for the architecture |

**Golden rule:** if your model can represent the answer but does not learn it, the problem is optimization. Change the training, not only the model.

### Further reading

- Karpathy, A. (2019). *A Recipe for Training Neural Networks*. https://karpathy.github.io/2019/04/25/recipe/
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, chapter 11 (Practical methodology). MIT Press.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS Datasets and Benchmarks*.
- Santurkar, S., Tsipras, D., Ilyas, A., & Madry, A. (2018). How does batch normalization help optimization? *NeurIPS*.
- Stanford CS231n, *Neural Networks Part 3: Learning and Evaluation*. https://cs231n.github.io/neural-networks-3/
