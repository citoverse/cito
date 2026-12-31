#' DNN
#'
#' fits a custom deep neural network using the Multilayer Perceptron architecture. `dnn()` supports the formula syntax and allows to customize the neural network to a maximal degree.
#'
#' @param formula an object of class "\code{\link[stats]{formula}}": a description of the model that should be fitted
#' @param data matrix or data.frame with features/predictors and response variable
#' @param hidden hidden units in layers, length of hidden corresponds to number of layers
#' @param activation activation functions, can be of length one, or a vector of different activation functions for each layer
#' @param bias whether use biases in the layers, can be of length one, or a vector (number of hidden layers + 1 (last layer)) of logicals for each layer.
#' @param dropout dropout rate, probability of a node getting left out during training (see \code{\link[torch]{nn_dropout}})
#' @param custom custom network architecture, replaces the default MLP that is built from hidden, activation, bias, and dropout (these are ignored if custom is provided). Either an \code{\link[torch]{nn_module}} generator, an instantiated nn_module, or a list(module = generator, args = list(...), output_dim = integer). See details
#' @param loss loss after which network should be optimized: a name from the table in the section on loss functions, a family from the stats package, or a custom loss, either a function \code{function(pred, true)} or a \code{\link[torch]{nn_module}} with an inverse link, see the section on custom losses
#' @param custom_parameters List of parameters/variables to be optimized. Can be used in a custom loss function. See Vignette for example.
#' @param optimizer which optimizer used for training the network, for more adjustments to optimizer see \code{\link{config_optimizer}}
#' @param lr learning rate given to optimizer
#' @param lr_scheduler learning rate scheduler created with \code{\link{config_lr_scheduler}}
#' @param alpha mix of the elastic-net penalty between L1 (\code{alpha = 0}) and squared L2 (\code{alpha = 1}): \eqn{\lambda((1 - \alpha)\|W\|_1 + \alpha\|W\|_2^2)} for each weight matrix W. Must be between 0 and 1. See the Regularization section
#' @param lambda strength of the elastic-net penalty on the weights of the network (not the biases, embeddings or fixed effects), see alpha
#' @param validation percentage of data set that should be taken as validation set (chosen randomly). Alternatively, a vector containing the indices of the validation samples can be provided.
#'   With \code{bootstrap}, the validation rows are held out once, before resampling, and every replicate is bootstrapped from the remaining rows and validated on the same held-out rows; with \code{bootstrap_blocking_variable}, a fraction is a fraction of the blocks and whole blocks are held out, while validation indices are held out as given, and the other rows of their blocks are resampled with their block. A bootstrapped model needs at least two validation rows.
#' @param batchsize number of samples that are used to calculate one learning rate step, default is 10% of the training data
#' @param shuffle if TRUE, data in each batch gets reshuffled every epoch
#' @param epochs epochs the training goes on for
#' @param weights weights or other values (can be also a matrix) that the likelihood has access to. Only custom loss functions with a \code{weights} argument accept them.
#' @param early_stopping if set to an integer, training stops when the loss has not improved on its best value for the specified number of epochs. The validation loss is used when a validation set is available, otherwise the training loss is used. When training stops early, the model uses the weights of the best epoch (\code{use_model_epoch = "best"}); \code{continue_training()} continues from the last epoch.
#' @param burnin training is aborted if the training loss is not below the baseline loss after burnin epochs
#' @param baseloss baseloss, if null baseloss corresponds to intercept only models
#' @param device device on which network should be trained on. mps correspond to M1/M2 GPU devices.
#' @param plot plot training loss
#' @param verbose print training and validation loss of epochs
#' @param bootstrap bootstrap neural network or not, numeric corresponds to number of bootstrap samples
#' @param bootstrap_parallel parallelize (CPU) bootstrapping
#' @param bootstrap_blocking_variable variable/vector that will be used for blocked bootstrapping (should be a factor)
#' @param tuning tuning options created with \code{\link{config_tuning}}
#' @param hooks list of functions that are executed after each epoch (can be used to calculate summary statistics after each epoch)
#' @param ce whether to calculate the conditional effects after training. TRUE calculates them on at most 5000 observations, and on fewer if the model has many features (the stored effects grow with the number of features squared); a number sets the number of observations directly. FALSE turns them off, in which case \code{\link{conditionalEffects}} and the "ce"/"ale" importances calculate them on demand.
#' @param ce_method analytical or finite method
#' @param X Feature matrix or data.frame, alternative data interface
#' @param Y Response vector, factor, matrix or data.frame, alternative data interface
#' @param metrics \code{NULL} (default), or performance metrics computed once per epoch next to the loss: a character
#'   vector of built-in metrics, or a named list of built-in names and functions \code{function(pred, true)}, see the section on metrics
#' @param metrics_train if TRUE, the metrics are also computed on the training data, from the minibatch outputs of each epoch
#' @param checkpoints NULL (default) or checkpoints created with \code{\link{config_checkpoints}}: the training is saved to a folder while it runs and can be resumed with \code{\link{load_checkpoint}} and \code{\link{continue_training}}
#' @param masking \code{NULL} or a one-sided formula naming the predictors that are hidden at random during
#'   training (\code{.} = all numeric predictors that enter only as plain terms). Responses that are also predictors in \code{formula} are
#'   always masked. See the section on input masking.
#'
#' @section How neural networks work:
#' In Multilayer Perceptron (MLP) networks, each neuron is connected to every neuron in the previous layer and every neuron in the subsequent layer. The value of each neuron is computed using a weighted sum of the outputs from the previous layer, followed by the application of an activation function. Specifically, the value of a neuron is calculated as the weighted sum of the outputs of the neurons in the previous layer, combined with a bias term. This sum is then passed through an activation function, which introduces non-linearity into the network. The calculated value of each neuron becomes the input for the neurons in the next layer, and the process continues until the output layer is reached. The choice of activation function and the specific weight values determine the network's ability to learn and approximate complex relationships between inputs and outputs.
#'
#' Therefore the value of each neuron can be calculated using: \eqn{ a (\sum_j{ w_j * a_j})}. Where \eqn{w_j} is the weight and \eqn{a_j} is the value from neuron j to the current one. a() is the activation function, e.g. \eqn{ relu(x) = max(0,x)}
#'
#' @section Training and convergence of neural networks:
#'
#' Ensuring convergence can be tricky when training neural networks. Their training is sensitive to a combination of the learning rate (how much the weights are updated in each optimization step), the batch size (a random subset of the data is used in each optimization step), and the number of epochs (number of optimization steps). Typically, the learning rate should be decreased with the size of the neural networks (depth of the network and width of the hidden layers). We provide a baseline loss (intercept only model) that can give hints about an appropriate learning rate:
#'
#' ![](learningrates.jpg "Learning rates")
#'
#' If the training loss of the model doesn't fall below the baseline loss, the learning rate is either too high or too low. If this happens, try higher and lower learning rates.
#'
#' A common strategy is to try (manually) a few different learning rates to see if the learning rate is on the right scale.
#'
#' See the troubleshooting vignette (\code{vignette("B-Training_neural_networks")}) for more help on training and debugging neural networks.
#'
#'
#' @details
#'
#' # Loss functions / Likelihoods
#'
#' We support loss functions and likelihoods for different tasks:
#'
#' | Name| Explanation| Example / Task| Data Type |
#' | :--- | :--- | :--- | :--- |
#' | mse | mean squared error |Regression, predicting continuous values| `numeric` (vector, matrix, or data.frame) |
#' | mae | mean absolute error | Regression, predicting continuous values | `numeric` (vector, matrix, or data.frame) |
#' | cross-entropy | categorical cross entropy |Multi-class, species classification| `factor` or `character` (vector, or 1-column matrix/data.frame) |
#' | softmax | categorical cross entropy (deprecated alias for `cross-entropy`) | Multi-class, species classification | `factor` or `character` (vector, or 1-column matrix/data.frame) |
#' | gaussian | Normal likelihood | Regression, residual error is also estimated (similar to `stats::lm()`)	| `numeric` (vector, matrix, or data.frame) |
#' | binomial | Binomial likelihood | Classification/Logistic regression, mortality| `factor`/`character` (vector or 1-column matrix/data.frame), a 0/1 vector, or `integer` matrix/data.frame of successes and failures: 2 columns (successes, failures) for one response, 2J columns for J responses (the successes of all J responses, then their failures in the same order, e.g. `cbind(s1, s2, s3, f1, f2, f3)`), so the number of trials `s + f` can differ between rows and responses |
#' | bernoulli | Bernoulli likelihood | Classification, binary (0/1) outcome per observation | `integer` (0/1 only), vector, matrix, or data.frame |
#' | poisson | Poisson likelihood |Regression, count data, e.g. species abundances| `numeric` (vector, matrix, or data.frame); not enforced as integer |
#' | nbinom | Negative binomial likelihood | Regression, count data with dispersion parameter | `numeric` (vector, matrix, or data.frame); not enforced as integer |
#' | mvp | multivariate probit model | joint species distribution model, multi species (presence absence); `predict(type = "response")` returns the marginal occurrence probability, with the latent factors integrated out | `integer` (0/1 only) matrix/data.frame with \eqn{\ge}2 columns; vectors/factors not accepted |
#' | multinomial | Multinomial likelihood | step selection in animal movement models | `factor`/`character` (vector or 1-column matrix/data.frame), or `integer` matrix/data.frame with \eqn{\ge}2 columns |
#' | clogit | conditional binomial | step selection in animal movement models | `factor`/`character` (vector or 1-column matrix/data.frame), or `integer` matrix/data.frame with \eqn{\ge}2 columns |
#'
#' # Custom losses
#'
#' A custom loss is the negative log-likelihood (or any other loss) per observation, computed from the network output \code{pred} (the link scale, as for the built-in losses) and the response \code{true}. It can be given in two forms:
#'
#' | Form | Example | Inverse link for \code{predict(type = "response")} |
#' | :--- | :--- | :--- |
#' | function | `function(pred, true) (pred - true)^2` | none: \code{type = "response"} returns the link scale, with a warning |
#' | \code{\link[torch]{nn_module}} | `nn_module(forward = function(pred, true) ..., invlink = function(x) torch_sigmoid(x))` | the module's \code{invlink()} |
#'
#' The module is given as generator, the result of \code{nn_module()}; cito creates one instance per fit (also per bootstrap replicate, tuning fold and parallel worker), and an instance is refused. Its \code{forward(pred, true)} returns the loss, \code{invlink(x)} maps the link scale to the response scale and is used by \code{predict(type = "response")} and the xAI methods, and the optional \code{link(x)} is its inverse, used for the baseline loss of an intercept-only model (without it, the response means are taken as link values). Parameters of the module (\code{nn_parameter()}) are trained together with the network, so a module replaces \code{custom_parameters}; they are stored in \code{fit$loss$module}. A \code{weights} argument of \code{forward()} receives the observation weights, as for a function. See the examples.
#'
#' # Missing values
#'
#' With several response columns and an elementwise loss (mse, mae, gaussian, bernoulli, poisson, nbinom, or a custom function that returns one value per observation and response), \code{NA} in a response is not scored: the loss, the baseline loss and \code{logLik()} use the observed cells, and the row stays in the training data with its observed responses. \code{residuals()} returns \code{NA} for those cells. The joint losses (cross-entropy, multinomial, clogit, mvp) and binomial cannot score part of a row, so rows with \code{NA} in the response are removed, as are rows with \code{NA} in a predictor that is not masked (see the section on masking); a message gives the number of removed rows. To remove all incomplete rows as in cito <= 1.3, use \code{data[complete.cases(data), ]} before fitting. In \code{cnn()} and \code{mmn()}, \code{NA} in the response needs an elementwise loss.
#'
#' # Additional structures in the formula
#'
#' Two special terms change how predictors enter the model:
#'
#' | Structure | Syntax | What it does | Typical use |
#' | :--- | :--- | :--- | :--- |
#' | Embedding, \code{\link{e}} | `Y ~ X1 + X2 + e(Site, dim = 2)` | every level of a factor gets a learned vector of `dim` numbers that enters the network as additional input | grouping variables with many levels: sites, plots, individuals, species, years |
#' | Fixed effect, \code{\link{fe}} | `Y ~ X1 + X2 + fe(Temp + I(Temp^2))` | the terms bypass the network and are added linearly on the link scale, \eqn{\eta = f(X) + \beta^T x_{fe}} | effects that should be reported as coefficients, or that are known to be linear |
#'
#' Both can be combined, e.g. `dnn(Y ~ . + fe(Temp) + e(Site))`. A variable in `fe()` enters only the linear part.
#'
#' **Why embeddings.** One-hot coding (or contrasts) treats every level of a factor as equally distinct: no level is
#' closer to any other. An embedding represents each level by a vector of `dim` coordinates that is estimated together
#' with the network (Guo and Berkhahn, 2016, \doi{10.48550/arXiv.1604.06737}), so the model can discover which levels
#' behave similarly and place them close together. The coordinates are passed to the first hidden layer together with
#' the other predictors, and because the network learns the interactions itself, they modulate all effects jointly and
#' non-linearly. This is like a joint, non-linear random effect on everything: a random intercept or slope lets a group
#' deviate in one effect, and similarity learned for one predictor does not carry over to another, whereas an
#' embedding maps all differences between the groups into a `dim`-dimensional space. The network learns how similar
#' the groups are in their response and whether they differ at all. Similar to an ordination, groups with similar
#' responses lie close together in the embedding space, so the fitted embeddings can be inspected afterwards
#' (`coef(model)[[1]]$e_1.weight`, one row per level; see \code{\link{e}} for a biplot of the effects).
#'
#' `dim` controls how much structure the embedding can capture and can be tuned. `e(lambda = , alpha = )` regularizes
#' the embeddings separately from the network. Embeddings are identified only up to rotation, reflection and scale:
#' two fits of the same data give the same configuration in different coordinates, so align them (e.g. Procrustes)
#' before comparing, and inspect them across several refits. Embeddings can also be fixed, e.g. to trait or
#' phylogenetic coordinates, with `e(weights = , train = FALSE)`.
#'
#' **Why fixed effects.** A DNN learns every effect flexibly, which makes single effects hard to report. `fe()` adds
#' selected terms as in a GLM, while the network models the rest: \eqn{\beta} is returned by `coef(model)$fixed_effects`
#' and is estimated like a parametric term in a GAM. The intercept comes from the network. The fixed effects are not
#' regularized by the global `lambda`, only by `fe(lambda = )`. If the fixed-effect variables are correlated with the
#' network inputs, a strongly regularized network can bias \eqn{\beta}; see \code{\link{fe}} for details.
#'
#' # Finding the right architecture
#'
#' As with the learning rate, there is no definitive guide to choosing the right architecture for the right task. However, there are some general rules/recommendations: In general, wider, and deeper neural networks can improve generalization - but this is a double-edged sword because it also increases the risk of overfitting. So, if you increase the width and depth of the network, you should also add regularization (e.g., by increasing the lambda parameter, which corresponds to the regularization strength). Furthermore, in [Pichler & Hartig, 2023](https://arxiv.org/abs/2306.10551), we investigated the effects of the hyperparameters on the prediction performance as a function of the data size. For example, we found that the `selu` activation function outperforms `relu` for small data sizes (<100 observations).
#'
#' We recommend starting with moderate sizes (like the defaults), and if the model doesn't generalize/converge, try larger networks along with a regularization that helps minimize the risk of overfitting (see \code{vignette("B-Training_neural_networks")} ).
#'
#'
#' # Overfitting
#'
#' Overfitting means that the model fits the training data well, but generalizes poorly to new observations. We can use the validation argument to detect overfitting. If the validation loss starts to increase again at a certain point, it often means that the models are starting to overfit your training data:
#'
#' ![](overfitting.jpg "Overfitting")
#'
#' **Solutions**:
#'
#' \itemize{
#'   \item Re-train with epochs = point where model started to overfit
#'   \item Early stopping, stop training when model starts to overfit, can be specified using the `early_stopping=…` argument
#'   \item Use regularization (dropout or elastic-net, see next section)
#' }
#'
#' # Metrics
#'
#' `metrics` adds performance metrics to the loss, computed once per epoch on the validation set from the predictions of the validation loop (no extra forward pass), or on the training minibatches of the epoch if there is no validation set. `metrics_train = TRUE` adds them for the training data as well; these come from the minibatch outputs during the epoch, with dropout active and weights that change within the epoch, so they are approximate. Early stopping, the best epoch and hyperparameter tuning still use the loss.
#'
#' Built-in metrics and the losses they are available for:
#'
#' | Loss | Built-in metrics |
#' | :--- | :--- |
#' | bernoulli, binomial | `"auc"`, `"logloss"`, `"tjur"`, `"accuracy"` |
#' | mvp | `"auc"`, `"logloss"`, `"tjur"` |
#' | cross-entropy, multinomial, clogit | `"accuracy"` |
#' | mse, mae, gaussian | `"rmse"`, `"r2"` |
#' | poisson, nbinom | `"rmse"`, `"spearman"` |
#' | custom loss | custom metrics only |
#'
#' | Metric | Definition |
#' | :--- | :--- |
#' | `"auc"` | area under the ROC curve, rank-based; NA if a response has only one class in the scored set |
#' | `"logloss"` | binary cross-entropy of the predicted probability and the observed 0/1 outcome (for binomial, the observed proportion of successes) |
#' | `"tjur"` | Tjur's R2: mean predicted probability of the presences minus that of the absences (observed proportion \eqn{\ge} 0.5 counts as presence); NA with one class |
#' | `"accuracy"` | share of correct classes: the most probable class for cross-entropy, multinomial and clogit, a threshold of 0.5 on prediction and observed proportion for bernoulli and binomial |
#' | `"rmse"` | root mean squared error on the response scale |
#' | `"r2"` | \eqn{1 - \sum(y - \hat{y})^2 / \sum(y - \bar{y})^2} |
#' | `"spearman"` | Spearman rank correlation of observed and predicted counts |
#'
#' A built-in that does not fit the loss is an error. A custom metric is a named function `function(pred, true)`: `pred` are the predictions on the response scale (n x outputs matrix; the link scale for a custom loss function, which has no inverse link), `true` the response as the loss formats it (e.g. class indices for cross-entropy, successes and failures for binomial), NA where the response is not observed. It returns one value, or one per response. Metrics are unweighted. With the response as input (`masking`), the metrics are computed on the hidden cells only, as the loss: a response shown to the network would make them optimistic. Responses that are not inputs count wherever they are observed.
#'
#' The values are stored in `fit$metrics`, a data.frame with the columns epoch, set ("train" or "valid"), metric, response and value; with several responses there is one row per response and one with response "mean" (mean over responses), which is printed and plotted as a second panel of the training plot. \code{\link{continue_training}} appends to it.
#'
#' ```
#' fit = dnn(Species ~ ., data = iris, loss = "cross-entropy", validation = 0.2, metrics = "accuracy")
#' fit = dnn(cbind(Y1, Y2) ~ ., data = df, loss = "bernoulli", validation = 0.2,
#'           metrics = list("auc", prevalence = function(pred, true) colMeans(pred)))
#' fit$metrics
#' ```
#'
#' # Regularization
#'
#' Elastic Net regularization combines the strengths of L1 (Lasso) and L2 (Ridge) regularization. It introduces a penalty term that encourages sparse weight values while maintaining overall weight shrinkage. By controlling the sparsity of the learned model, Elastic Net regularization helps avoid overfitting while allowing for meaningful feature selection. We advise using elastic net (e.g. lambda = 0.001 and alpha = 0.2).
#'
#' The penalty \eqn{\lambda((1 - \alpha)\|W\|_1 + \alpha\|W\|_2^2)} is applied in the optimizer step, not added to the loss (the
#' reported training loss is the data loss). The L2 part enters the gradient as \eqn{2\lambda\alpha W}. The L1 part is a proximal
#' (soft-thresholding) step after each optimizer step, so weights become exactly zero; the threshold is \eqn{\lambda(1 - \alpha)} times the step the optimizer takes per unit of gradient
#' (`lr` for `"sgd"`, `lr/(1 - momentum)` with momentum, the per-weight step of Adam for `"adam"`). For `"adadelta"`, `"adagrad"`, `"rmsprop"`, `"rprop"`, and
#' `"ignite_adam"` the L1 part enters the gradient as a subgradient and gives no exact zeros. Biases and weights that are not trained (`e(train = FALSE)`, frozen
#' transfer-learning layers) are never penalized; embeddings and fixed effects are penalized only by their own `e(lambda, alpha)` and `fe(lambda, alpha)`.
#' A `weight_decay` set in \code{\link{config_optimizer}} is applied by torch on top of `lambda`. Before cito 1.3 the L2 part was the Euclidean norm of each weight matrix, not its square, and the embeddings in `dnn()` were penalized by `lambda` as well.
#'
#' Dropout regularization helps prevent overfitting by randomly disabling a portion of neurons during training. This technique encourages the network to learn more robust and generalized representations, as it prevents individual neurons from relying too heavily on specific input patterns. Dropout has been widely adopted as a simple yet effective regularization method in deep learning.
#'
#' By utilizing these regularization methods in your neural network training with the cito package, you can improve generalization performance and enhance the network's ability to handle unseen data. These techniques act as valuable tools in mitigating overfitting and promoting more robust and reliable model performance.
#'
#' # Uncertainty
#'
#' We can use bootstrapping to generate uncertainties for all outputs. Bootstrapping can be enabled by setting `bootstrap = ...` to the number of bootstrap samples to be used. Note, however, that the computational cost can be excessive.
#'
#' In some cases it may be worthwhile to parallelize bootstrapping, for example if you have a GPU and the neural network is small. Parallelization for bootstrapping can be enabled by setting the `bootstrap_parallel = ...` argument to the desired number of calls to run in parallel.
#'
#' The parallel options of cito start fresh R sessions (PSOCK clusters). Forked processes (\code{parallel::mclapply()}, \code{future::multicore}) share torch's thread pools with the parent, which do not survive the fork: cito runs single-threaded in a forked child, which makes fitting and prediction work as long as the parent session has not run a backward pass. Once the parent has trained a model or computed conditional effects with cito, training and conditional effects in a forked child would deadlock (mlverse/torch#1044), and cito stops with an error instead; prediction still works. A backward pass by other torch code in the parent is not detected, and the child then hangs. Use a PSOCK cluster (\code{parallel::makePSOCKcluster()}, \code{future::multisession}) or \code{callr} for that.
#'
#' # Custom Optimizer and Learning Rate Schedulers
#'
#' When training a network, you have the flexibility to customize the optimizer settings and learning rate scheduler to optimize the learning process. In the cito package, you can initialize these configurations using the \code{\link{config_lr_scheduler}} and \code{\link{config_optimizer}} functions.
#'
#' \code{\link{config_lr_scheduler}} allows you to define a specific learning rate scheduler that controls how the learning rate changes over time during training. This is beneficial in scenarios where you want to adaptively adjust the learning rate to improve convergence or avoid getting stuck in local optima.
#'
#' Similarly, the \code{\link{config_optimizer}} function enables you to specify the optimizer for your network. Different optimizers, such as stochastic gradient descent (SGD), Adam, or RMSprop, offer various strategies for updating the network's weights and biases during training. Choosing the right optimizer can significantly impact the training process and the final performance of your neural network.
#'
#'
#' # Hyperparameter tuning
#'
#' We have implemented experimental support for hyperparameter tuning. We can mark hyperparameters that should be tuned by cito by setting their values to `tune()`, for example `dnn (..., lr = tune()`. [tune()] is a function that creates a range of random values for the given hyperparameter. You can change the maximum and minimum range of the potential hyperparameters or pass custom values to the `tune(values = c(....))` function. The following table lists the hyperparameters that can currently be tuned:
#'
#'   | Hyperparameter| Example| Details |
#'   | :--- | :--- | :--- |
#'   | hidden | `dnn(…,hidden=tune(10, 20, fixed=’depth’))` |Depth and width can be both tuned or only one of them, if both of them should be tuned, vectors for lower and upper #' boundaries must be provided (first = number of nodes)|
#'   | bias | `dnn(…, bias=tune())` | Should the bias be turned on or off for all hidden layers |
#'   | lambda | `dnn(…, lambda = tune(0.0001, 0.1))` |lambda will be tuned within the range (0.0001, 0.1)|
#'   | alpha | `dnn(…, alpha = tune(0.2, 0.4))` |alpha will be tuned within the range (0.2, 0.4)|
#'   | activation | `dnn(…, activation = tune())`  |	activation functions of the hidden layers will be tuned|
#'   | dropout | `dnn(…, dropout = tune())`  | Dropout rate will be tuned (globally for all layers)|
#'   | lr | `dnn(…, lr = tune())`  |Learning rate will be tuned|
#'   | batchsize | `dnn(…, batchsize = tune())`  | batch size will be tuned |
#'
#'   The hyperparameters are tuned by random search (i.e., random values for the hyperparameters within a specified range) and by cross-validation. The exact tuning regime can be specified with [config_tuning].
#'
#' Note that hyperparameter tuning can be expensive. We have implemented an option to parallelize hyperparameter tuning, including parallelization over one or more GPUs (the hyperparameter evaluation is parallelized, not the CV). This can be especially useful for small models. For example, if you have 4 GPUs, 20 CPU cores, and 20 steps (random samples from the random search), you could run `dnn(..., device="cuda",lr = tune(), batchsize=tune(), tuning=config_tuning(parallel=20, NGPU=4)`, which will distribute 20 model fits across 4 GPUs, so that each GPU will process 5 models (in parallel).
#'
#' As this is an experimental feature, we welcome feature requests and bug reports on our github site.
#'
#' For the custom values, all hyperparameters except for the hidden layers require a vector of values. Hidden layers expect a two-column matrix where the first column is the number of hidden nodes and the second column corresponds to the number of hidden layers.
#'
#' # Custom architectures
#'
#' Instead of the default MLP, a custom \code{\link[torch]{nn_module}} can be passed via the `custom` argument. The module must fulfill the following contract:
#'
#' - If the initialize method has arguments named `input`, `output`, or `embeddings`, they are filled in automatically by cito (unless provided in `args`): `input` = number of columns of the model.matrix built from the formula (for cnn() the input shape), `output` = the output dimension expected by the loss (within mmn(): `output_dim`), `embeddings` = named vector with the number of levels of each e() term. This way the number of predictors does not have to be hard coded in the custom module.
#' - forward(x) receives a 2D float tensor (batch, ncol(X), i.e. the columns of the model.matrix built from the formula) and must return a 2D tensor (batch, output), where output matches the dimension expected by the loss (checked at fit time).
#' - The output must be on the link scale, i.e. the raw output of the last linear layer. Do not apply softmax/sigmoid/exp in the forward method, the loss functions apply the (inverse) link internally (e.g. the cross-entropy loss applies softmax, the poisson loss applies exp) and \code{predict(..., type = "response")} returns predictions on the response scale via the loss' invlink. Applying the link twice prevents the model from converging properly.
#' - If embeddings (e()) are used in the formula, forward(x, z) receives a second 2D long tensor with the 1-based factor codes (one column per e() term, in formula order). Embedding layers, including their initialization and regularization, must be handled inside the custom module, e(weights=), e(train=), e(lambda=), and e(alpha=) are therefore not supported.
#' - The forward method should be differentiable with respect to x if conditionalEffects/summary are to be used.
#' - lambda/alpha regularization is applied to all parameters of the custom module with more than one dimension.
#' - If a generator is passed (recommended), the model can be saved/loaded with saveRDS as usual, but the generator's enclosing environment must not capture torch tensors. If an instantiated module is passed, it is serialized via \code{\link[torch]{torch_serialize}} internally.
#' - Architecture hyperparameters (hidden, activation, bias, dropout) are ignored and cannot be tuned; tuning of training hyperparameters (lr, lambda, alpha, batchsize) is still supported.
#'
#' # Activation functions
#'
#' Supported activation functions:  "relu", "leaky_relu", "tanh", "elu", "rrelu", "prelu", "softplus", "celu", "selu", "gelu", "relu6", "sigmoid", "softsign", "hardtanh", "tanhshrink", "softshrink", "hardshrink", "log_sigmoid"
#'
#'
#'
#' # Training on graphic cards
#'
#' If you have an NVIDIA CUDA-enabled device and a CUDA build of 'torch', you can take advantage of GPU acceleration for training your neural networks (\code{device = "cuda"}). The supported CUDA versions depend on the installed 'torch' version.
#' For detailed installation instructions and more information on utilizing GPUs for training, please refer to the [mlverse: 'torch' documentation](https://torch.mlverse.org/docs/articles/installation.html).
#'
#' Note: GPU training is optional, and the package can still be used for training on CPU even without CUDA and cuDNN installations.
#'
#' # Input masking and conditional predictions
#'
#' Masking trains one network that predicts from any subset of its inputs. It serves two purposes:
#' predictors that are missing for some sites (in training or at prediction time), and conditional
#' predictions, where some responses are observed at a site and the others are predicted given them
#' (e.g. species that were recorded at a site inform the prediction of the species that were not
#' surveyed). \code{masking} is a one-sided formula with names and \code{+} only: \code{masking = ~ temp + prec}
#' masks two predictors and \code{masking = ~ .} all numeric predictors that enter only as plain terms. A response
#' that is also a predictor in the formula, \code{dnn(cbind(sp1, sp2, sp3) ~ temp + sp1 + sp2 + sp3)}, is
#' given to the network as input and always masked (see below).
#'
#' ## The training scheme
#'
#' For every row of a minibatch a rate \eqn{p \sim U(0,1)} is drawn, and every masked input of that row
#' is hidden with probability \eqn{p}. Rows with \eqn{p} near 0 show (almost) everything, rows with
#' \eqn{p} near 1 hide (almost) everything, so the network sees every amount of missing information
#' during training. A hidden input enters the network as 0 together with an indicator column that is 1
#' when the value is unknown, so the network can tell a hidden value from an observed 0. \code{NA} (or
#' \code{NaN}) in a masked input is unknown in the same way, in training and in \code{predict()}, and
#' does not drop the row. The rows of the validation set get one mask, drawn once from the same scheme
#' and kept for the whole training (and for \code{\link{continue_training}} on the same data), so the
#' training and the validation loss measure the same quantity and the validation loss is comparable
#' between epochs.
#'
#' ## Masked predictors
#'
#' Masked predictors must be numeric and enter the formula only as plain terms, not in factors,
#' transformations (\code{log(x)}, \code{I(x^2)}) or interactions. \code{predict()} with \code{NA} in a
#' masked predictor predicts without it. \code{\link{conditionalEffects}}, \code{\link{PDP}} and
#' \code{\link{ALE}} are computed on the rows in which no masked predictor is unknown.
#'
#' ## The response as input (MLP++, conditional multi-species predictions)
#'
#' Responses that also appear on the right-hand side of the formula are given to the network as inputs and
#' are always hidden at random by the same scheme; naming them in \code{masking} as well is allowed and changes
#' nothing. The loss scores such a response only in the cells where it was hidden: the network never learns to
#' copy an input to the output, but learns to predict each response from the predictors and from whatever
#' subset of the other responses is shown. This is the conditional multilayer perceptron (MLP++):
#' \code{dnn(cbind(sp1, sp2, sp3) ~ temp + prec + sp1 + sp2 + sp3, data = d, loss = "bernoulli")}. With the
#' X/Y interface, response columns in \code{X} (matched by name, equal to those in \code{Y}) do the same:
#' \code{dnn(X = cbind(env, Y), Y = Y, loss = "bernoulli")}. \code{.} on the right-hand side does not include
#' the responses (as in \code{lm()}), so they are named explicitly, and a response must enter as a plain term.
#' Responses that are no predictors are scored in every row.
#' The reported training and validation loss is the mean over the scored cells (in validation pooled
#' over the whole validation set), so it is not comparable with the loss of a model without masking.
#'
#' \code{predict(fit, newdata)} conditions on the responses in \code{newdata}, as on any predictor: the
#' observed values are given, \code{NA} cells and absent columns are unknown and predicted. Responses given in
#' \code{newdata} are not predicted and are returned as \code{NA}; if every one is given, \code{predict()}
#' warns. \code{predict(fit)} without \code{newdata}, and \code{newdata} without the response columns, treat
#' all responses as unknown and predict every response from the predictors alone (the unconditional
#' prediction, which the network learned from the rows in which all responses were hidden). To predict every
#' species given all others, call \code{predict()} once per species with that species set to \code{NA} in
#' \code{newdata}.
#'
#' \code{NA} in a response column given as input (a species not surveyed at a site) is unknown and never
#' scored, so the row is kept; a response column that is \code{NA} in every row stops with an error.
#' \code{NA} in other response columns is not scored either (see "Missing values").
#'
#' The methods for fitted models use the unconditional prediction: \code{fitted()}, \code{residuals()},
#' \code{logLik()} and \code{simulate()} without \code{newdata} are computed with all responses unknown, and
#' \code{logLik()} sums over the observed cells only. Prediction intervals are unconditional and need the
#' response columns of \code{newdata} to be \code{NA} or absent. \code{\link{conditionalEffects}},
#' \code{\link{PDP}}, \code{\link{ALE}} and permutation importance (\code{summary()}) set the responses to
#' unknown, also in data given to them, and refer to the unconditional prediction.
#'
#' Restrictions: a response can be a predictor only with several response columns, the loss must
#' be elementwise (\code{"mse"}, \code{"mae"}, \code{"gaussian"}, \code{"bernoulli"}, \code{"poisson"},
#' \code{"nbinom"} or a custom function), and \code{weights} are not supported. \code{fe()} is not available with masking.
#'
#' Bootstrap and tuning: every bootstrap replicate is a model of its own and draws its own random masks;
#' \code{predict(newdata = )} on a bootstrapped model conditions every replicate on the responses in
#' \code{newdata} and aggregates the conditional predictions. In hyperparameter tuning, a held-out fold is
#' scored like the validation set: each row gets one random mask from the training scheme, the visible
#' responses are given to \code{predict()}, and the loss is summed over the hidden cells. \code{summary()}
#' warns that the responses are also predictors: its effects and importances refer to the unconditional
#' prediction.
#'
#' For images, alone or with tabular data, use \code{\link{mmn}} with the responses as a \code{dnn()} term;
#' \code{mmn(masking = )} can also hide whole modalities.
#'
#' @return An S3 object of class \code{"citodnn"} is returned. It is a list containing everything there is to know about the model and its training process.
#' The list consists of the following attributes:
#' \item{net}{An object of class "nn_module". Originates from the torch package and represents the core object of this workflow.}
#' \item{call}{The original function call.}
#' \item{loss}{An object of class "nn_module". Contains all relevant information for the loss function, e.g. parameters and a function (format_Y) that transforms target data.}
#' \item{data}{A list. Contains the data used for the training of the model.}
#' \item{model_properties}{A list of properties, that define the architecture of the model.}
#' \item{training_properties}{A list of all training hyperparameters used the last time the model was trained.}
#' \item{losses}{A data.frame containing training and validation losses of each epoch.}
#' \item{metrics}{A data.frame of the performance metrics per epoch, see \code{metrics}; NULL if none were requested.}
#' \item{best_epoch_net_state_dict}{Serialized state dict of net from the best training epoch.}
#' \item{best_epoch_loss_state_dict}{Serialized state dict of loss from the best training epoch.}
#' \item{last_epoch_net_state_dict}{Serialized state dict of net from the last training epoch.}
#' \item{last_epoch_loss_state_dict}{Serialized state dict of loss from the last training epoch.}
#' \item{use_model_epoch}{String, either "best" or "last". Determines whether the parameters (e.g. weights, biases) from the best or the last training epoch are used (e.g. for prediction).}
#' \item{loaded_model_epoch}{String, shows from which training epoch the parameters are currently loaded in \code{net} and \code{loss}.}

#' @import checkmate
#' @example /inst/examples/dnn-example.R
#' @author Christian Amesoeder, Maximilian Pichler
#' @seealso \code{\link{predict.citodnn}}, \code{\link{plot.citodnn}},  \code{\link{coef.citodnn}},\code{\link{print.citodnn}}, \code{\link{summary.citodnn}}, \code{\link{continue_training}}, \code{\link{analyze_training}}, \code{\link{PDP}}, \code{\link{ALE}},
#' @export
dnn <- function(formula = NULL,
                data = NULL,
                hidden = c(50L, 50L),
                activation = "selu",
                bias = TRUE,
                dropout = 0.0,
                custom = NULL,
                loss = c("mse", "mae", "cross-entropy", "bernoulli", "gaussian", "binomial", "poisson", "mvp", "nbinom", "multinomial", "clogit", "softmax"),
                custom_parameters = NULL,
                optimizer = c("sgd","adam","adadelta", "adagrad", "rmsprop", "rprop", "ignite_adam"),
                lr = 0.01,
                lr_scheduler = NULL,
                alpha = 0.5,
                lambda = 0.0,
                validation = 0,
                batchsize = NULL,
                shuffle = TRUE,
                epochs = 100,
                weights = NULL,
                early_stopping = Inf,
                burnin = Inf,
                baseloss = NULL,
                device = c("cpu","cuda", "mps"),
                plot = TRUE,
                verbose = TRUE,
                bootstrap = NULL,
                bootstrap_parallel = FALSE,
                bootstrap_blocking_variable = NULL,
                tuning = config_tuning(),
                hooks = NULL,
                ce = TRUE,
                ce_method = c("analytical", "finite"),
                X = NULL,
                Y = NULL,
                masking = NULL,
                metrics = NULL,
                metrics_train = FALSE,
                checkpoints = NULL) {

  tuner = check_hyperparameters(hidden = hidden ,
                                bias = bias,
                                activation = activation,
                                lambda = lambda,
                                alpha = alpha,
                                dropout =dropout,
                                batchsize = batchsize,
                                epochs = epochs,
                                lr = lr)

  if(!is.null(custom)) {
    if(any(c("hidden", "activation", "bias", "dropout") %in% names(tuner))) stop("Architecture hyperparameters (hidden, activation, bias, dropout) cannot be tuned when a custom module is provided.")
  }

  checkmate::qassert(custom_parameters, c("0", "L+"))
  checkmate::qassert(validation, c("N1[0,1)","X>1[1,)"))
  checkmate::qassert(shuffle, "B1")
  checkmate::qassert(early_stopping, "N1[1,]")
  checkmate::qassert(burnin, "N1[1,]")
  checkmate::qassert(baseloss, c("0", "N1", "B1"))
  checkmate::qassert(device, "S+[3,)")
  checkmate::qassert(plot, "B1")
  checkmate::qassert(verbose, "B1")
  checkmate::qassert(metrics_train, "B1")
  checkmate::assert_class(checkpoints, "cito_checkpoints", null.ok = TRUE)


  device <- match.arg(device)
  ce_method = match.arg(ce_method)

  # if(!is.function(loss) & !inherits(loss,"family")){
  #   loss <- match.arg(loss)
  #
  #   if((device == "mps") & (loss %in% c("poisson", "nbinom", "multinomial"))) {
  #     message("`poisson`, `nbinom`, and `multinomial` are not yet supported for `device=mps`, switching to `device=cpu`")
  #     device = "cpu"
  #   }
  # }
  #
  # if(inherits(loss,"family")) {
  #   if((device == "mps") & (loss$family %in% c("poisson", "nbinom"))) {
  #     message("`poisson` or `nbinom` are not yet supported for `device=mps`, switching to `device=cpu`")
  #     device = "cpu"
  #   }
  # }

  device_old <- device
  device <- check_device(device)


  xy = xy_response_inputs(X, Y)
  if(!is.null(xy)) {
    formula = xy$formula
    data = xy$data
    X = NULL
    Y = NULL
  }

  # model.matrix() drops rows with NAs, weights and the blocking variable follow them by the row names of the data in get_X_Y()
  if(!is.null(weights) || !is.null(bootstrap_blocking_variable)) {
    row_names = rownames(if(!is.null(data)) data.frame(data) else if(is.null(X)) stats::get_all_vars(formula) else if(is.null(Y)) data.frame(X) else cbind(data.frame(Y), data.frame(X)))
    if(is.vector(weights)) weights = matrix(weights, ncol = 1L)
    if(!is.null(weights)) rownames(weights) = row_names
    if(!is.null(bootstrap_blocking_variable)) names(bootstrap_blocking_variable) = row_names
  }

  checkmate::assert(checkmate::checkNull(masking), checkmate::checkFormula(masking))
  if(is.character(loss)) loss <- match.arg(loss)
  metrics = check_metrics(metrics, loss)
  responses = response_names(formula, Y)
  inputs = response_inputs(formula, responses, data)
  mask_vars = masked_vars(masking, responses, inputs, function()
    if(is.null(formula)) colnames(X)[vapply(seq_len(NCOL(X)), function(j) is.numeric(X[, j]), logical(1))]
    else plain_predictors(formula, if(is.null(data)) stats::get_all_vars(formula) else data.frame(data)))
  # several responses and an elementwise loss: NA cells are not scored, the row stays (rows with NA predictors are removed)
  keep_vars = if(length(responses) > 1 && elementwise_loss(loss)) list(pred = c(mask_vars$pred, inputs), resp = responses)
              else if(!is.null(mask_vars)) list(pred = c(mask_vars$pred, inputs), resp = inputs)
  n_rows = if(!is.null(data)) nrow(data) else if(!is.null(X)) NROW(X) else NA

  tmp_data = get_X_Y_masked(formula, X, Y, data, keep_vars)
  old_formula = tmp_data$old_formula
  X = tmp_data$X
  Y = tmp_data$Y
  Z = tmp_data$Z

  #FE = tmp_data$FE
  formula = tmp_data$formula
  Z_formula = tmp_data$Z_terms
  #FE_formula = tmp_data$FE_terms
  data = tmp_data$data
  if(length(inputs) > 0) {
    stripped = strip_inputs(X, formula, inputs)
    X = stripped$X
    formula = stripped$formula
  }

  if(!is.null(weights)) {
    weights = weights[rownames(X),,drop=FALSE]
  }
  if(!is.null(bootstrap_blocking_variable)) bootstrap_blocking_variable = unname(bootstrap_blocking_variable[rownames(X)])

  if(!is.null(Z)) {

    Z_args = list()
    for(i in 1:length(tmp_data$Z_args)) {
      Z_args = append(Z_args, eval(tmp_data$Z_args[[i]], list(e = e), environment(old_formula)))
    }

    embeddings = list(inputs = ncol(Z),
                      dims = tmp_data$Zlvls, # input embeddings
                      args = Z_args )
  } else {
    embeddings = NULL
  }

  if(!is.null(tmp_data$fe) && (!is.null(custom) || is.null(Y))) stop("fe() is not supported with custom or inside mmn().")
  # MaskedDNN reorders the input columns, which the column indices of fe() do not follow
  if(!is.null(tmp_data$fe) && !is.null(mask_vars)) stop("fe() is not available with masking or with responses as predictors.", call. = FALSE)
  if(!is.null(custom)) custom = check_custom(custom, Z_args = embeddings$args, in_mmn = is.null(Y))

  # Only return the model properties if no Y specified (Used in mmn())
  if(is.null(Y)) {
    if(!is.null(masking)) stop("'masking' of a dnn() term is not available inside mmn() or tnn(); mmn(masking = ) hides whole modalities.", call. = FALSE)
    if(any(inherits(hidden, "tune"), inherits(activation, "tune"), inherits(bias, "tune"), inherits(dropout, "tune"))) stop("Tuning of hyperparameters is not supported within mmn().")
    model_properties <- list(input = ncol(X),
                             hidden = hidden,
                             activation = activation,
                             bias = bias,
                             dropout = dropout,
                             embeddings = embeddings,
                             custom = custom)
    class(model_properties) <- "citodnn_properties"
    return(model_properties)
  }

  if(!is.na(n_rows) && nrow(X) < n_rows) message(n_rows - nrow(X), " of ", n_rows, " rows contain NA and were removed.")
  # bootstrap replicates and tuning folds are dnn() calls of their own and draw their own masks
  masking_formula = masking
  if(!is.null(mask_vars)) masking = dnn_masking(mask_vars, masking, X, Y, formula)
  if(!is.null(masking) && length(masking$resp) > 0) {
    loss_obj <- response_input_loss(loss, Y, custom_parameters, baseloss, weights)
  } else {
    loss_obj <- response_loss(loss, Y, custom_parameters, baseloss, weights)
  }
  assert_weights_supported(loss, weights)

  response_column <- NULL
  if(inherits(loss_obj, "cross-entropy loss")) response_column = as.character(LHSForm(formula)) # add response_column to loss_obj instead of out

  X_torch <- torch::torch_tensor(X)
  Y_torch <- format_Y_na(loss_obj, Y)
  if(!is.null(embeddings)) {
    Z_torch = torch::torch_tensor(Z, dtype = torch::torch_long())
  } else {
    Z_torch = NULL
  }

  # a batchsize of 0 gives a dataloader of length Inf that yields empty batches forever
  if(is.null(batchsize)) batchsize = max(1L, round(0.1*dim(Y_torch)[1]))

  ### Hyperparameter tuning ###
  #TODO: Adjust for new loss objects
  if(length(tuner) != 0 ) {
    # values, not the symbols of match.call(), which the tuning workers cannot resolve (#152)
    parameters = mget(names(formals()), environment())
    parameters[c("X", "Y")] = NULL
    parameters$device = device_old
    parameters$masking = masking_formula
    model = tuning_function(tuner, parameters, X, Y, Z, weights, data, old_formula, tuning, Y_torch, loss, device_old) # add Z....
    if(inherits(model, c("citodnn", "citodnnBootstrap"))) {
      terms = model$call$formula
      model$call = match.call()
      if(!is.null(terms)) model$call$formula = terms
    }
    return(model)
  }


  if(is.null(bootstrap) || !bootstrap) {

    baseloss <- loss_obj$baseloss

    if(length(validation) == 1 && validation == 0) {
      valid <- NULL
    } else {
      n_samples <- dim(Y_torch)[1]
      if(length(validation) > 1) {
        if(any(validation>n_samples)) stop("Validation indices mustn't exceed the number of samples.")
        valid <- validation
      } else {
        valid <- sort(sample(c(1:n_samples), replace=FALSE, size = round(validation*n_samples)))
      }
    }

    val_hidden <- NULL
    if(!is.null(masking)) {
      vm <- dnn_validation_mask(X, as.matrix(Y_torch), valid, masking)
      valid <- vm$valid
      val_hidden <- vm$mask
      X_torch <- torch::torch_tensor(masked_dnn_X(X, as.matrix(Y_torch), masking, val_hidden))
    }
    inputs <- if(is.null(Z_torch)) list(X_torch) else list(X_torch, Z_torch)
    weights_torch <- if(is.null(weights)) NULL else torch::torch_tensor(weights)
    dls <- build_loaders(inputs, Y_torch, weights = weights_torch, valid = valid,
                         batch_size = batchsize, shuffle = shuffle)
    train_dl <- dls$train_dl
    valid_dl <- dls$valid_dl

    model_properties <- list(input = ncol(X),
                             output = loss_obj$y_dim,
                             hidden = hidden,
                             activation = activation,
                             bias = bias,
                             dropout = dropout,
                             embeddings = embeddings,
                             custom = custom,
                             fe = tmp_data$fe,
                             masking = masking)
    class(model_properties) <- "citodnn_properties"

    net <- build_dnn(model_properties)
    if(!is.null(custom)) check_custom_output(net, model_properties, loss_obj)

    training_properties <- list(optimizer = optimizer,
                                lr = lr,
                                lr_scheduler = lr_scheduler,
                                alpha = alpha,
                                lambda = lambda,
                                validation = validation,
                                batchsize = batchsize,
                                shuffle = shuffle,
                                epochs = epochs, #redundant?
                                early_stopping = early_stopping,
                                burnin = burnin,
                                baseloss = baseloss,
                                device = device_old,
                                plot = plot,
                                verbose = verbose,
                                formula = formula, #redundant: in out$call, also all variables in training_properties should be changeable in continue_training
                                embeddings = embeddings, #redundant: in model_properties, also all variables in training_properties should be changeable in continue_training
                                hooks = hooks,
                                metrics = metrics,
                                metrics_train = metrics_train,
                                checkpoints = checkpoints,
                                has_weights = ifelse(is.null(weights), FALSE, TRUE))

    out <- list()
    class(out) <- "citodnn"
    out$net <- net
    out$call <- match.call()
    out$version = "1.3"
    out$call$formula <- stats::terms.formula(formula, data=data) #suggestion: put formula and Z_formula back together to get nice looking formula of what the network actually does (e.g. for print.citodnn)
    out$Z_formula = Z_formula #redundant: inferable from old_formula
    out$old_formula = old_formula #redundant: see above
    out$loss <- loss_obj
    out$response_column <- response_column #redundant: inferable from old_formula
    out$data <- list(X = X, Y = as.matrix(Y_torch), data = data, Z = Z, keep_vars = keep_vars) #redundant to save X, Y and Z?
    out$data$weights <- weights # stored so continue_training() can reuse them
    out$data$Zlevels <- tmp_data$Zlevels
    out$data$ordered_lvls <- tmp_data$ordered_lvls
    # levels should be only saved for features in the model, otherwise we get warnings from the predict function
    data_tmp = data[, intersect(all.vars(stats::terms(formula, data = data)), colnames(data)), drop=FALSE]
    out$data$xlvls <- lapply(data_tmp[,sapply(data_tmp, is.factor), drop = F], function(j) levels(j) )
    out$data$xlvls <- out$data$xlvls[!names(out$data$xlvls) %in% as.character(formula[[2]])]
    if(length(validation) > 1 || validation != 0) out$data <- append(out$data, list(validation = valid))
    out$data$val_hidden <- val_hidden
    out$model_properties <- model_properties
    out$training_properties <- training_properties
    if(!is.null(masking) && length(masking$resp) > 0) set_dnn_eval_scale(out)

    out <- train_model(model = out, epochs = epochs, device = device, train_dl = train_dl, valid_dl = valid_dl)


    # conditional effects are calculated here so that summary(), ALE() and the importances
    # are available without a second pass over the data; the rows are capped so that this
    # stays cheap on large data (see ce_subsample)
    if(ncol(out$data$X) == 0) ce = FALSE
    if(!isFALSE(ce)) {
      subsample = ce_subsample(ce, nrow(out$data$X), ncol(out$data$X), model_properties$output)
      if(is.na(subsample)) {
        if(verbose) message("Data too wide to calculate the conditional effects after training, skipping them. Use conditionalEffects(), or dnn(ce = <number of rows>) to force them.")
        ce = FALSE
      } else if(!isFALSE(subsample) && verbose) {
        message(paste0("Conditional effects calculated on ", ceiling(subsample*nrow(out$data$X)),
                       " of ", nrow(out$data$X), " observations. Use dnn(ce = <number of rows>) to change this."))
      }
    }

    if(!isFALSE(ce)) {

      if(ce_method == "analytical") ace_function =  ACEanalytical
      else ace_function = ACE

      ce =
        ace_function(out,
                      interactions=FALSE, # if the unsers wants them, they must be calculated afterwards using the conditionalEffects function, too expensive to calculate here!
                      subsample = subsample,
                      device = device_old,
                      indices = NULL, # just for all numerical variables
                      data = NULL,
                      batchsize = batchsize,
                      return_vars = TRUE) # type does not matter, will be calculate

      out$conditional_effects = list(
        link = ce[[1]],
        response = ce[[2]],
        vars = ce$vars,
        row_indices = ce$row_indices,
        any = ce$any,
        epoch = out$use_model_epoch
      )
    }


  } else {
    out <- list()
    class(out) <- "citodnnBootstrap"

    Y_transformed <- as.matrix(Y_torch)

    source = data_source(list(X = X, Y = Y_transformed, data = data, Z = Z, weights = weights))
    held = bootstrap_validation(validation, bootstrap_blocking_variable, nrow(data))
    if(bootstrap_parallel == FALSE) {
      pb = progress::progress_bar$new(total = bootstrap, format = "[:bar] :percent :eta", width = round(getOption("width")/2))
      models = list()

      for(b in 1:bootstrap) {
        indices = c(bootstrap_rows(bootstrap_blocking_variable, nrow(data), held), held)
        #Alternative that doesn't require future editing when new arguments are added to dnn() (e.g. burnin, baseloss are missing)
        #call <- match.call()
        #call$data <- data[indices,]
        #call$plot <- FALSE
        #call$verbose <- FALSE
        #call$bootstrap <- NULL
        #m = eval(call)
        # one warning with the count after the loop instead of one per diverged replicate
        m = muffle_na_loss(do.call(dnn, args = list(
          formula = old_formula, data = data[indices,], loss = loss, hidden = hidden, activation = activation, custom = custom, ce = ce,
          bias = bias, validation = replicate_validation(indices, held), lambda = lambda, alpha = alpha, lr = lr, dropout = dropout, hooks = hooks,
          optimizer = optimizer, batchsize = batchsize, shuffle = shuffle, epochs = epochs, plot = FALSE, verbose = FALSE,
          bootstrap = NULL, device = device_old, custom_parameters = custom_parameters, lr_scheduler = lr_scheduler, early_stopping = early_stopping, baseloss = baseloss, burnin = burnin,
          bootstrap_parallel = FALSE, masking = masking_formula, weights = if(is.null(weights)) NULL else weights[indices, , drop = FALSE],
          metrics = metrics, metrics_train = metrics_train, checkpoints = replicate_checkpoints(checkpoints, b)
        )))
        m$data$ordered_lvls = tmp_data$ordered_lvls
        # continue_training() on new data draws a new split from the user's value, not from the held-out positions
        m$training_properties$validation = validation
        pb$tick()
        models[[b]] = slim_replicate(m, indices, source)
      }

    } else {
      if(is.logical(bootstrap_parallel)) {
          bootstrap_parallel = parallel::detectCores() -1
      }
      if(is.numeric(bootstrap_parallel)) {
        backend = parabar::start_backend(bootstrap_parallel)
        parabar::export(backend, ls(environment()), environment())
        # the workers resolve dnn() from their own library, so cito has to be attached there
        parabar::evaluate(backend, {
          requireNamespace("cito", quietly = TRUE)
          torch::torch_set_num_threads(2L)
          torch::torch_set_num_interop_threads(2L)
        })
      }
      parabar::configure_bar(type = "modern", format = "[:bar] :percent :eta", width = round(getOption("width")/2))
      models <- parabar::par_lapply(backend, 1:bootstrap, function(i) {
        indices = c(bootstrap_rows(bootstrap_blocking_variable, nrow(data), held), held)
        m = muffle_na_loss(do.call(dnn, args = list(
          formula = old_formula, data = data[indices,], loss = loss, hidden = hidden, activation = activation, custom = custom, ce = ce,
          bias = bias, validation = replicate_validation(indices, held), lambda = lambda, alpha = alpha,lr = lr, dropout = dropout, hooks = hooks,
          optimizer = optimizer,batchsize = batchsize,shuffle = shuffle, epochs = epochs, plot = FALSE, verbose = FALSE,
          bootstrap = NULL, device = device_old, custom_parameters = custom_parameters, lr_scheduler = lr_scheduler, early_stopping = early_stopping, baseloss = baseloss, burnin = burnin,
          bootstrap_parallel = FALSE, masking = masking_formula, weights = if(is.null(weights)) NULL else weights[indices, , drop = FALSE],
          metrics = metrics, metrics_train = metrics_train, checkpoints = replicate_checkpoints(checkpoints, i)
        )))
        m$data$ordered_lvls = tmp_data$ordered_lvls
        # continue_training() on new data draws a new split from the user's value, not from the held-out positions
        m$training_properties$validation = validation
        slim_replicate(m, indices, source)
      })
      if(!is.null(backend)) parabar::stop_backend(backend)

    }

    out$models <- models
    #out$call for print.citodnnBootstrap ?
    out$old_formula = old_formula #old_formula into out$call ?
    out$loss = loss_obj
    out$data <- list(X = X, Y = as.matrix(Y_torch), data = data, Z = Z, weights = weights, Zlevels = tmp_data$Zlevels, ordered_lvls = tmp_data$ordered_lvls)
    out$device = device_old
    out$response_column = response_column #redundant: inferable from old_formula

    out$successfull = bootstrap_status(models)

  }
  return(out)
}



#' Print class citodnn
#'
#' @param x a model created by \code{\link{dnn}}
#' @param ... additional arguments
#' @example /inst/examples/print.citodnn-example.R
#' @return original object x gets returned
#' @export
print.citodnn <- function(x,...){
  x <- check_model(x)
  call = x$call
  # the stored formula has no response inputs, they enter from the response
  if(length(x$model_properties$masking$resp) > 0 && is.null(call$X)) call$formula = x$old_formula
  print(call)
  print_masking(x$model_properties$masking)
  print(x$net)
  print_metrics(x$metrics, used_epoch(x))
  return(invisible(x))
}

#' @rdname print.citodnn
#' @export
print.citodnnBootstrap <- function(x,...){
  #print call?
  x$models <- lapply(x$models, check_model)
  print(x$models[[1]]$net)
  return(invisible(x))
}

#' Residuals, fitted values, log-likelihood and simulations of a dnn or mmn model
#'
#' Methods for the checks of a fitted model on its training data, e.g. with 'DHARMa'. \code{residuals()} and
#' \code{fitted()} are also available for \code{\link{mmn}} models.
#'
#' @details \code{type = "response"} residuals (observed minus fitted, on the response scale) are available for every loss; for
#' \code{"cross-entropy"} the observed classes are one-hot coded, for \code{"multinomial"} the counts are proportions. \code{simulate()}, \code{logLik()} and \code{type = "pearson"} require a loss that corresponds to a likelihood:
#' \code{"gaussian"}, \code{"poisson"}, \code{"nbinom"}, \code{"bernoulli"} or \code{"binomial"}, with the standard deviation
#' or dispersion fitted by the loss. For \code{"binomial"} the response, the fitted values and the simulations are proportions
#' of successes, as in \code{glm()} with weights, and \code{simulate()} on \code{newdata} needs the number of trials per row in \code{size}.
#'
#' \code{residuals()}, \code{fitted()}, \code{logLik()} and \code{simulate()} without \code{newdata} use the training rows only; rows held out by \code{validation} are excluded.
#' For bootstrapped models only \code{simulate()} is available.
#'
#' \code{logLik()} is the log-likelihood at the fitted network on the training data. Its degrees of freedom are \code{NA}: the number of weights of
#' a network is not its effective number of parameters, so \code{AIC()} is not defined.
#'
#' \code{simulate()} on a bootstrapped model draws one replicate per simulation, so the simulations include the variation between the replicates.
#'
#' Cells with \code{NA} in the response give \code{NA} residuals and are left out of \code{logLik()}. For the binomial loss a
#' cell with zero trials has no observed proportion, so its residual is \code{NaN}. With several binomial responses, \code{size}
#' is a vector (the same number of trials for all responses of a row) or a matrix with one column per response.
#'
#' For a model whose responses are also predictors (MLP++), all methods use the unconditional prediction, with every
#' response unknown.
#'
#' @param object a model created by \code{\link{dnn}}, for \code{residuals()} and \code{fitted()} also by \code{\link{mmn}}
#' @param type "response" (observed minus fitted) or "pearson" (divided by the standard deviation of the response distribution)
#' @param nsim number of simulations
#' @param seed seed for the random number generator, passed to \code{set.seed()}
#' @param newdata new data, the training data if NULL
#' @param size number of trials per row of \code{newdata}, only for the binomial loss; with several responses a vector (the same for all responses of a row) or a matrix with one column per response
#' @param ... no additional arguments implemented
#' @return \code{residuals()} and \code{fitted()}: a vector for one response, otherwise a matrix with one column per response.
#' \code{logLik()}: an object of class "logLik". \code{simulate()}: an n x nsim matrix for one response, otherwise an n x responses x nsim array.
#' @example /inst/examples/simulate.citodnn-example.R
#' @export
residuals.citodnn <- function(object, type = c("response", "pearson"), ...){
  type = match.arg(type)
  object = check_model(object)
  mu = stats::fitted(object)
  r = drop(observed(object)) - mu
  if(type == "pearson") r = r / drop(sqrt(response_distribution(object$loss, mu, trials(object))$var))
  r
}

# the training response on the scale of the fitted values: proportions for binomial and multinomial, one-hot for cross-entropy
observed = function(object) {
  y = object$data$Y[training_rows(object), , drop = FALSE]
  loss = cell_loss(object$loss)
  if(inherits(loss, "cross-entropy loss")) return(diag(length(loss$responses))[y, , drop = FALSE])
  if(inherits(loss, "binomial loss")) return(y[, seq_len(loss$y_dim)] / trials_of(y, loss$y_dim))
  if(inherits(loss, "multinomial loss")) return(y / rowSums(y))
  y
}

#' @rdname residuals.citodnn
#' @export
fitted.citodnn = function(object, ...) {
  object = check_model(object)
  drop(stats::predict(object, type = "response")[training_rows(object), , drop = FALSE])
}

training_rows = function(object) setdiff(seq_len(nrow(object$data$Y)), object$data$validation)

#' @rdname residuals.citodnn
#' @export
logLik.citodnn = function(object, ...) {
  object = check_model(object)
  assert_likelihood(object$loss)
  rows = training_rows(object)
  pred = torch::torch_tensor(stats::predict(object, device = "cpu")[rows, , drop = FALSE])
  # NA responses (possible with masking) are unobserved and do not enter the likelihood
  Y = object$data$Y[rows, , drop = FALSE]
  nll = torch::with_no_grad(as.matrix(cell_loss(object$loss)$forward(pred, torch::torch_tensor(replace(Y, is.na(Y), 0)))))
  nll = if(identical(dim(nll), dim(Y))) nll[!is.na(Y)] else nll[stats::complete.cases(Y), ]
  structure(-sum(nll), df = NA_real_, nobs = length(rows), class = "logLik")
}

#' @export
residuals.citodnnBootstrap = function(object, ...) stop_bootstrap("residuals")

#' @export
fitted.citodnnBootstrap = function(object, ...) stop_bootstrap("fitted")

#' @export
logLik.citodnnBootstrap = function(object, ...) stop_bootstrap("logLik")

stop_bootstrap = function(what) {
  stop(what, "() is not defined for a bootstrapped model, apply it to a replicate in object$models.", call. = FALSE)
}

#' @rdname residuals.citodnn
#' @importFrom stats simulate
#' @export
simulate.citodnn = function(object, nsim = 1, seed = NULL, newdata = NULL, size = NULL, ...) {
  if(!is.null(seed)) set.seed(seed)
  object = check_model(object)
  mu = stats::predict(object, newdata, type = "response")
  if(is.null(newdata)) {
    mu = mu[training_rows(object), , drop = FALSE]
    size = trials(object)
  }
  d = response_distribution(object$loss, mu, size)
  simulations(replicate(nsim, d$r(), simplify = FALSE))
}

#' @rdname residuals.citodnn
#' @export
simulate.citodnnBootstrap = function(object, nsim = 1, seed = NULL, newdata = NULL, size = NULL, ...) {
  if(!is.null(seed)) set.seed(seed)
  if(is.null(newdata)) {
    newdata = unconditional(object, object$data$data)
    size = trials(object)
  }
  models = converged_models(object)
  b = sample(length(models), nsim, replace = TRUE)
  mu = lapply(models, function(m) stats::predict(m, newdata, type = "response"))
  simulations(lapply(b, function(i) response_distribution(models[[i]]$loss, mu[[i]], size)$r()))
}

trials = function(object) if(inherits(cell_loss(object$loss), "binomial loss")) trials_of(object$data$Y[training_rows(object), , drop = FALSE], cell_loss(object$loss)$y_dim)

# successes plus failures, a vector for one response, otherwise a matrix
trials_of = function(y, J) drop(y[, seq_len(J), drop = FALSE] + y[, J + seq_len(J), drop = FALSE])

simulations = function(sims) {
  if(ncol(sims[[1]]) == 1) return(do.call(cbind, sims))
  abind::abind(sims, along = 3)
}

#' Summarize a Neural Network of class citodnn
#'
#' Calculates feature importance and average conditional effects for a trained model.
#'
#' @details
#'
#' The summary reports the feature importance (following Fisher, Rudin, and Dominici, 2018) together with the mean and standard deviation of the average conditional effects (following Pichler & Hartig, 2023).
#'
#' Feature importances are interpreted similarly to an ANOVA: main and interaction effects are absorbed into the individual features. They are also sensitive to collinearity between features, i.e. if two features are collinear, their importances may be overestimated.
#'
#' Average conditional effects (ACE) are similar to marginal effects and approximate linear effects, i.e. their interpretation is similar to the coefficients in a linear regression model.
#'
#' For a model whose responses are also predictors (MLP++, see the section on input masking in \code{\link{dnn}}), \code{summary()} gives a warning: effects and importances are computed with every response unknown, i.e. for the unconditional prediction, and no conditional gain is reported.
#'
#' The standard deviation of the ACE quantifies the non-linearity of a feature effect: higher values indicate stronger non-linearities.
#'
#' For the permutation importance, the loss of the model is evaluated on the original and on the permuted feature (\eqn{e_{perm}} and \eqn{e_{orig}}), and the importance of feature j is reported as the relative increase \eqn{FI_j = e_{perm}/e_{orig} - 1}.
#'
#' The "ale" and "ce" importances are derived from the conditional effects and are therefore only defined for numerical features; categorical features are left out of the importance table (a message says which). Use \code{importance = "permutation"} to include them. For bootstrapped models, only "ce" and "permutation" are available.
#'
#' All importances are computed on the training data. The "ale" and "ce" importances are functionals of the fitted function at the training data, so they include what the network has overfitted, and a predictor without effect can receive a clearly non-zero importance. For bootstrapped models, \code{summary(object, importance = "permutation", out_of_bag = TRUE)} evaluates every replicate on the rows that are not in its bootstrap sample (not available for "ce" and for models fitted with weights). Its type I error rate has not been established yet, so it is not the default.
#'
#' @param object a model of class citodnn created by \code{\link{dnn}}
#' @param n_permute number of permutations used to compute the permutation feature importance. Default is 10.
#' @param importance method used to compute feature importance: "ale" (default) or "ce" (both derived from the conditional effects, numerical features only), or "permutation" (all features, computationally expensive). For bootstrapped models "ce" (default) or "permutation".
#' @param device device used to calculate the feature importance and conditional effects
#' @param adjust_se if TRUE, the standard errors of the importance are multiplied by 1/sqrt(3)
#' @param type scale on which the average conditional effects are calculated ("response" or "link")
#' @param ... for bootstrapped models, \code{out_of_bag = TRUE} together with \code{importance = "permutation"}, see Details
#' @return an object of class "summary.citodnn" containing the feature importance and average conditional effects
#' @export
summary.citodnn <- function(object,
                            importance = c("ale","ce", "permutation"),
                            n_permute = 10L,
                            device = NULL,
                            type = c("response", "link"),
                            ...){
  object <- check_model(object)
  warn_response_input(object)
  out <- list()
  type <- match.arg(type)
  importance = match.arg(importance)
  if(type == "response") response_invlink(object$loss)
  old_quiet = quiet_invlink(TRUE)
  on.exit(quiet_invlink(old_quiet), add = TRUE)
  class(out) <- "summary.citodnn"


  if(is.null(object$conditional_effects)) {

    ce =
      ACEanalytical(object,
                    interactions=FALSE, # if the unsers wants them, they must be calculated afterwards using the conditionalEffects function, too expensive to calculate here!
                    device = device,
                    indices = NULL, # just for all numerical variables
                    data = NULL,
                    batchsize = object$training_properties$batchsize,
                    return_vars = TRUE) # type does not matter, will be calculate

    object$conditional_effects = list(
      link = ce[[1]],
      response = ce[[2]],
      vars = ce$vars,
      row_indices = ce$row_indices,
      any = ce$any,
      epoch = object$use_model_epoch
    )

  }

  out$conditionalEffects = object$conditional_effects[[type]]

  if(is.null(device)) device = object$training_properties$device

  if(!object$conditional_effects$any) {
    message("No continuous variables were detected. Switching to importance = 'permutation' for factor support.")
    importance = "permutation"
  }

  out$importance <- get_importance(object, n_permute = n_permute, device = device, type = type, importance = importance, ...)
  if(!is.null(out$importance) && (importance == "permutation")) for(i in 2:ncol(out$importance)) out$importance[,i] = out$importance[,i] - 1
  dropped = setdiff(names(object$data$xlvls), out$importance$variable)
  if(importance != "permutation" && length(dropped)) message(paste0("Categorical features are not covered by importance = '", importance, "': ", paste(dropped, collapse = ", "), ". Use importance = 'permutation' to include them."))
  #out$conditionalEffects = conditionalEffects(object, device = device, type = type)


  if(object$conditional_effects$any) {
    out$ACE = sapply(out$conditionalEffects, function(R) diag(R$mean))
    if(!is.matrix(out$ACE )) {
      name_col = names(out$ACE)
      out$ACE= matrix(out$ACE , nrow = 1L)
      rownames(out$ACE) = name_col[1]
    }
  } else {
    out$ACE = data.frame()
  }
  #colnames(out$ASCE) = paste0("Response_", 1:ncol(out$ASCE))
  #rownames(out$ASCE) = rownames(out$ACE)
  return(out)
}



#' Print method for class summary.citodnn
#'
#' @param x a summary object created by \code{\link{summary.citodnn}}
#' @param ... additional arguments
#' @return List with Matrices for importance, average CE, absolute sum of CE, and standard deviation of the CE
#' @export
print.summary.citodnn <- function(x, ... ){
  out = list()
  cat("Summary of Deep Neural Network Model\n")
  cat("\nFeature Importance:\n")
  print(x$importance)
  cat("\nAverage Conditional Effects:\n")
  if(nrow(x$ACE) > 0) print(x$ACE)
  else cli::cli_h3(cli::style_bold("No continuous variables were found."))
  # cat("\nStandard Deviation of Conditional Effects:\n")
  # print(x$ASCE)
  out$importance = x$importance
  out$ACE = x$ACE
  #out$ASCE = x$ASCE
  return(invisible(out))
}



#' @rdname summary.citodnn
#' @export
summary.citodnnBootstrap <- function(object,importance = c("ce", "permutation"), n_permute = 10, device = NULL, adjust_se = FALSE, type = c("response", "link"), ...){
  object$models <- lapply(converged_models(object, min = 2L), check_model)
  warn_response_input(object$models[[1]])
  importance = match.arg(importance)
  type <- match.arg(type)
  if(type == "response") response_invlink(object$models[[1]]$loss)
  old_quiet = quiet_invlink(TRUE)
  on.exit(quiet_invlink(old_quiet), add = TRUE)
  out <- list()
  class(out) <- "summary.citodnnBootstrap"
  if(is.null(device)) device = object$device

  for(i in 1:length(object$models)) {
    if(is.null(object$models[[i]]$conditional_effects)) {
      ce =
        ACEanalytical(object$models[[i]],
                      interactions=FALSE, # if the unsers wants them, they must be calculated afterwards using the conditionalEffects function, too expensive to calculate here!
                      device = device,
                      indices = NULL, # just for all numerical variables
                      data = NULL,
                      batchsize = object$models[[i]]$training_properties$batchsize,
                      return_vars = TRUE) # type does not matter, will be calculate

      object$models[[i]]$conditional_effects = list(
        link = ce[[1]],
        response = ce[[2]],
        vars = ce$vars,
        row_indices = ce$row_indices,
        any = ce$any,
        epoch = object$models[[i]]$use_model_epoch
      )
    }
  }

  if(!object$models[[1]]$conditional_effects$any) {
    message("No continuous variables were detected. Switching to importance = 'permutation' for factor support.")
    importance = "permutation"
  }

  out$importance <- lapply(object$models, function(m) {
      return(get_importance(m, n_permute, device=device, importance = importance, type = type, ...))
    })
  out$conditionalEffects <- lapply(object$models, function(m) {
    return(m$conditional_effects[[type]])
    })

  if(!is.null(out$importance[[1]])){
    res_imps = list()
    for(i in 2:ncol(out$importance[[1]])) {
      tmp = sapply(out$importance, function(X) X[,i, drop=FALSE])
      if(inherits(tmp, "list")) tmp = do.call(cbind, tmp)
      imps = apply(tmp, 1, mean)
      if(importance == "permutation") imps = imps -1
      imps_se = apply(tmp, 1, stats::sd)

      if(adjust_se) imps_se = imps_se * 1/sqrt(3)

      coefmat = cbind(
        as.vector(as.matrix(imps)),
        as.vector(as.matrix(imps_se)),
        as.vector(as.matrix(imps/imps_se)),
        as.vector(as.matrix(stats::pnorm(abs(imps/imps_se), lower.tail = FALSE)*2))
      )
      colnames(coefmat) = c("Importance", "Std.Err", "Z value", "Pr(>|z|)")
      resp = object$loss$responses[i-1]
      # one joint importance for the softmax losses, see get_importance()
      if(ncol(out$importance[[1]]) == 2 && length(object$loss$responses) > 1) resp = if(is.null(object$response_column)) "joint" else object$response_column
      rownames(coefmat) = paste0(out$importance[[1]]$variable, " -> ", resp)
      if(ncol(out$importance[[1]]) > 2) coefmat = rbind(coefmat, c(NA))
      res_imps[[i-1]] = coefmat
    }
    out$importance_coefmat = do.call(rbind, res_imps)
  } else {
    out$importance_coefmat = NULL
  }


  res_ACE = list()

  if(object$models[[1]]$conditional_effects$any) {
    for(i in 1:length(out$conditionalEffects[[1]])) {
      tmp = sapply(1:length(out$conditionalEffects), function(j) diag(out$conditionalEffects[[j]][[i]]$mean))
      if(inherits(tmp, "list")) tmp = do.call(cbind, tmp)
      if(is.vector(tmp)) tmp = matrix(tmp, nrow = 1L)
      eff = apply(tmp, 1, mean)
      eff_se = apply(tmp, 1, stats::sd)

      coefmat = cbind(
        as.vector(as.matrix(eff)),
        as.vector(as.matrix(eff_se)),
        as.vector(as.matrix(eff/eff_se)),
        as.vector(as.matrix(stats::pnorm(abs(eff/eff_se), lower.tail = FALSE)*2))
      )
      colnames(coefmat) = c("ACE", "Std.Err", "Z value", "Pr(>|z|)")
      rownames(coefmat) = paste0( rownames(out$conditionalEffects[[1]][[1]]$mean), " -> ", object$loss$responses[i])
      if(i != length(out$conditionalEffects[[1]])) coefmat = rbind(coefmat, c(NA))
      res_ACE[[i]] = coefmat
    }
    out$ACE_coefmat = do.call(rbind, res_ACE)
  } else {
    out$ACE_coefmat = data.frame()
  }



  # res_ASCE = list()
  #
  # for(i in 1:length(out$conditionalEffects[[1]])) {
  #   tmp = sapply(1:length(out$conditionalEffects), function(j) diag(out$conditionalEffects[[j]][[i]]$sd))
  #   if(inherits(tmp, "list")) tmp = do.call(cbind, tmp)
  #   if(is.vector(tmp)) tmp = matrix(tmp, nrow = 1L)
  #   eff = apply(tmp, 1, mean)
  #   eff_se = apply(tmp, 1, stats::sd)
  #
  #   coefmat = cbind(
  #     as.vector(as.matrix(eff)),
  #     as.vector(as.matrix(eff_se)),
  #     as.vector(as.matrix(eff/eff_se)),
  #     as.vector(as.matrix(stats::pnorm(abs(eff/eff_se), lower.tail = FALSE)*2))
  #   )
  #   colnames(coefmat) = c("ACE", "Std.Err", "Z value", "Pr(>|z|)")
  #   rownames(coefmat) = paste0(rownames(out$conditionalEffects[[1]][[1]]$mean), " -> ", object$loss$responses[i])
  #   if(i != length(out$conditionalEffects[[1]])) coefmat = rbind(coefmat, c(NA))
  #   res_ASCE[[i]] = coefmat
  # }
  # out$ASCE_coefmat = do.call(rbind, res_ASCE)

  return(out)
}


#' @rdname print.summary.citodnn
#' @export
print.summary.citodnnBootstrap <- function(x, ... ){
  out = list()
  cat("Summary of Deep Neural Network Model\n\n")
  #cat("\t##########################################################\n")
  cli::cli_h3(cli::style_bold("Feature Importance \n"))
  #cat("\t##########################################################\n")
  #cat("\nFeature Importance:\n")

  if(!is.null(x$importance_coefmat)) stats::printCoefmat(x$importance_coefmat, signif.stars = getOption("show.signif.stars"), digits = 3, na.print = "")


  #cat("\n\n\t##########################################################\n")
  cat("\n\n")
  cli::cli_h3(cli::style_bold("Average Conditional Effects"))
  #cat("\t##########################################################\n")

  #cat("\nAverage Conditional Effects:\n")
  if(nrow(x$ACE_coefmat) > 0) stats::printCoefmat(x$ACE_coefmat, signif.stars = getOption("show.signif.stars"), digits = 3, na.print = "")
  else cli::cli_h3(cli::style_bold("No continuous variables were found."))
  #cat("\n\n\t##########################################################\n")
  # cat("\n\n")
  # cli::cli_h3(cli::style_bold("Standard Deviation of Conditional Effects \n"))
  #cat("\t##########################################################\n")
  #cat("\nAbsolute sum of Conditional Effects:\n")

  #res_ASCE = list()

  # stats::printCoefmat(x$ASCE_coefmat, signif.stars = getOption("show.signif.stars"), digits = 3, na.print = "")


  out$importance = x$importance_coefmat
  out$ACE = x$ACE_coefmat
  return(invisible(out))
}


#' Returns list of parameters the neural network model currently has in use
#'
#' @param object a model created by \code{\link{dnn}}
#' @param ... nothing implemented yet
#' @return list of parameters of neural network and loss
#'
#' @example /inst/examples/coef.citodnn-example.R
#' @export
coef.citodnn <- function(object, ...) {
  object <- check_model(object)
  out <- list()
  out$net_parameters <- lapply(object$net$parameters, function(x) torch::as_array(x$to(device = "cpu")))
  if(!is.null(object$model_properties$fe)) {
    out$fixed_effects <- t(out$net_parameters$fe.weight)
    rownames(out$fixed_effects) <- object$model_properties$fe$names
    if(ncol(out$fixed_effects) == length(object$loss$responses)) colnames(out$fixed_effects) <- object$loss$responses
  }
  if(!is.null(object$loss$parameters)) out$loss_parameters <- lapply(object$loss$parameters, function(x) torch::as_array(x$to(device = "cpu")))
  return(out)
}

#' @rdname coef.citodnn
#' @export
coef.citodnnBootstrap <- function(object, ...) {
  ok = replicate_converged(object$models)
  if(!all(ok)) warning(paste0(sum(!ok), " of ", length(ok), " bootstrap models did not converge: ", paste(which(!ok), collapse = ", "), "."), call. = FALSE)
  return(stats::setNames(lapply(object$models, stats::coef), paste0("replicate_", seq_along(ok))))
}


#' Predict from a fitted dnn model
#'
#' @param object a model created by \code{\link{dnn}}
#' @param newdata new data for predictions. Rows with \code{NA} in a predictor that is not masked give a row of \code{NA} in the output, so the output has one row per row of \code{newdata}. For a model whose responses are also predictors (MLP++), the response columns of \code{newdata} are the observed values to condition on: \code{NA} cells and absent columns are unknown and predicted, given cells are returned as \code{NA}. Without \code{newdata} every response is predicted unconditionally
#' @param type type of predictions. The default is on the scale of the linear predictor, "response" is on the scale of the response, and "class" returns class predictions: the most probable class for cross-entropy, multinomial and clogit, and the response probability thresholded at 0.5 for binomial, bernoulli and mvp. Not available for losses without classes (mse, mae, gaussian, poisson, nbinom)
#' @param device device on which network should be trained on.
#' @param batchsize number of samples that are predicted at the same time
#' @param reduce predictions from bootstrapped model are by default reduced (mean, optional median or none)
#' @param return_embeddings Return embeddings instead of predictions
#' @param interval "confidence" (bootstrapped models only) gives quantiles of the predictions of the bootstrap replicates; "prediction" gives an interval for a new observation and requires a loss that corresponds to a likelihood with a continuous or count response ("gaussian", "poisson" or "nbinom"). Without bootstrap, the prediction interval consists of the quantiles of the fitted response distribution and ignores the uncertainty of the network; with bootstrap, of draws pooled over the replicates. Intervals are on the response scale, \code{type} and \code{reduce} are then ignored
#' @param level coverage of the interval
#' @param nsim draws per bootstrap replicate for \code{interval = "prediction"}, by default so that there are at least 1000 draws in total. The pooled draws are held in memory at once, n x responses x (replicates x nsim) values
#' @param ... additional arguments
#' @return prediction matrix with one row per row of \code{newdata}. With \code{interval}, a matrix with the columns fit, lwr and upr for one response, otherwise a list of three matrices fit, lwr and upr.
#' The standard deviation or dispersion of the loss is fitted on the training data, so prediction intervals can be too narrow when the network overfits.
#'
#' @example /inst/examples/predict.citodnn-example.R
#' @export
predict.citodnn <- function(object,
                            newdata = NULL,
                            type=c("link", "response", "class"),
                            device = NULL,
                            batchsize = NULL,
                            return_embeddings = FALSE,
                            interval = c("none", "confidence", "prediction"),
                            level = 0.95,
                            ...) {

  interval = match.arg(interval)
  if(interval == "confidence") stop("Confidence intervals need a bootstrapped model, fit it with dnn(bootstrap = ).", call. = FALSE)
  if(interval != "none") check_unconditional(object, newdata)
  if(interval == "prediction") return(interval_prediction(list(object), newdata, interval, level, 1L, device, batchsize))

  checkmate::assert( checkmate::checkNull(newdata),
                     checkmate::checkMatrix(newdata),
                     checkmate::checkDataFrame(newdata),
                     checkmate::checkScalarNA(newdata))

  object <- check_model(object)

  type <- match.arg(type)

  if(is.null(device)) device <- object$training_properties$device
  device <- check_device(device)

  object$net$to(device = device)
  object$loss$to(device = device)

  if(is.null(batchsize)) batchsize <- object$training_properties$batchsize

  # embeddings are hidden-layer activations, to which no inverse link applies
  if(type %in% c("response", "class") && !return_embeddings) {
    link <- response_invlink(object$loss)
  }else{
    link = function(a) a
  }

  Z = NULL
  kept = NULL
  given = NULL

  if(is.null(newdata)){
    sample_names <- rownames(object$data$X)
    X = torch::torch_tensor(object$data$X)
    if(!is.null(object$model_properties$embeddings)) {
      Z = torch::torch_tensor(object$data$Z, dtype = torch::torch_long())
    }
  } else {
    had_rownames <- !is.null(rownames(newdata))
    newdata <- prepare_newdata(object, newdata)
    masked <- object$model_properties$masking$names
    mm <- stats::model.matrix(stats::as.formula(stats::delete.response(object$call$formula)), to_sentinel(newdata, masked), xlev = object$data$xlvls)[,-1,drop=FALSE]
    mm <- from_sentinel(mm, masked, NaN)
    # model.matrix drops rows containing NAs: the embedding codes and Y follow the rows it kept,
    # and the dropped rows come back as NA at the end
    kept <- if(is.null(rownames(mm))) seq_len(nrow(newdata)) else match(rownames(mm), rownames(newdata))
    sample_names <- if(had_rownames) rownames(newdata) else NULL
    given <- newdata_inputs(object, newdata, kept)
    X <- torch::torch_tensor(mm)

    if(!is.null(object$model_properties$embeddings)) {
      keep <- if(is.null(rownames(mm))) seq_len(nrow(newdata)) else rownames(mm)
      Z = torch::torch_tensor(embedding_codes(object, newdata[keep, , drop = FALSE]), dtype = torch::torch_long())
    }
  }

  if(!is.null(given)) {
    if(nrow(given) > 0 && all(!is.na(given))) warning("Every response input is given in 'newdata', so these responses are not predicted; set the cells to predict to NA.", call. = FALSE)
    X <- torch::torch_cat(list(X, torch::torch_tensor(given)), 2L)
  }

  if(is.null(Z)) {
    dl <- get_data_loader(X, batch_size = batchsize, shuffle = FALSE)
  } else {
    dl <- get_data_loader(X, Z, batch_size = batchsize, shuffle = FALSE)
  }

  # collected and bound once, rbind() per batch is quadratic in the number of batches (#132)
  pred <- list()
  # no autograd graph: it would hold the activations of every batch until the next one
  torch::with_no_grad(coro::loop(for(b in dl) {
    if(is.null(Z)) out <- object$net(b[[1]]$to(device = device, non_blocking= TRUE), return_embeddings = return_embeddings)
    else out <- object$net(b[[1]]$to(device = device, non_blocking= TRUE), b[[2]]$to(device = device, non_blocking = TRUE), return_embeddings = return_embeddings)
    pred[[length(pred) + 1]] <- torch::as_array(link(out)$to(device="cpu"))
  }))
  pred <- do.call(rbind, pred)

  if(!return_embeddings) {
    if(!is.null(given)) pred[, object$model_properties$masking$resp][!is.na(given)] <- NA

    if(!is.null(object$loss$responses)) {
      colnames(pred) <- object$loss$responses
    }
    if(type == "class") pred <- class_prediction(object$loss, pred)
  }
  if(!is.null(kept)) pred <- fill_rows(pred, kept, nrow(newdata))
  if(!is.null(sample_names) && !is.null(dim(pred))) rownames(pred) <- sample_names

  return(pred)
}

# one output row per row of newdata, NA where a predictor was NA
fill_rows = function(x, kept, n) {
  if(length(kept) == n) return(x)
  if(is.null(dim(x))) {
    out = x[rep(NA_integer_, n)]
    out[kept] = x
  } else {
    out = x[rep(NA_integer_, n), , drop = FALSE]
    out[kept, ] = x
  }
  out
}




#' @rdname predict.citodnn
#' @export
predict.citodnnBootstrap <- function(object,
                                     newdata = NULL,
                                     type=c("link", "response", "class"),
                                     device = NULL,
                                     batchsize = NULL,
                                     reduce = c("mean", "median", "none"),
                                     interval = c("none", "confidence", "prediction"),
                                     level = 0.95,
                                     nsim = NULL, ...) {

  # without newdata every replicate would predict its own resampled rows; the response inputs are unknown, as for one model
  if(is.null(newdata)) newdata = unconditional(object, object$data$data)
  interval = match.arg(interval)
  if(interval != "none") {
    check_unconditional(object, newdata)
    models = converged_models(object)
    if(is.null(nsim)) nsim = ceiling(1000 / length(models))
    if(interval == "confidence" && length(models) < 20) warning("Confidence interval from ", length(models), " converged replicates; its tail quantiles are unreliable with fewer than 20.", call. = FALSE)
    return(interval_prediction(models, newdata, interval, level, nsim, device, batchsize))
  }

  checkmate::assert( checkmate::checkNull(newdata),
                     checkmate::checkMatrix(newdata),
                     checkmate::checkDataFrame(newdata),
                     checkmate::checkScalarNA(newdata))

  type <- match.arg(type)
  reduce <- match.arg(reduce)

  # a factor per replicate cannot be aggregated, so for type = "class" the replicates are
  # averaged on the response scale and the class is taken from the aggregate
  predictions = once_identity_invlink(lapply(converged_models(object), function(m) stats::predict(m, newdata = newdata, type = if(type == "class") "response" else type, device = device, batchsize = batchsize)))
  predictions = abind::abind(predictions, along = 0L)

  if(reduce == "none") return(predictions)

  aggregated = if(reduce == "mean") apply(predictions, 2:3, mean) else apply(predictions, 2:3, stats::median)

  if(type == "class") return(class_prediction(object$models[[1]]$loss, aggregated))
  return(aggregated)
}




# exact quantiles for a single model, pooled draws over the replicates of a bootstrap (#156)
interval_prediction = function(models, newdata, interval, level, nsim, device = NULL, batchsize = NULL) {
  if(interval == "prediction" && !inherits(cell_loss(models[[1]]$loss), c("gaussian loss", "poisson loss", "negative binomial loss")))
    stop("Prediction intervals require a loss that corresponds to a likelihood with a continuous or count response (gaussian, poisson or nbinom).", call. = FALSE)
  p = c((1 - level) / 2, (1 + level) / 2)
  mu = once_identity_invlink(lapply(models, function(m) stats::predict(m, newdata, type = "response", device = device, batchsize = batchsize)))
  fit = Reduce(`+`, mu) / length(mu)
  if(interval == "prediction" && length(models) == 1) {
    d = response_distribution(models[[1]]$loss, mu[[1]])
    return(interval_result(fit, d$q(p[1]), d$q(p[2])))
  }
  draws = if(interval == "confidence") mu else unlist(lapply(seq_along(models), function(i) {
    d = response_distribution(models[[i]]$loss, mu[[i]])
    replicate(nsim, d$r(), simplify = FALSE)
  }), recursive = FALSE)
  # type 1 returns observed counts; the default interpolates between them
  discrete = interval == "prediction" && inherits(cell_loss(models[[1]]$loss), c("poisson loss", "negative binomial loss"))
  q = apply(abind::abind(draws, along = 3), 1:2, stats::quantile, probs = p, names = FALSE, type = if(discrete) 1 else 7)
  interval_result(fit, matrix(q[1, , ], nrow(fit)), matrix(q[2, , ], nrow(fit)))
}

interval_result = function(fit, lwr, upr) {
  if(ncol(fit) == 1) return(cbind(fit = fit[, 1], lwr = lwr[, 1], upr = upr[, 1]))
  dimnames(lwr) = dimnames(upr) = dimnames(fit)
  list(fit = fit, lwr = lwr, upr = upr)
}




#' Plot the effects or the architecture of a DNN
#'
#' \code{plot_type = "ALE"} (default) plots the accumulated local effects of the features (see \code{\link{ALE}}); \code{plot_type = "arch"} draws the network architecture as a graph, including embeddings and fixed effects, and needs the packages 'ggraph' and 'igraph'.
#'
#' @param x a model created by \code{\link{dnn}}
#' @param plot_type "ALE" or "arch" (architecture)
#' @param node_size size of node in plot
#' @param scale_edges edge weight gets scaled according to other weights (layer specific)
#' @param ... no further functionality implemented yet
#' @return For "ALE", the plots of \code{\link{ALE}}; for "arch", a 'ggraph' plot of the network.
#' @example /inst/examples/plot.citodnn-example.R
#' @export
plot.citodnn<- function(x, plot_type = c("ALE", "arch"), node_size = 1, scale_edges = FALSE,...){

  plot_type = match.arg(plot_type)

  if(plot_type == "arch") {

    if(!is.null(x$model_properties$custom)) {
      cat("Custom architectures cannot be visualized.\n")
      x = check_model(x)
      print(x$net)
      return(invisible(NULL))
    }

    sapply(c("igraph","ggraph","ggplot2"),function(x)
      if (!requireNamespace(x, quietly = TRUE)) {
        stop(
          paste0("Package \"",x,"\" must be installed to use this function."),
          call. = FALSE
        )
      })
    checkmate::qassert(node_size, "R+[0,)")
    checkmate::qassert(scale_edges, "B1")
    p = plot_architecture(x, node_size, scale_edges)
    print(p)
  } else {
    p = ALE(x)
  }
  return(invisible(p))
}


# Nodes and edges are read from the named parameters (l_k layers, e_k embeddings, fe fixed effects), so embeddings
# are drawn as a factor node feeding its dimensions and fixed effects as inputs wired straight to the output
plot_architecture = function(x, node_size, scale_edges) {
  x = check_model(x)
  p = coef.citodnn(x)$net_parameters
  layers = grep("^l_[0-9]+\\.weight$", names(p), value = TRUE)
  W = p[layers[order(as.integer(sub("^l_([0-9]+)\\..*", "\\1", layers)))]]
  emb_dims = if(is.null(x$model_properties$embeddings)) integer(0) else sapply(x$model_properties$embeddings$args, function(a) a$dim)
  fe = x$model_properties$fe
  dnn_names = if(is.null(fe)) colnames(x$data$X) else colnames(x$data$X)[-fe$cols]
  sizes = c(ncol(W[[1]]), sapply(W, nrow))
  n = length(sizes)

  nodes = do.call(rbind, lapply(seq_len(n), function(l) data.frame(name = paste0(l, ";", seq_len(sizes[l])), x = l, label = "")))
  nodes$label[nodes$x == 1] = c(unlist(lapply(seq_along(emb_dims), function(k) paste0(x$Z_formula[k], "[", seq_len(emb_dims[k]), "]"))), dnn_names)
  if(length(x$loss$responses) == sizes[n]) nodes$label[nodes$x == n] = x$loss$responses
  edges = do.call(rbind, lapply(seq_along(W), function(l) data.frame(
    from = paste0(l, ";", rep(seq_len(ncol(W[[l]])), each = nrow(W[[l]]))),
    to = paste0(l + 1, ";", rep(seq_len(nrow(W[[l]])), ncol(W[[l]]))),
    value = c(W[[l]]), type = "network")))

  if(length(emb_dims)) {
    first = cumsum(c(0, emb_dims))
    nodes = rbind(nodes, data.frame(name = paste0("e;", seq_along(emb_dims)), x = 0, label = x$Z_formula))
    edges = rbind(edges, do.call(rbind, lapply(seq_along(emb_dims), function(k) data.frame(
      from = paste0("e;", k), to = paste0("1;", first[k] + seq_len(emb_dims[k])),
      value = apply(p[[paste0("e_", k, ".weight")]], 2, stats::sd), type = "embedding"))))
  }
  if(!is.null(fe)) {
    w = p$fe.weight
    nodes = rbind(nodes, data.frame(name = paste0("fe;", seq_along(fe$cols)), x = 1, label = fe$names))
    edges = rbind(edges, data.frame(from = paste0("fe;", rep(seq_along(fe$cols), each = nrow(w))),
                                    to = paste0(n, ";", rep(seq_len(nrow(w)), ncol(w))),
                                    value = c(w), type = "fixed effect"))
  }
  edges$value[!is.finite(edges$value)] = 0
  if(scale_edges) edges$value = stats::ave(edges$value, edges$type, FUN = function(v) if(length(v) > 1) as.vector(scale(v)) else v)
  # every column spans the full height, so a few inputs are not squeezed between wide hidden layers
  height = max(table(nodes$x)) - 1
  nodes$y = stats::ave(seq_len(nrow(nodes)), nodes$x, FUN = function(i) if(length(i) == 1) 0 else height / 2 - (seq_along(i) - 1) * height / (length(i) - 1))
  nodes$hjust = ifelse(nodes$x <= 1, 1.15, -0.15)

  graph = igraph::graph_from_data_frame(edges, vertices = nodes)
  layout = ggraph::create_layout(graph, layout = "manual", x = nodes$x, y = nodes$y)
  ggraph::ggraph(layout) +
    ggraph::geom_edge_link(ggplot2::aes(edge_width = abs(value), edge_colour = type), edge_alpha = 0.6) +
    ggraph::geom_node_point(size = node_size) +
    ggraph::geom_node_text(ggplot2::aes(label = label, hjust = hjust), size = 3) +
    ggraph::scale_edge_width(range = c(0.1, 2), guide = "none") +
    ggraph::scale_edge_colour_manual(values = c(network = "grey30", embedding = "#1b9e77", `fixed effect` = "#d95f02"), name = NULL) +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(add = 1)) +
    ggplot2::theme_void()
}

utils::globalVariables(c("value", "type", "label", "hjust"))

#' @rdname plot.citodnn
#' @param plot_type plot ALE or architecture
#' @param which_model which model from the ensemble should be plotted
#' @export
plot.citodnnBootstrap <- function(x, plot_type = c("ALE", "arch"), node_size = 1, scale_edges = FALSE,which_model = 1,...){
  plot_type = match.arg(plot_type)
  if(plot_type == "arch") plot(x$models[[which_model]], plot_type = "arch", node_size = node_size, scale_edges = scale_edges)
  else ALE(x, ...)
}





