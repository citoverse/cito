# cito 1.4 (development)

## Changed behaviour
* When `early_stopping` stops the training, the model uses the weights of the best epoch (`use_model_epoch = "best"`) instead of those of the last epoch, which lie `early_stopping` epochs past the best one; `predict()`, `summary()` and the xAI methods change with it. `continue_training()` continues from the last epoch as before. `m$use_model_epoch = "last"` restores the old result.
* NA in a response is no longer a reason to drop the row: with several response columns and an elementwise loss (mse, mae, gaussian, bernoulli, poisson, nbinom, custom), `dnn()`, `cnn()` and `mmn()` score only the observed cells, so a site with one unsurveyed species keeps its other species. Before, `dnn()` removed the whole row without a message (1.7 % NA cells removed 31 % of the rows in one example) and `cnn()` stopped. Rows that are still removed (NA in a predictor, NA with a joint loss) are reported with a message. Old results are reproduced with `complete.cases()` before fitting. Tuning, bootstrap and `continue_training()` keep the rows as well.
* `predict(type = "response")` of an mvp model returns the marginal occurrence probability, `Phi(eta / sqrt(1 + |L_j|^2))` with the latent factors integrated out, instead of the probability at latent factors of zero, which was too extreme for species with large loadings (in one simulation the RMSE to the true probability fell from 0.168 to 0.042). Everything computed on the response scale changes with it (log-loss, calibration); per-species AUC and `type = "class"` do not.

* `predict()` of a `dnn()` returns one row per row of `newdata`, with NA where a predictor is NA, instead of dropping those rows; `terra::predict()` therefore works without `na.rm = TRUE`.
* `mmn(data_augmentation = )` gives all images of a sample the same random flips and rotations, so co-registered images of one site stay aligned; before, each image drew its own. User-defined augmentation functions that draw from R's random number generator are synchronised in the same way. `sync_augmentation = FALSE` restores independent draws.

## New features
* `predict(map = TRUE, step = )` for `cnn()` and for `mmn()` with only raster inputs: one prediction per block of `step` x `step` pixels over the whole raster of `raster_patches()`, returned as a data.frame of `x`, `y` and the predictions that `terra::rast(type = "xyz")` turns into a map.
* custom losses as `torch::nn_module`: `loss = nn_module(forward = function(pred, true) ..., invlink = , link = )`; `predict(type = "response")` and the xAI methods apply its `invlink()`, `link()` sets the baseline loss, and its `nn_parameter()`s are trained with the network (#165).
* checkpoints: `dnn()`, `cnn()` and `mmn()` take `checkpoints = config_checkpoints(path, every = )` and save the training to a folder while it runs; `load_checkpoint(path)` returns the model at the last saved epoch (or the best one), and `continue_training()` resumes it with the optimizer, scheduler, early-stopping and random number state of the interrupted run, so that on the CPU the result equals an uninterrupted training. The data are written once per training (`model.rds`); each checkpoint rewrites only weights, optimizer state, losses and random number state (`state.rds`), and a diverged state never overwrites the last finite one. Bootstrap replicates get one subfolder each.
* input masking: dnn(masking = ~ x1 + x2) hides predictors at random during training (rate drawn per row from U(0,1)) so that NA predictors can be predicted from. Responses that are also predictors in the formula, `dnn(cbind(sp1, sp2, sp3) ~ temp + sp1 + sp2 + sp3)`, or response columns in X with the X/Y interface, are always hidden at random and scored only where hidden (the conditional MLP++ of masked community models); predict() conditions on the responses in newdata (NA = unknown). mmn(masking = ~ modality) hides whole modalities
* mmn(masking = ) also masks single predictors of dnn() terms; a dnn() term of responses gives the response as input (the conditional MLP++ with images and other modalities): mmn(Y ~ dnn(~ ., data = env) + cnn(X = s2) + dnn(~ ., data = Y), masking = ~ bio1 + s2), and predict() conditions on the observed species in that term's data of newdata
* butterflies dataset (55 species at 2609 sites)
* `loss = "binomial"` for several responses: the response holds the successes of all J responses, then their failures (`cbind(s1, s2, s3, f1, f2, f3)`), so the number of trials can differ between rows and responses, e.g. detections out of visits per species. `simulate(size = )` takes a matrix with one column per response.
* `dnn(masking = )` with `bootstrap` and hyperparameter tuning: every replicate draws its own masks and `predict()` on a bootstrapped model aggregates the conditional predictions; a tuning fold is scored on the cells hidden by one random mask per row. `summary()` warns when the responses are also predictors.
* `dnn()`, `cnn()` and `mmn()` get `metrics = `: performance metrics per epoch next to the loss, built-in (`"auc"`, `"logloss"`, `"tjur"`, `"accuracy"`, `"rmse"`, `"r2"`, `"spearman"`, by loss) or custom `function(pred, true)`, computed on the validation set from the predictions of the validation loop, shown in the epoch line, print() and a second panel of the training plot, and stored per response in `fit$metrics`; `metrics_train = TRUE` adds approximate training metrics. Early stopping stays on the loss (#171)

## Bug fixes
* `raster_patches()`: windows of coordinates on a half pixel (pixel centres with an even window) were placed one pixel off for about half of the sites when the pixel size is not exact in binary (e.g. lon/lat grids); halves are now detected with a tolerance of 1e-6 pixels.
* `predict(type = "class")` of a multi-response bernoulli model with the responses as predictors returned the most probable response instead of the 0/1 matrix.
* Forked processes (`parallel::mclapply()`, `future::multicore`) hung after the parent session had used torch. cito now runs single-threaded in a forked child, so fitting and prediction work there as long as the parent has not trained; once it has (or has computed conditional effects), training and conditional effects in a forked child stop with an error that points to PSOCK clusters, `future::multisession` or callr, because torch's autograd thread pool does not survive the fork (mlverse/torch#1044) (#134).
* `predict()` of `dnn()`, `cnn()` and `mmn()` and the permutation importance of `mmn()` ran with autograd on, so every batch built a graph of its activations; they now run under `torch::with_no_grad()`.
* `predict(type = "response")` with a custom loss function returned the link scale without saying so; it now warns (once for a bootstrapped model) and points to the `nn_module` form with an inverse link (#165).
* `dnn(bootstrap = , validation = )`: each replicate drew its validation rows from its own resampled data, so a row drawn twice could be in the validation and the training part at once (38-63 % of the validation rows in the example of #170) and early stopping was measured partly on training data. The validation rows (or blocks, with `bootstrap_blocking_variable`) are now held out once before resampling; every replicate is bootstrapped from the rest and validated on the same rows (#170).
* `continue_training()` of a `cnn()` or `mmn()` dropped the data augmentation of the original fit.
* `residuals()` and `fitted()` of an `mmn()` model returned NULL; they now work as for `dnn()`, on the training rows.

# cito 1.3

## Changed behaviour

* Regularization moved from the loss into the optimizer step (#106). The L2 part of `lambda`/`alpha` is now the squared norm (ridge), not the Euclidean norm of each weight matrix, so the same `lambda` gives a different fit than in cito <= 1.2. L2 enters the gradient; L1 is a proximal soft-thresholding step after each step of `"sgd"` and `"adam"`, so weights become exactly zero (other optimizers keep the subgradient). Embeddings are penalized only by `e(lambda, alpha)`, no longer also by the global `lambda` in `dnn()`, and `e(lambda, alpha)` now works in `mmn()`. Weights that are not trained (`e(train = FALSE)`, frozen transfer layers) are not penalized. An optimizer's own `weight_decay` is applied on top of `lambda`, not instead of it. Training with `lambda > 0` was faster in one measurement (an MLP with two hidden layers of 50 units, sgd, n = 500, on the CPU: 1.37 s instead of 1.94 s for 600 steps). The precomputed vignettes A and C were computed under the old penalty and are re-knit before release.
* `residuals()` returns a numeric vector (a matrix for several responses) instead of a data frame with the columns `true` and `pred`, which paired the observations with the link-scale prediction; `type = "pearson"` is new (#155).
* `continue_training()` resumes the optimizer and the learning rate scheduler where the previous training stopped (learning rate, momentum buffers, Adam moments), and `init_optimizer = FALSE` is now the default. `init_optimizer = TRUE` restores the old behaviour of a fresh optimizer. A fresh optimizer is also used, with a message, when `changed_params` changes `lr`, `optimizer` or `lr_scheduler`, when the previous training did not converge, when a one-cycle schedule has fewer steps left than the epochs requested, and for models fitted with cito <= 1.2. The optimizer state is stored in `model$optimizer_state` and survives `saveRDS()`; the live `model$optimizer` is no longer kept (#151, #95).
* `continue_training()` on the original data continues early stopping and the best-epoch weights from the previous training instead of starting both afresh.
* Bootstrapped models: `successfull` is TRUE only if every replicate converged. Replicates whose loss became NA or whose training was cancelled are left out of `predict()`, `summary()`, `PDP()`, `ALE()` and `conditionalEffects()`, with a warning every time that states on how many replicates the result is based; standard errors and p-values are then conditional on convergence. Hyperparameter tuning of a bootstrapped model scores a fold on its converged replicates and fails it only if none converged. `coef()` returns all replicates, named `replicate_<i>`, and warns about the diverged ones (#145).
* `predict(type = "class")` thresholds the probability at 0.5 for binomial, bernoulli and mvp, and stops for losses without classes (mse, mae, gaussian, poisson, nbinom) and for custom losses with a single output (#137). For binomial models fitted with cito <= 1.2 on a factor response, which do not store the class labels, it stops as well.
* `custom_parameters` are visible inside the custom loss function only, no longer as variables in the environment where the function was defined (often the global environment). A helper function that the loss calls and that refers to such a parameter by name must now receive it as an argument (#142).
* The warning when training stops on a non-finite loss now also catches Inf, names the likely causes (unscaled predictors or response, a learning rate too high for the optimizer) and the columns with the largest sd or |mean| in the last batch. It has the class `cito_loss_na` (#154).

## New features

* `simulate()`, `logLik()` and `fitted()` for `dnn()` models, for losses that correspond to a likelihood (gaussian, poisson, nbinom, bernoulli, binomial); `simulate()` on bootstrapped models draws one replicate per simulation. `logLik()` has `df = NA`. The nbinom `loss$simulate()` used the first dispersion for every response of a multi-response model, recycled down the rows (#155, #16, #87, #120).
* `predict(interval = "prediction")` for the gaussian, poisson and nbinom losses: exact quantiles of the fitted distribution, or draws pooled over the replicates of a bootstrapped model. `interval = "confidence"` for bootstrapped models gives quantiles over the replicates. Other losses stop with a message that a likelihood is required (#156, #52).
* `?summary.citodnn` documents `out_of_bag = TRUE` for the permutation importance of bootstrapped models and that all importances are computed in-sample (#157).
* Bootstrap replicates store their row indices instead of copies of the data; the data are kept once and shared by all replicates. A saved model with 50 replicates (n = 5000, 20 predictors) shrank from 228 MB to 54 MB; the rest is mostly the cached conditional effects.
* `mmn(num_threads = )` as in `cnn()` (#131).
* `raster_close()` and `cito_decoder_available()` are exported (#131).

## Bug fixes

* `continue_training()` no longer trains the input model in place (#146).
* Parallel tuning and `config_optimizer()` / `config_lr_scheduler()` accept variables, not only literals; the tuned model's `call` is the user's call. With the X/Y interface, the tuning folds now subset the data (#152, #140, #82).
* `config_lr_scheduler("one_cycle")` passed `last_epoch` and `final_div_factor` to torch in swapped positions.
* Permutation importance passes the observation weights to the loss, scores multinomial, clogit and mvp jointly over their outputs, and scores every response of a multi-response model with its own loss parameter (#153, #94, #136).
* Blocked bootstrap with blocks of unequal size failed, and the blocking variable was not aligned with the data after rows with NA were dropped (#138).
* `PDP()` failed for models with `e()` (#139).
* `conditionalEffects()` on bootstrapped models ignored `method`, `epsilon`, `subsample`, `batchsize` and `device` (#141).
* `config_tuning(cancel = FALSE)` was ignored; `custom_parameters` were written into the environment of the custom loss function, often the global environment; `print()` of a bootstrap summary returned NULL elements (#142).
* `predict()` collects the batches and binds them once instead of growing the result per batch (#132).
* `predict()` of a bootstrapped model without `newdata` averaged every replicate over its own resampled rows; it now predicts the training data with every replicate. The analytical `ALE()` of bootstrapped models paired the conditional effects of a replicate's resampled rows with the training data (#158).
* After `model$use_model_epoch = "best"` and a `predict()`, switching back to `"last"` still predicted with the best-epoch weights, because the net is shared between copies of the model object; the loaded epoch is now recorded on the net (#159).
* `e(lambda = l)` and the other `e()` arguments are evaluated in the formula's environment, so variables defined inside a function work; before, `e(lambda = lambda)` silently took the `lambda` of `dnn()` (#160).
* The X/Y interface failed for a response matrix with partly unnamed columns, e.g. `Y = cbind(s, size - s)` for the binomial loss (#161).
* Tuning with `bootstrap_blocking_variable` failed with the formula interface, because the blocking variable was not subset to the training rows of each fold. It is subset now, and the folds are blocked by it when `config_tuning(blocking = )` is not given.
* `dnn()` without `data` takes the variables from the formula's environment, e.g. `with(iris, dnn(Sepal.Length ~ Species))` (#69).

# cito 1.2.1

## Bug fixes

* The package failed to compile on macOS: the IJG libjpeg 9 headers used by CRAN define the enumerators FALSE and TRUE, which clash with R's Rboolean. The JPEG decoder now lives in its own source file that includes no R headers.

# cito 1.2

## New features

* Analytical ce 
* Analytical ALE
* Importance based on ALE
* MMN
* CNN: cnn(), create_architecture(), conv(), linear(), maxPool(), avgPool() and transfer() are now exported
* weights argument for custom likelihoods
* custom argument for dnn() and cnn(): user-provided nn_module architectures, also usable as submodules within mmn()
* new losses: bernoulli, nbinom, multinomial and clogit; loss = "softmax" is deprecated in favor of loss = "cross-entropy"
* tree_data dataset
* data augmentation for cnn() (data_augmentation), and image folders (jpeg/png/tiff) as input
* transfer(rgb = FALSE) averages the pretrained weights of the first convolutional layer for non-RGB data
* ignite_adam optimizer
* hooks argument of dnn(), evaluated after every epoch
* blocked resampling: config_tuning(blocking = ) for the CV folds and dnn(bootstrap_blocking_variable = ) for the bootstrap
* ce and ce_method arguments of dnn(): conditional effects are computed once at the end of the training and stored on the model, so summary() and ALE() do not have to recompute them. ce = <number> sets the number of observations used for them
* predict(..., batchsize = ) and predict(..., return_embeddings = )
* raster_patches(): cnn() and mmn() train on windows cut from one large GeoTIFF around each observation's coordinates, read batch by batch (with libtiff 4.5 or newer while the previous batch trains), instead of pre-extracted image files; preprocessing (transform, center/scale or standardize, fill and a missing-pixel channel) is part of the raster input, and like = reuses it for new sites; predict() refuses raster windows of another shape and warns when their preprocessing differs from the training windows. as.array() returns the preprocessed windows. num_threads of cnn() sets the number of threads of the compiled image decoder and the raster reader. Requires libtiff
* fe() adds linear effects to dnn() on the link scale, e.g. dnn(Y ~ X1 + fe(Temp + I(Temp^2)) + e(Site)); the variables in fe() are excluded from the network and from ".", the fixed effects have their own lambda and alpha and are not regularized by the global ones, and coef() returns them as fixed_effects
* plot(plot_type = "arch") draws embeddings (a factor node feeding its embedding dimensions) and fixed effects (inputs wired to the output), and labels inputs and outputs

## Breaking changes

* models fitted with cito <= 1.1 cannot be used with 1.2, because the stored model structure changed; they are rejected with an informative message (refit them, or use the cito version they were fitted with)

## Changes in default behavior

* summary() now reports the ALE-based importance by default (importance = "ale"), the previous behavior is importance = "permutation", which is now reported as the relative increase in error (previously the ratio)
* ALE() computes the curve analytically from the conditional effects by default (analytical = TRUE)
* continue_training() no longer has a verbose argument, the setting of the original fit is reused
* the conditional effects calculated after training are now based on at most 5000 observations, and on fewer when the model has many features, because the stored effects grow with the number of features squared. The averages they are used for are unaffected (below 2% deviation from the full data at 2000 observations). dnn(ce = <number>) sets the number of observations, dnn(ce = FALSE) turns them off
* the ALE-based importance now weights the curve by the empirical frequency of the feature values instead of by a kernel density estimate. The density weighting squared the empirical density, which over-weighted the mode and recovered only about 60% of the variance of the predictions in an additive simulation
* Depends on R (>= 4.1.0)

## Bug fixes

* predict(..., return_embeddings = TRUE, type = "response") no longer applies the inverse link to the embeddings
* continue_training() refuses raster windows of another shape, and warns about other preprocessing, as predict() does
* an ordered factor response is kept as a factor for the classification losses; only ordered predictors are converted to integers
* loss = "gaussian": the standard deviation is softplus(parameter), initialized at the SD of the response, instead of a clamped parameter; the parameter could leave the clamp range, where its gradient is zero, and fits went NaN (8 of 10 seeds for a linear network); m$loss$parameter_link() returns the SD
* dnn(X = , Y = , weights = ) with a weighted custom loss no longer fails with "no 'dimnames' attribute"
* mmn() stops with an informative error when its data streams have different numbers of rows (e.g. after rows with NA were dropped from a dnn() term) instead of a torch indexing error
* mmn() stores its weights, so continue_training() (which gains a weights argument for mmn()), summary() and plot() pass them to a weighted loss; before, a weighted loss called without them aborted in torch or crashed the R session
* models saved with saveRDS are now rebuilt via build_model() when reloaded (invalid pointer state)
* baseloss and burnin are now forwarded to bootstrap replicates, and weighted (custom) losses receive the weights as torch tensor when the baseloss is computed
* ACE() (conditionalEffects(..., method = "finite")) now returns the same object structure as ACEanalytical() (both scales, vars, row_indices), return_vars works with the finite method
* summary(), plot() and ALE() work for models fitted with ce = FALSE
* conditionalEffects(method = "finite", interactions = TRUE) scaled the cross derivatives by the step size of the first feature squared instead of by the product of the two step sizes, so every off-diagonal effect was wrong by the ratio of the two feature standard deviations
* conditionalEffects(data = , subsample = ) drew the subsample size from the training data and failed whenever the new data had fewer rows
* the ALE weights are normalized for every weighting scheme; weighted = FALSE previously returned unnormalized weights and produced meaningless importances
* formulas with derived terms (dnn(y ~ a*b), dnn(y ~ log(a) + b)) no longer fail with "undefined columns selected" while the factor levels are collected. The derived columns are still listed as separate variables by the xAI functions, which report an importance of zero for them
* ALE(analytical = TRUE) uses the conditional effects of the data it is given instead of the ones stored from the training data
* continue_training() updates the stored conditional effects, summary() and ALE() no longer report the effects of the model before the call
* hyperparameter tuning works with a custom loss function that is not defined in the global environment
* mmn() resolves symbols in the formula in the environment of the formula, so it can be called via do.call() or from within another function
* mmn() accepts custom submodules for both dnn() and cnn() without warning
* weights are rejected with an informative error for likelihoods that cannot use them, instead of failing during the first epoch
* cnn(weights = ) works for factor responses
* config_lr_scheduler("multiplicative") passes lr_lambda on, the scheduler failed on the first step before
* summary() of a bootstrapped model works when the replicates were fitted with ce = FALSE
* the nbinom likelihood exposes the dispersion via parameter_link() again, and simulate() works
* permutation importance no longer has an unreachable exhaustive branch that errored for large n_permute
* visualize.training() no longer errors when the loss is NA for every epoch (aborted training)
* dnn(), cnn() and mmn() no longer hang on data sets with 5 or fewer observations. The default batchsize is round(0.1*n), which was 0 there, and a dataloader with batch_size = 0 has length Inf and yields empty batches forever
* predict(model, type = "class") works for bootstrapped models. The replicates are now averaged on the response scale and the class is taken from the aggregate, previously the per-replicate factors were passed to abind() and the call errored
* predict(model, newdata = ) works when newdata contains NAs. model.matrix() drops those rows, but the sample names and the embedding codes were still taken from the full newdata, which errored or misaligned the predictions
* config_optimizer() accepts vector-valued parameters (adam's betas, rprop's etas and step_sizes). The parameter names were dropped when the optimizer was built, so those values were passed positionally and shifted every following argument
* continue_training() passes changed_params on to the replicates of a bootstrapped model instead of ignoring it
* blocked hyperparameter tuning no longer warns about a recycling mismatch when the number of blocks is not a multiple of CV
* conditionalEffects(data = ) works when the new data contains NAs. Those rows are dropped from the model frame, but the row indices were still drawn from the full data, which aborted the analytical method inside torch ("index out of bounds") and made the finite method fail on a length mismatch
* the mvp likelihood returns one value per observation like every other likelihood, instead of a single reduced value
* the development notes at the repository root (and E-CNN_and_MMN.md) are excluded from the build, they were shipped in the tarball before
* images read from a folder are no longer scaled down by a factor of 255. base_loader() returns values in [0, 1] and cito divided by 255 on top of that, so JPEG and PNG inputs reached the network in [0, 1/255] while TIFF inputs, which were not divided, reached it in [0, 1]
* multi-band TIFFs that store their bands as separate planes (GDAL's INTERLEAVE=BAND) are no longer read incorrectly. tiff::readTIFF() returns wrong pixel values for that layout without raising an error, so models were trained on corrupted inputs. cito now reads such files through its compiled decoder, and the fallback reader refuses them with an explanatory message instead of continuing silently
* summary() of an mmn() model reports the permutation importance of each data stream instead of repeating print(). One stream is shuffled across the batch while the others are left intact, and the increase in loss is what that stream contributed; the standard deviation across permutations is given beside the estimate, because a stream that contributes little can come out negative by chance
* plot() works on an mmn() model, drawing either the stream importance or, with plot_type = "arch", the whole architecture: one row per data stream with its submodel, the width each stream contributes to the concatenated representation, and the fusion network on top
* mmn() gains weights, which dnn() and cnn() already had
* loss = "binomial" computes the likelihood on the logit scale. log(1 - p) underflowed once the predicted logit reached 17, so well-separated 0/1 data turned the loss NaN and stopped the training
* a NA loss stops the training with a warning, also with verbose = FALSE; before, the model was returned silently and predicted NA
* predict(newdata = ), conditionalEffects(data = ) and continue_training(data = ) code e() variables on the levels of the training data. They used the levels of the new data, so a subset with dropped levels was given the embedding of another level; unknown levels are an error, and character columns are accepted as at fit
* ordered predictors in new data (predict(), conditionalEffects(), ALE(), PDP(), continue_training()) are converted to the integer codes of the training levels, as at fit; before, they entered as polynomial contrasts, which gave wrong predictions for two levels and an error for more
* summary() names the categorical features that the "ale" and "ce" importances leave out, and points to importance = "permutation"
* predict() on an mmn() model checks newdata against the fitted model: a wrong image size used to surface as a torch matmul error several frames down, and data streams of differing length were silently truncated to the shortest
* a fitted cnn(), dnn() or mmn() no longer carries the training data. An argument of get_loss() that was never forced kept the promise's environment alive, and through it the frame holding X, so saveRDS() wrote the whole training set into the model: a fit on 3.3 MB of images produced a 4.8 MB file, and the fold models of a real analysis reached 14 GB each. object.size() does not follow a closure's environment, which is why this was invisible
* the validation loop no longer builds an autograd graph it never uses. $train(FALSE) switches dropout and batch normalization but leaves autograd on, so monitoring a validation split cost as much memory as training on it; fine-tuning a pretrained backbone on a 24 GB card ran out of memory instead of fitting
* predict() on an mmn() model carries the sample names of the input through to the prediction matrix, as predict() on a cnn() and a dnn() already did. Without them a lookup such as metadata[rownames(pred), ] returns nothing and a downstream accuracy silently evaluates to NA rather than raising an error
* cloud-optimized GeoTIFFs can be read at all. A COG stores its overviews, and usually an internal mask, as further TIFF directories; cito passed every directory to readTIFF() and tried to stack images of different sizes and bit depths, which cannot succeed. Only full-resolution directories are used now
* palette and white-is-zero TIFFs are read by the compiled decoder instead of falling back; a palette image is expanded through its colormap, and white-is-zero returns the stored samples, which is what GDAL and tiff::readTIFF both do
* 32-bit float and signed 16-bit TIFFs are supported, which is what per-pixel embedding products and elevation models are distributed as. Their values pass through unscaled, since only unsigned integer samples carry an implied [0, 1] range
* folder images are decoded by a compiled reader when libjpeg, libpng and libtiff are available at install time, which is 9 to 14 times faster than the previous path and never materializes an R double array. Without those libraries cito falls back to the R readers, one format at a time
* GeoTIFF tags no longer raise four warnings per file
* folder inputs with .JPG, .PNG, .JPEG or .tif extensions are read instead of being rejected. The file type was matched case-sensitively, .tif was missing entirely, and the pattern was unanchored with an unescaped dot, so a file called "x.png.bak" was passed to the image reader while "photo.JPG" was not
* RGBA images keep their alpha channel on every decode path
* cnn() gains num_workers for folder inputs. The dataset no longer stores tensors, which previously made torch's parallel dataloader fail with "external pointer is not valid"
* weighted cross-validation in the hyperparameter tuning subsets matrix weights by row
* print() of a citoarchitecture without an input_shape no longer errors
* cito no longer registers head() methods for formulas, calls and names


# cito 1.1

## New features
* hyperparameter tuning (experimental)
* burnin parameter
* multivariate probit model
* X and Y support (alternative interface)
* negative binomial distribution

## Minor changes
* Improved vignette
* Improved README

## Bug fixes
* dropout is turned off after training (into evaluation mode)
* predict type was changed
* small bug in the activation functions
* extended support for mps devices



# cito 1.0.2

## New features
* conditional Effects (approximate linear effects)
* uncertainties via bootstrapping (can be forwarded to all functions)
* summary() can return standard errors and p-values for xAI metrics
* improved documentation / several new vignettes
* baseline loss 
* loss = inf/na is not captured, training is aborted and user will be warned
* mps (M1/M2 gpu) device is now supported
 
## Bug fixes
* early stopping (ignored validation loss)
* weights are only saved for best and last epoch
* gaussian likelihood works now properly
* regularization loss is not visualized
* reduce lr on plateau works now with validation loss


# cito 1.0.1

## New features 
* predict function can now return directly the class
* custom loss and parameter can now also be optimized
* summary function (importances) does now support loss = binomial


## Minor changes 
* print of summary is now more clear 

## Bug fixes
* in ALE function providing new data did not work properly
* Performance improvements with new dataloader
* ALE/PDP work now correctly for softmax
* PDP ICE return now correct curves
* Early stopping works now
* lr reducer on plateau didn't reduce lr
* Predictions are now made on cuda of the model is stored on cuda
