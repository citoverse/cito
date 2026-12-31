# Input masking for dnn() and mmn(): masked inputs are hidden at random in training, with one rate
# p ~ U(0,1) drawn per row and minibatch, and enter as unknown (0 plus an indicator), as do NA values.

masking_names = function(f) {
  if(!inherits(f, "formula") || length(f) != 2) stop("'masking' is a one-sided formula, e.g. ~ temp + prec.", call. = FALSE)
  vapply(flatten_sum(f[[2]]), function(t) {
    if(!is.name(t)) stop("Only names, '.' and '+' are allowed in 'masking', not '", deparse1(t), "'.", call. = FALSE)
    as.character(t)
  }, character(1))
}

# Responses that are also predictors of the formula: inputs, hidden at random in training (MLP++).
response_inputs = function(formula, responses, data = NULL) {
  if(is.null(formula) || length(formula) < 3) return(character(0))
  used = intersect(all.vars(formula[[3]]), responses)
  if(length(used) == 0) return(character(0))
  if(length(responses) < 2) stop("The response can be a predictor only with several response columns.", call. = FALSE)
  tt = if("." %in% all.vars(formula[[3]]) && !is.null(data)) stats::terms(formula, data = data) else stats::terms(formula)
  labels = attr(tt, "term.labels")
  for(v in used) {
    inside = labels[vapply(labels, function(l) v %in% all.vars(str2lang(l)), logical(1))]
    if(!identical(unbacktick(inside), v)) stop("The response '", v, "' must enter the predictors as a plain term, not in: ",
                                               paste(setdiff(unbacktick(inside), v), collapse = ", "), call. = FALSE)
  }
  used
}

unbacktick = function(x) gsub("^`|`$", "", x)

# Masked columns before get_X_Y(): predictors ('.' = all numeric predictors) and the response inputs,
# which are always masked; naming them in 'masking' as well is allowed.
masked_vars = function(masking, responses, inputs, predictors) {
  nm = if(is.null(masking)) character(0) else masking_names(masking)
  bad = setdiff(intersect(nm, responses), inputs)
  if(length(bad) > 0) stop("'masking' names responses that are no predictors: ", paste(bad, collapse = ", "),
                           ". To give a response as input, add it to the right-hand side of the formula.", call. = FALSE)
  pred = setdiff(nm, c(".", responses))
  if("." %in% nm) pred = union(pred, setdiff(predictors(), responses))
  if(length(pred) == 0 && length(inputs) == 0) return(NULL)
  list(pred = pred, resp = inputs)
}

# numeric predictors that enter as plain terms, the meaning of '.' in 'masking'
plain_predictors = function(formula, data) {
  labels = attr(stats::terms(formula, data = data), "term.labels")
  vars = lapply(labels, function(l) all.vars(str2lang(l)))
  alone = vapply(seq_along(labels), function(i) {
    l = unbacktick(labels[i])
    l %in% names(data) && is.numeric(data[[l]]) && !any(vapply(vars[-i], function(v) l %in% v, logical(1)))
  }, logical(1))
  unbacktick(labels[alone])
}

# X/Y interface: response columns in X make the responses predictors; the fit then runs on formula and data
xy_response_inputs = function(X, Y) {
  if(is.null(X) || is.null(Y)) return(NULL)
  Xd = data.frame(X)
  Yd = stats::setNames(data.frame(as.matrix(Y)), make.names(response_names(NULL, Y), unique = TRUE))
  resp = names(Yd)
  inputs = intersect(names(Xd), resp)
  if(length(inputs) == 0) {
    refuse_copies(Xd, Yd)
    return(NULL)
  }
  same = vapply(inputs, function(v) isTRUE(all.equal(as.numeric(Xd[[v]]), as.numeric(Yd[[v]]))), logical(1))
  if(!all(same)) stop("Response columns in X must equal those of Y: ", paste(inputs[!same], collapse = ", "), call. = FALSE)
  bt = function(v) paste0("`", v, "`")
  rhs = c(bt(setdiff(names(Xd), inputs)), bt(inputs))
  formula = stats::as.formula(paste0("cbind(", paste(bt(resp), collapse = ", "), ") ~ ", paste(rhs, collapse = " + ")), env = parent.frame(2))
  list(formula = formula, data = cbind(Yd, Xd[setdiff(names(Xd), inputs)]))
}

# a response column in the inputs without the response's name would be shown to the network unmasked
refuse_copies = function(inputs, Y) {
  Y = as.matrix(Y)
  if(ncol(Y) < 2 || !is.numeric(Y)) return(invisible(NULL))
  num = names(inputs)[vapply(inputs, is.numeric, logical(1))]
  if(length(num) == 0 || nrow(inputs) != nrow(Y)) return(invisible(NULL))
  # column sums first, so that only candidates are compared in full
  sx = vapply(num, function(v) sum(inputs[[v]], na.rm = TRUE), numeric(1))
  sy = colSums(Y, na.rm = TRUE)
  for(v in num) for(j in which(abs(sy - sx[v]) < 1e-8 * (1 + abs(sx[v]))))
    if(isTRUE(all.equal(as.numeric(inputs[[v]]), as.numeric(Y[, j]), check.attributes = FALSE)))
      stop("The input column '", v, "' equals response column ", j, " but has another name, so it would not be masked. ",
           "Give the responses as input under their names (column names of Y).", call. = FALSE)
}

# The response inputs leave the model matrix and the stored formula; the network gets them from the
# response, next to the predictors.
strip_inputs = function(X, formula, inputs) {
  labels = attr(stats::terms(formula), "term.labels")
  keep = labels[!unbacktick(labels) %in% inputs]
  f = stats::reformulate(if(length(keep)) keep else "1", response = formula[[2]], env = environment(formula))
  cols = !unbacktick(colnames(X)) %in% inputs
  a = attr(X, "assign")
  X = X[, cols, drop = FALSE]
  attr(X, "assign") = match(labels[a[cols]], keep)
  list(X = X, formula = f)
}

# conditioning values from the response columns of newdata, NaN where NA or absent
newdata_inputs = function(object, newdata, rows) {
  m = object$model_properties$masking
  if(is.null(m) || length(m$resp) == 0) return(NULL)
  cols = m$responses[m$resp]
  out = matrix(NaN, length(rows), length(cols))
  have = intersect(cols, colnames(newdata))
  if(length(have)) out[, match(have, cols)] = as.matrix(newdata[rows, have, drop = FALSE])
  out[is.na(out)] = NaN
  storage.mode(out) = "double"
  out
}

check_unconditional = function(object, newdata) {
  if(is.null(newdata)) return(invisible(NULL))
  g = newdata_inputs(if(inherits(object, "citodnnBootstrap")) object$models[[1]] else object, newdata, seq_len(nrow(newdata)))
  if(!is.null(g) && any(!is.na(g))) stop("Prediction and confidence intervals are unconditional: set the response columns of 'newdata' to NA or drop them.", call. = FALSE)
}

# mmn(): the data of the dnn() term of responses in newdata, NULL when absent (all unknown)
mmn_given = function(object, newdata) {
  e = object$model_properties$masking$input_data
  if(is.null(e) || !all(all.vars(e) %in% names(newdata))) return(NULL)
  d = eval(e, envir = newdata)
  if(is.null(colnames(d))) stop("The responses given as input need column names in 'newdata'.", call. = FALSE)
  d
}

# predictions from data that holds the responses, with every response input unknown
unconditional = function(object, d) {
  if(inherits(object, "citodnnBootstrap")) object = object$models[[1]]
  m = object$model_properties$masking
  v = intersect(m$responses[m$resp], colnames(d))
  if(length(v)) d[, v] = NA
  d
}

# NA of a masked column would make model.frame() drop the row, so it passes get_X_Y() as Inf and becomes
# NaN (unknown) in the model matrix and NA again in the stored data, independent of row names.
to_sentinel = function(d, vars) {
  vars = intersect(vars, colnames(d))
  if(length(vars) == 0) return(d)
  if(!is.matrix(d)) d = data.frame(d, check.names = FALSE)
  for(v in vars) {
    if(all(is.na(d[, v]))) d[, v] = NA_real_
    if(!is.numeric(d[, v])) stop("Masked columns must be numeric: ", v, call. = FALSE)
    d[is.na(d[, v]), v] = Inf
  }
  d
}

from_sentinel = function(d, vars, value = NA) {
  for(v in intersect(vars, colnames(d))) d[is.infinite(d[, v]), v] = value
  d
}

response_names = function(formula, Y) {
  if(!is.null(Y)) return(if(!is.null(dim(Y)) && !is.null(colnames(Y))) colnames(Y) else if(!is.null(dim(Y))) paste0("Y", seq_len(NCOL(Y))) else "Y")
  if(is.null(formula) || length(formula) < 3) return(character(0))
  all.vars(formula[[2]])
}

get_X_Y_masked = function(formula, X, Y, data, vars) {
  if(is.null(vars)) return(get_X_Y(formula, X, Y, data))
  if(is.null(X) && is.null(data)) data = stats::get_all_vars(formula)
  if(!is.null(X)) {
    X = to_sentinel(X, vars$pred)
    if(!is.null(Y) && length(vars$resp) > 0) {
      if(is.null(dim(Y))) Y = matrix(Y, ncol = 1L, dimnames = list(NULL, "Y"))
      if(is.null(colnames(Y))) colnames(Y) = paste0("Y", seq_len(ncol(Y)))
      Y = to_sentinel(as.matrix(Y), vars$resp)
    }
  } else {
    data = to_sentinel(data, c(vars$pred, vars$resp))
  }
  out = get_X_Y(formula, X, Y, data)
  out$X = from_sentinel(out$X, vars$pred, NaN)
  if(length(vars$pred) && any(is.infinite(out$X)))
    stop("A masked predictor also enters a transformed term or an interaction; mask only predictors that enter as plain terms.", call. = FALSE)
  # a transformed response such as log(y) has another column name, so every sentinel goes
  if(!is.null(out$Y) && !is.null(dim(out$Y)) && length(vars$resp)) out$Y[is.infinite(out$Y)] = NA
  if(!is.null(out$data)) out$data = from_sentinel(out$data, c(vars$pred, vars$resp))
  out
}

dnn_masking = function(vars, masking, X, Y, formula) {
  resp = if(!is.null(dim(Y)) && !is.null(colnames(Y))) colnames(Y) else all.vars(formula[[2]])
  r = match(vars$resp, resp)
  if(anyNA(r)) stop("A response that is a predictor must enter the left-hand side untransformed: ",
                    paste(vars$resp[is.na(r)], collapse = ", "), call. = FALSE)
  if(length(r) > 0 && length(resp) < 2)
    stop("The response can be a predictor only with several response columns.", call. = FALSE)
  bad = setdiff(vars$pred, colnames(X))
  if(length(bad) > 0) stop("'masking' names no numeric predictor: ", paste(bad, collapse = ", "),
                           ". Factors and transformed terms cannot be masked.", call. = FALSE)
  fac = attr(stats::terms(formula), "factors")
  for(v in vars$pred) {
    other = setdiff(rownames(fac), v)
    inside = other[vapply(other, function(e) v %in% all.vars(str2lang(e)), logical(1))]
    if(length(inside) > 0) stop("The masked predictor '", v, "' also enters ", paste(inside, collapse = ", "),
                                "; mask only predictors that enter as plain terms.", call. = FALSE)
    used = if(v %in% rownames(fac)) colnames(fac)[fac[v, ] > 0] else v
    if(!identical(used, v)) stop("The masked predictor '", v, "' also enters ", paste(setdiff(used, v), collapse = ", "),
                                 "; mask only predictors that enter as plain terms.", call. = FALSE)
  }
  list(vars = vars, names = vars$pred, responses = resp, pred = match(vars$pred, colnames(X)), resp = sort(r), n_x = ncol(X), n_y = length(resp),
       rule = if(is.null(masking)) NULL else deparse1(masking))
}

# The loader input: predictors, then the response columns given as input, NaN where the fixed validation
# mask hides them (columns of val_hidden: masked predictors, then response inputs).
masked_dnn_X = function(X, Y, masking, val_hidden) {
  k = length(masking$pred)
  if(k > 0) {
    P = X[, masking$pred, drop = FALSE]
    P[val_hidden[, seq_len(k), drop = FALSE]] = NaN
    X[, masking$pred] = P
  }
  if(length(masking$resp) == 0) return(X)
  R = as.matrix(Y)[, masking$resp, drop = FALSE]
  R[val_hidden[, k + seq_along(masking$resp), drop = FALSE]] = NaN
  colnames(R) = NULL
  cbind(X, R)
}

# NA in the response becomes NaN: never scored, and unknown where the response is also an input
format_Y_na = function(loss, Y) {
  if(!anyNA(Y)) return(loss$format_Y(Y))
  Yt = loss$format_Y(replace(Y, is.na(Y), 0))
  Yt[torch::torch_tensor(is.na(as.matrix(Y)))] = NaN
  Yt
}

dnn_validation_mask = function(X, Y, valid, masking) {
  C = cbind(X[, masking$pred, drop = FALSE], as.matrix(Y)[, masking$resp, drop = FALSE])
  k = ncol(C)
  if(k == 0 || is.null(valid)) return(list(mask = matrix(FALSE, nrow(C), k), valid = valid))
  draw_validation_mask(C, valid, list(always = rep(FALSE, k), random = rep(TRUE, k)),
                       scored = c(rep(FALSE, length(masking$pred)), rep(TRUE, length(masking$resp))))
}

set_dnn_eval_scale = function(object) {
  v = object$data$validation
  m = object$model_properties$masking
  vh = object$data$val_hidden[, length(m$pred) + seq_along(m$resp), drop = FALSE]
  object$loss$eval_scale = if(is.null(v)) NULL else
    c(batches = ceiling(length(v) / object$training_properties$batchsize),
      cells = sum(vh[v, ]) + observed_cells(object$data$Y, v, m))
  invisible(object)
}

# Hides masked inputs at random in training; hidden and NaN inputs enter as 0 plus an unknown
# indicator. Response inputs absent from x (predict without Y, xAI) are unknown.
MaskedDNN = torch::nn_module(
  "DNN",
  initialize = function(inner, masking) {
    self$inner = inner
    self$has_embeddings = isTRUE(inner$has_embeddings)
    self$n_x = masking$n_x
    self$n_resp = length(masking$resp)
    self$k_pred = length(masking$pred)
    self$cols = c(masking$pred, masking$n_x + seq_along(masking$resp))
    self$keep = setdiff(seq_len(masking$n_x), masking$pred)
    map = rep(1L, masking$n_y)
    map[masking$resp] = 1L + self$k_pred + seq_along(masking$resp)
    self$resp_map = map
  },
  forward = function(x, z = NULL, return_embeddings = FALSE, scored = FALSE) {
    B = x$size(1)
    idx = function(i) torch::torch_tensor(i, dtype = torch::torch_long(), device = x$device)
    if(self$n_resp > 0 && x$size(2) == self$n_x)
      x = torch::torch_cat(list(x, torch::torch_full(c(B, self$n_resp), NaN, dtype = x$dtype, device = x$device)), 2L)
    v = x$index_select(2L, idx(self$cols))
    unknown = torch::torch_isnan(v)
    if(self$training) {
      p = torch::torch_rand(c(B, 1L), device = x$device)
      unknown = unknown$logical_or(torch::torch_rand(v$shape, device = x$device) < p)
    }
    v = v$nan_to_num(0)$masked_fill(unknown, 0)
    h = torch::torch_cat(list(x$index_select(2L, idx(self$keep)), v, unknown$to(dtype = x$dtype)), 2L)
    out = if(self$has_embeddings) self$inner(h, z, return_embeddings = return_embeddings) else self$inner(h, return_embeddings = return_embeddings)
    if(!scored || self$n_resp == 0) return(out)
    s = torch::torch_cat(list(torch::torch_ones(c(B, 1L), dtype = torch::torch_bool(), device = x$device), unknown), 2L)
    list(pred = out, hidden = s$index_select(2L, idx(self$resp_map)))
  }
)

dnn_term_vars = function(t, dataList) {
  if(!identical(t[[1]], as.name("dnn"))) return(character(0))
  cl = match.call(dnn, t)
  e = if(!is.null(cl$X)) cl$X else cl$data
  # data missing from dataList: mmn() reports it later
  if(!all(all.vars(e) %in% names(dataList))) return(character(0))
  v = colnames(eval(e, envir = dataList))
  if(!is.null(cl$formula) && !"." %in% all.vars(cl$formula)) v = intersect(all.vars(cl$formula), v)
  v
}

# mmn(): a dnn() term of responses gives them as input (MLP++). It leaves the formula, and the fusion
# network gets the responses next to the modalities, hidden at random in training.
mmn_response_terms = function(rhs, dataList, responses, Y) {
  terms = flatten_sum(rhs)
  vars = lapply(terms, dnn_term_vars, dataList = dataList)
  has = vapply(vars, function(v) any(v %in% responses), logical(1))
  if(!any(has)) {
    for(t in terms) if(identical(t[[1]], as.name("dnn"))) {
      cl = match.call(dnn, t)
      e = if(!is.null(cl$X)) cl$X else cl$data
      if(all(all.vars(e) %in% names(dataList))) refuse_copies(data.frame(eval(e, envir = dataList)), Y)
    }
    return(NULL)
  }
  if(length(responses) < 2) stop("The response can be a predictor only with several response columns.", call. = FALSE)
  for(j in which(has)) if(!all(vars[[j]] %in% responses))
    stop("A dnn() term with responses must hold responses only, not: ", paste(setdiff(vars[[j]], responses), collapse = ", "), call. = FALSE)
  if(sum(has) > 1) stop("Give the responses as input in one dnn() term.", call. = FALSE)
  if(all(has)) stop("mmn() needs a modality besides the responses given as input.", call. = FALSE)
  j = which(has)
  cl = match.call(dnn, terms[[j]])
  expr = if(!is.null(cl$X)) cl$X else cl$data
  d = eval(expr, envir = dataList)
  cols = vars[[j]]
  Ym = as.matrix(Y)
  same = vapply(cols, function(v) isTRUE(all.equal(as.numeric(d[, v]), as.numeric(Ym[, match(v, responses)]))), logical(1))
  if(!all(same)) stop("The responses given as input must equal the response: ", paste(cols[!same], collapse = ", "), call. = FALSE)
  list(rhs = Reduce(function(a, b) call("+", a, b), terms[-j]), columns = cols, data = expr)
}

# mmn(): masking names modalities ('.' = all of them) and numeric predictors of dnn() terms; responses given
# as input (a dnn() term of responses) are always masked, naming them as well is allowed.
mmn_masking = function(masking, rhs, dataList, responses, inputs = NULL) {
  if(is.null(masking) && is.null(inputs)) return(NULL)
  terms = flatten_sum(rhs)
  names = dedupe_names(vapply(terms, modality_name, character(1)))
  preds = lapply(terms, dnn_term_vars, dataList = dataList)
  nm = if(is.null(masking)) character(0) else masking_names(masking)
  bad = setdiff(intersect(nm, responses), inputs$columns)
  if(length(bad) > 0) stop("'masking' names responses that are no inputs: ", paste(bad, collapse = ", "),
                           ". To give responses as input, add them as a dnn() term of their own, e.g. + dnn(~ ., data = <responses>).", call. = FALSE)
  nm = setdiff(nm, responses)
  if("." %in% nm) nm = union(setdiff(nm, "."), names)
  pred = lapply(preds, function(v) intersect(setdiff(nm, names), v))
  bad = setdiff(nm, c(names, unlist(preds)))
  if(length(bad) > 0) stop("'masking' names no modality, predictor of a dnn() term or response: ", paste(bad, collapse = ", "),
                           ". Modalities are named by their data: ", paste(names, collapse = ", "), call. = FALSE)
  list(masked = names %in% nm, names = names, pred = pred, responses = responses,
       resp = sort(match(inputs$columns, responses)), n_y = length(responses),
       rule = if(is.null(masking)) NULL else deparse1(masking), input_data = inputs$data)
}

# column indices of the masked predictors in the model matrix of each dnn() term, from format_input_data()
mmn_mask_columns = function(masking, colnames) {
  if(is.null(masking)) return(NULL)
  masking$pred_cols = lapply(seq_along(masking$pred), function(j) {
    v = masking$pred[[j]]
    if(length(v) == 0) return(integer(0))
    i = match(v, colnames[[j]])
    if(anyNA(i)) stop("Masked predictors must enter their dnn() term as plain numeric terms: ", paste(v[is.na(i)], collapse = ", "), call. = FALSE)
    i
  })
  masking
}

mmn_masked = function(object) {
  m = if(inherits(object, "citommn")) object$model_properties$masking else object
  if(is.null(m)) NULL else m$masked
}

# One hidden/shown draw per validation row and masked modality, from the training scheme. Applied to
# tensor inputs only; lazily loaded modalities are not masked in validation.
mmn_validation_mask = function(n, valid, masked) {
  m = matrix(FALSE, n, length(masked))
  if(is.null(valid) || !any(masked)) return(m)
  p = stats::runif(length(valid))
  m[valid, masked] = matrix(stats::runif(length(valid) * sum(masked)), length(valid)) < p
  m
}

mmn_apply_mask = function(X, hidden) {
  if(is.null(hidden) || !any(hidden)) return(X)
  slots = which(!vapply(X, function(x) inherits(x, "torch_tensor") && as.character(x$dtype) == "Long", logical(1)))
  for(j in which(colSums(hidden) > 0)) {
    x = X[[slots[j]]]
    if(!inherits(x, "torch_tensor") || !x$is_floating_point()) next
    X[[slots[j]]] = x$clone()$index_fill_(1L, torch::torch_tensor(which(hidden[, j]), dtype = torch::torch_long()), NaN)
  }
  X
}

input_rows = function(x) {
  if(inherits(x, "torch_tensor")) x$size(1) else if(inherits(x, "citoraster")) nrow(x$coords) else length(x)
}

# mmn() and cnn(): the response columns given as input, observed values, NaN where unknown or hidden by
# the validation mask
response_input_tensor = function(Y, masking, hidden = NULL) {
  if(is.null(masking) || length(masking$resp) == 0) return(NULL)
  R = as.matrix(Y)[, masking$resp, drop = FALSE]
  storage.mode(R) = "double"
  R[is.na(R)] = NaN
  if(!is.null(hidden)) R[hidden] = NaN
  torch::torch_tensor(unname(R), dtype = torch::torch_float32())
}

response_validation_mask = function(Y, valid, masking) {
  k = length(masking$resp)
  if(k == 0) return(list(mask = NULL, valid = valid))
  draw_validation_mask(as.matrix(Y)[, masking$resp, drop = FALSE], valid, list(always = rep(FALSE, k), random = rep(TRUE, k)))
}

# The loss of a model with the response as input: elementwise, unweighted, scored on hidden cells only.
elementwise_loss = function(loss) {
  if(is.function(loss)) return(TRUE)
  if(inherits(loss, "family")) return(loss$family %in% c("gaussian", "poisson"))
  loss[1] %in% c("mse", "mae", "gaussian", "bernoulli", "poisson", "nbinom")
}

elementwise_classes = c("custom loss", "mean squared error loss", "mean absolute error loss", "gaussian loss", "bernoulli loss", "poisson loss", "negative binomial loss")

# a loss fitted without NA that meets NA later (tuning folds, continue_training on new data) skips them as well
na_loss = function(loss, Y) {
  if(!anyNA(Y) || inherits(loss, "masked_loss") || NCOL(Y) < 2 || !inherits(loss, elementwise_classes)) return(loss)
  masked_loss(loss)
}

# NA cells of an elementwise loss are not scored, so a row keeps its observed responses; a joint loss needs complete rows
response_loss = function(loss, Y, custom_parameters, baseloss, weights) {
  if(!anyNA(Y)) return(get_loss(loss, Y, custom_parameters, baseloss, weights))
  if(!elementwise_loss(loss)) stop("NA in the response is possible only with an elementwise loss (mse, mae, gaussian, bernoulli, poisson, nbinom or a function); remove the rows with NA first.", call. = FALSE)
  inner = masked_inner_loss(loss, as.matrix(Y), custom_parameters, baseloss, weights)
  if(is.function(loss)) {
    probe = torch::torch_zeros(c(2L, ncol(Y)))
    # a loss with a weights argument multiplies by them; without weights it would compute tensor * NULL, which crashes R
    d = dim(torch::with_no_grad(if(is.null(weights)) inner(probe, probe) else inner(probe, probe, torch::torch_ones(c(2L, ncol(as.matrix(weights)))))))
    if(!identical(as.integer(d), c(2L, ncol(Y)))) stop("NA in the response needs a custom loss that returns one value per observation and response (n x responses), so that NA cells can be skipped; remove the rows with NA first.", call. = FALSE)
  }
  masked_loss(inner)
}

response_input_loss = function(loss, Y, custom_parameters, baseloss, weights) {
  if(!is.null(weights)) stop("weights are not supported when the response is given as input.", call. = FALSE)
  if(!elementwise_loss(loss))
    stop("With the response as input the loss must be elementwise: mse, mae, gaussian, bernoulli, poisson, nbinom or a function.", call. = FALSE)
  masked_loss(masked_inner_loss(loss, as.matrix(Y), custom_parameters, baseloss))
}

set_response_eval_scale = function(object) {
  v = object$data$validation
  m = object$model_properties$masking
  Y = if(!is.null(object$data$Y)) object$data$Y else eval(object$call$formula[[2]], envir = object$data$dataList)
  object$loss$eval_scale = if(is.null(v)) NULL else
    c(batches = ceiling(length(v) / object$training_properties$batchsize),
      cells = sum(object$data$resp_hidden[v, ]) + observed_cells(Y, v, m))
  invisible(object)
}

# responses that are not inputs are scored wherever they are observed
observed_cells = function(Y, rows, m) sum(!is.na(as.matrix(Y)[rows, setdiff(seq_len(m$n_y), m$resp), drop = FALSE]))

print_masking = function(m) {
  if(is.null(m)) return(invisible(NULL))
  resp = if(!is.null(m$vars)) m$vars$resp else m$responses[m$resp]
  if(!is.null(m$rule) && (is.null(m$vars) || length(m$vars$pred) > 0)) cat("Masking ", m$rule, ": hidden at random in training\n", sep = "")
  if(length(resp) > 0) cat("Responses as input, hidden at random in training: ", paste(resp, collapse = ", "), "\n", sep = "")
}

# PDP and ALE build their grid from the stored data; rows with an unknown masked predictor have no value there
xai_data = function(model) {
  d = unconditional(model, model$data$data)
  v = intersect(model$model_properties$masking$names, colnames(d))
  if(length(v) > 0) d = d[stats::complete.cases(d[, v, drop = FALSE]), , drop = FALSE]
  d
}

# masked loss and validation mask (shared with tnn() on the tnn-raster branch)
flatten_sum = function(term) {
  if(is.call(term) && identical(term[[1]], as.name("+")) && length(term) == 3) c(flatten_sum(term[[2]]), flatten_sum(term[[3]]))
  else list(term)
}

modality_name = function(term) {
  cl = match.call(if(identical(term[[1]], as.name("cnn"))) cnn else dnn, term)
  deparse1(if(!is.null(cl$X)) cl$X else cl$data)
}

dedupe_names = function(x) {
  for(nm in unique(x[duplicated(x)])) {
    i = which(x == nm)
    x[i[-1]] = paste0(nm, ".", seq_along(i)[-1])
  }
  x
}

# The cito loss on cells, with an NA-free target and a baseline computed on the observed cells only.
masked_inner_loss = function(loss, Y, custom_parameters, baseloss, weights = NULL) {
  obs = !is.na(Y)
  never = colSums(obs) == 0
  if(any(never)) stop("These responses are never observed, so the network could not learn them: ",
                      paste(utils::head(if(is.null(colnames(Y))) which(never) else colnames(Y)[never], 5), collapse = ", "), call. = FALSE)
  Yf = Y
  Yf[!obs] = 0
  inner = get_loss(loss, Yf, custom_parameters, baseloss = if(is.null(baseloss)) 0 else baseloss, weights = weights)
  if(is.null(baseloss)) {
    mu = colMeans(Y, na.rm = TRUE)
    mu[!is.finite(mu)] = 0
    if(identical(loss, "bernoulli")) mu = pmin(pmax(mu, 1e-4), 1 - 1e-4)
    if(identical(loss, "poisson") || identical(loss, "nbinom")) mu = pmax(mu, 1e-4)
    pred = inner$link(torch::torch_tensor(matrix(mu, nrow(Y), ncol(Y), byrow = TRUE), dtype = torch::torch_float32()))
    Yt = torch::torch_tensor(Yf, dtype = torch::torch_float32())
    li = torch::with_no_grad(if(is.null(weights)) inner(pred, Yt) else inner(pred, Yt, torch::torch_tensor(as.matrix(weights), dtype = torch::torch_float32())))
    inner$baseloss = mean(as.matrix(li)[obs])
  }
  inner
}

masked_loss = torch::nn_module(
  "masked_loss",
  initialize = function(inner) {
    self$inner = inner
    self$y_dim = inner$y_dim
    self$responses = inner$responses
    self$baseloss = inner$baseloss
    self$family = inner$family
    self$eval_scale = NULL
  },
  format_Y = function(Y) self$inner$format_Y(Y),
  # unreduced: one value per hidden cell, so cito's $mean() is the pooled loss of a minibatch
  forward = function(output, target, weights = NULL) {
    # without masking every cell is scored; a NaN target (NA in the response) is unknown and never scored
    if(!is.list(output)) output = list(pred = output, hidden = torch::torch_ones_like(output, dtype = torch::torch_bool()))
    hidden = output$hidden$logical_and(torch::torch_isnan(target)$logical_not())
    target = target$nan_to_num(0)
    if(hidden$sum()$item() == 0) return((output$pred * 0)$sum()$view(1L))
    v = (if(is.null(weights)) self$inner(output$pred, target) else self$inner(output$pred, target, weights))[hidden]
    # cito averages the means of the validation batches; scaled by (batches x cells in batch / all
    # cells), that average is the pooled mean over the whole validation set
    if(!self$training && !is.null(self$eval_scale))
      v = v * (self$eval_scale[["batches"]] * v$size(1) / self$eval_scale[["cells"]])
    v
  },
  link = function(x) self$inner$link(x),
  invlink = function(x) self$inner$invlink(x)
)

# One mask per validation row, drawn once from the training scheme; a row that drew nothing to score
# is redrawn, and a row that can never have a hidden cell leaves the validation set.
# `scored` marks the columns whose hidden cells enter the loss (responses); only they force a redraw, and a row
# without any of them is left out. Masked predictors alone keep the plain draw of the training scheme.
draw_validation_mask = function(Y, valid, masking, scored = rep(TRUE, ncol(Y))) {
  m = matrix(FALSE, nrow(Y), ncol(Y))
  if(is.null(valid)) return(list(mask = m, valid = NULL))
  obs = !is.na(Y)
  can = obs & matrix(masking$always | masking$random, nrow(Y), ncol(Y), byrow = TRUE)
  if(any(scored)) {
    empty = rowSums(can[valid, scored, drop = FALSE]) == 0
    if(any(empty)) message(sum(empty), " validation rows without any cell that could be hidden are left out of the validation set.")
    valid = valid[!empty]
  }
  todo = valid
  while(length(todo) > 0) {
    k = length(todo)
    rnd = matrix(stats::runif(k * ncol(Y)), k) < stats::runif(k)
    m[todo, ] = can[todo, , drop = FALSE] & (matrix(masking$always, k, ncol(Y), byrow = TRUE) | (matrix(masking$random, k, ncol(Y), byrow = TRUE) & rnd))
    todo = if(any(scored)) todo[rowSums(m[todo, scored, drop = FALSE]) == 0] else integer(0)
  }
  list(mask = m, valid = valid)
}

# The input streams in the batch layout of TNN: modality streams, value and known per tokens() group,

# effects and importances of summary() are computed with every response unknown, i.e. unconditional
warn_response_input = function(object) {
  m = object$model_properties$masking
  if(!is.null(m) && length(m$resp) > 0)
    warning("The responses are also predictors of this model. summary() computes effects and importances with all responses unknown, i.e. for the unconditional prediction, and reports no conditional gain.", call. = FALSE)
}
