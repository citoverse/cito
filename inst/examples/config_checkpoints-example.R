\donttest{
if(torch::torch_is_installed()){
library(cito)

path = file.path(tempdir(), "iris_checkpoints")

# the training state is written to 'path' every 10 epochs
nn.fit = dnn(Sepal.Length~., data = datasets::iris, epochs = 50L, validation = 0.2,
             checkpoints = config_checkpoints(path, every = 10L))

# in a new session, e.g. after the job was killed: the model at the last written epoch
nn.fit = load_checkpoint(path)
nrow(nn.fit$losses)

# resume for the epochs that are left of the budget of 50 (none here), or train further
nn.fit = continue_training(nn.fit, epochs = 50L - nrow(nn.fit$losses) + 10L)

# the weights of the epoch with the lowest validation loss
nn.best = load_checkpoint(path, epoch = "best")
}
}
