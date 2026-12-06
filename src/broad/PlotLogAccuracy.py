import matplotlib.pyplot as plt

class PlotLogAccuracy:

  def __init__(self):
    self.epochs = []
    self.train_losses = []
    self.val_losses = []
    self.train_acc = []
    self.val_acc = []
    self.epoch_count = 0

  def update(self, train_loss, train_acc, val_loss, val_acc):
    self.epochs.append(self.epoch_count)
    self.train_losses.append(train_loss)
    self.val_losses.append(val_loss)
    self.train_acc.append(train_acc)
    self.val_acc.append(val_acc)
    self.epoch_count += 1

    plt.clf()
    plt.subplot(121)
    plt.plot(self.epochs, self.train_losses, label="train loss")
    plt.plot(self.epochs, self.val_losses, label="val loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Model Loss")
    plt.legend()
    plt.subplot(122)
    plt.plot(self.epochs, self.train_acc, label="train acc")
    plt.plot(self.epochs, self.val_acc, label="val acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title("Model Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.pause(0.001)