import math
def cross_entropy_loss(logits, targets):
  # Write your own cross entropy loss for fun!
  # Get the logits' softmax
  # Get the correct class index's -log
  logits = [math.exp(i)/sum([math.exp(j) for j in logits]) for i in logits]
  loss = -math.log(logits[targets],10)
  return loss
print(cross_entropy_loss([0.1, 0.2, 1.5], 2))
