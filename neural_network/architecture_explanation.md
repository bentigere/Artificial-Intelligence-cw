# Neural Network Architecture and Backpropagation

## 1. Neural Network Architecture

The neural network was implemented using Python and NumPy to predict the 24 joint angles required for the spider's movement.

The network uses a 2 → 64 → 128 → 64 → 24 architecture, consisting of an input layer, three hidden layers and an output layer.

The two inputs represent the sine and cosine of the spider's position in its walking cycle. This allows the network to represent the walking cycle continuously.

The hidden layers contain 64, 128 and 64 neurons. These layers allow the network to learn relationships between the walking cycle and the joint angles. The middle layer has more neurons to provide additional capacity for learning these relationships.

The output layer contains 24 neurons, representing the three joint angles for each of the spider's eight legs.

## 2. Activation Functions

The Rectified Linear Unit (ReLU) activation function was used in the hidden layers.

ReLU outputs zero for negative inputs and keeps positive inputs unchanged. It was chosen because it is simple to implement and allows the network to learn non-linear relationships.

The output layer uses a linear activation because the network needs to predict continuous joint-angle values rather than values restricted to a particular activation range.

## 3. Loss Function

Mean Squared Error (MSE) was used to measure the difference between the predicted joint angles and the target angles.

MSE calculates the average squared difference between predictions and targets. It was chosen because this is a regression problem where the network predicts continuous numerical values.

A lower MSE indicates that the predicted joint angles are closer to the target values.

## 4. Backpropagation

Backpropagation was implemented manually using NumPy rather than relying on a prebuilt neural network framework.

During training, the network first performs forward propagation to calculate its predictions. The MSE loss is then calculated by comparing these predictions with the target joint angles.

Backpropagation uses the chain rule to calculate how each weight and bias contributes to the loss. These gradients are used to update the network parameters through gradient descent.

The aim is to reduce the prediction error over repeated training iterations.

## 5. Testing and Validation

Unit tests were written to check the network's output dimensions, weight shapes and ability to reduce training loss.

Numerical gradient checking was also implemented to verify the backpropagation calculations. This compares the gradients calculated by backpropagation with gradients estimated using small changes to the network parameters.

Gradient checks were performed on the network's layers, weights and biases.

The tests passed, providing evidence that the network's forward propagation and backpropagation implementations work correctly.

## 6. Hyperparameter Tuning

Learning rate and batch size were tuned on the validation set only, using a single seed (42). The test set was used once, to report the final model.

**Learning rate sweep** (batch size 32, 2,000 epochs, best validation MSE)

| Learning rate | Validation MSE (rad²) |
|---|---|
| 0.001 (original) | 0.00543 |
| 0.003 | 0.00236 |
| 0.01 | 0.00113 |
| 0.03 | 0.00054 |
| 0.05 | 0.00037 |
| 0.1 | 0.00020 |

**Batch size sweep** (learning rate 0.05, 2,000 epochs, best validation MSE)

| Batch size | Validation MSE (rad²) |
|---|---|
| 8 | 0.000098 |
| 16 | 0.00017 |
| 32 | 0.00037 |
| 64 | 0.00056 |

The original learning rate of 0.001 underfit: validation MSE was still improving at 2,000 epochs. The selected configuration is learning rate 0.05 with batch size 8. Its saved checkpoint (the best validation epoch) has validation MSE 0.000098 rad² and test MSE 9.97 × 10⁻⁵ rad² (test MAE 0.0078 rad). The baseline model (learning rate 0.001) is kept in `data/nn_final_model.npz` for comparison.

The best epoch was close to 2,000 in every run, so the models were still improving. More epochs would likely help; 2,000 was the compute budget used here.

## 7. Design Decisions and Limitations

The network was implemented in NumPy to show the forward pass, backpropagation and gradient descent directly. The architecture was chosen by judgement rather than by search. A smaller network may also fit this data; this was not tested.

The network was trained on frames from one GA gait. The validation and test frames are randomly interleaved with training frames from the same cycle, so these results measure interpolation within that gait. They do not show generalisation to other gaits, speeds or terrain.

The linear output layer does not enforce joint limits. `neural_network/main.py` checks every predicted frame and exports the gait only if all values lie within the limits. For the tuned model this check passed: `joint_validation.valid` is true in `data/nn_evaluation_metrics.json`.