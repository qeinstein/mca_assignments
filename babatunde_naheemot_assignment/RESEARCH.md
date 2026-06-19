1. What is an epoch
An epoch describes the number of times a model passes through the training data set, with one epoch equalling one pass.

2. The learning rate determines how large a step Gradient Descent takes when updating model parameters.

When the learning rate is too high, the model takes very large steps while trying to reach the minimum error.

Visually, the loss curve becomes unstable. Instead of steadily decreasing, the loss may:

Jump up and down dramatically
Oscillate around the minimum point
Increase instead of decrease
Fail to converge completely

When the Learning Rate is Too Small (< 0.00001), the model takes tiny steps toward the minimum error.

Visually, the loss curve decreases very slowly. The loss may appear almost flat because improvements happen at a very slow rate.

In this situation:
Training takes much longer
Computational resources are wasted
The model may appear not to be learning
Convergence becomes impractically slow

Although the model may eventually reach the minimum, it can require a very large number of iterations.

3. A function is convex when its graph curves upward like a bowl.

For a convex function, any straight line drawn between two points on the graph will always lie above or on the graph itself.

This property creates a single valley-shaped surface with one lowest point.

What Does the Error Surface Look Like?

For Linear Regression using Mean Squared Error (MSE), the error surface is a smooth, bowl-shaped curve.

If there is only one parameter, the error surface looks like a U-shaped curve.

With multiple parameters, the surface becomes a multidimensional bowl where all paths slope toward the same lowest point.

Why Does Convexity Guarantee the Best Solution?

Because the MSE error surface for Linear Regression is convex, it contains only one minimum point which is the absolute lowest error that can be achieved.

In many machine learning problems, there may be several local minima. A local minimum is a point that looks like the lowest point nearby but is not actually the best possible solution overall. Optimization algorithms can become trapped in these locations.

However, with Linear Regression and MSE:

The error surface is convex.
There are no deceptive local minima.
Every downhill path leads toward the same global minimum.
Gradient Descent consistently moves toward the lowest possible error when an appropriate learning rate is used.

Therefore, Gradient Descent is guaranteed to find the absolute best weights because there is only one true minimum to reach.