namespace Perceptrons.Tests;

public class BackpropagationTests
{
    /// <summary>
    /// Follows the picture docs/network.svg: 2 inputs, 3 hidden neurons and 2
    /// outputs, without biases.
    /// </summary>
    [Fact]
    public void MatchesTheWorkedExample()
    {
        var network = new Network(new Random(1), 2, 3, 2) { LearningRate = 0.2, Momentum = 0 };
        Layer hidden = network.Layers[0];
        Layer output = network.Layers[1];
        SetWeights(hidden, new[,] { { 0.3, 0.2 }, { -0.1, -0.2 }, { 1.1, -0.5 } });
        SetWeights(output, new[,] { { 1.1, 0.5, 0.7 }, { -0.4, 0.3, 0.2 } });

        network.Learn([10, 20], [1, 0]);

        AssertNear([0.999, 0.007, 0.731], hidden.Outputs, 0.001);
        AssertNear([0.834, 0.437], output.Outputs, 0.001);
        AssertNear([0.02299, -0.10766], output.Errors, 0.0001);
        AssertNear([0.00006, -0.00014, -0.00107], hidden.Errors, 0.00001);

        Assert.Equal(1.10459, output.Weights[0, 0], 0.00001);
        Assert.Equal(-0.42151, output.Weights[1, 0], 0.00002);
        Assert.Equal(0.18426, output.Weights[1, 2], 0.00001);
        Assert.Equal(0.30012, hidden.Weights[0, 0], 0.00001);
        Assert.Equal(-0.50428, hidden.Weights[2, 1], 0.00001);
    }

    /// <summary>
    /// Backpropagation must agree with simply trying it: nudge one weight or
    /// bias a little and see how much the squared error changes.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void MatchesTheMeasuredSlope(int layer)
    {
        Layer before = CreateNetwork().Layers[layer];
        Network learned = CreateNetwork();
        learned.Learn(Inputs, Expected);
        Layer after = learned.Layers[layer];

        for (int n = 0; n < before.Biases.Length; n++)
        {
            int neuron = n;
            double weightSlope = MeasureSlope((network, nudge) =>
                network.Layers[layer].Weights[neuron, 1] += nudge);
            double biasSlope = MeasureSlope((network, nudge) =>
                network.Layers[layer].Biases[neuron] += nudge);

            // Learning goes downhill, so the change is the opposite of the slope.
            Assert.Equal(-weightSlope, after.Weights[n, 1] - before.Weights[n, 1], 1e-8);
            Assert.Equal(-biasSlope, after.Biases[n] - before.Biases[n], 1e-8);
        }
    }

    private static readonly double[] Inputs = [0.3, -0.8];
    private static readonly double[] Expected = [1, 0];

    private static Network CreateNetwork()
    {
        return new Network(new Random(7), 2, 4, 3, 2) { LearningRate = 1, Momentum = 0 };
    }

    private static double MeasureSlope(Action<Network, double> change)
    {
        const double nudge = 1e-5;
        Network up = CreateNetwork();
        Network down = CreateNetwork();
        change(up, nudge);
        change(down, -nudge);
        return (SquaredError(up) - SquaredError(down)) / (2 * nudge);
    }

    private static double SquaredError(Network network)
    {
        return network.Compute(Inputs).Zip(Expected, (a, b) => (a - b) * (a - b) / 2).Sum();
    }

    private static void SetWeights(Layer layer, double[,] weights)
    {
        Array.Copy(weights, layer.Weights, weights.Length);
        Array.Clear(layer.Biases);
    }

    private static void AssertNear(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], tolerance);
        }
    }
}
