namespace Perceptrons;

/// <summary>
/// A multilayer perceptron, trained with backpropagation. With at least one
/// hidden layer it can also learn groups that no straight line can separate.
/// </summary>
public sealed class Network
{
    private readonly int _inputCount;

    /// <param name="random">Source of the starting weights. Pass one with a
    /// fixed seed to get the same network every time.</param>
    /// <param name="sizes">Number of inputs, then the number of neurons in
    /// each layer. The last one is the number of outputs.</param>
    public Network(Random random, params int[] sizes)
    {
        if (sizes.Length < 2 || sizes.Any(size => size < 1))
        {
            throw new ArgumentException("Need inputs and at least one layer", nameof(sizes));
        }
        _inputCount = sizes[0];
        Layers = sizes.Zip(sizes.Skip(1), (inputs, neurons) => new Layer(inputs, neurons, random))
                      .ToArray();
    }

    /// <summary>The hidden layers and the output layer, in order.</summary>
    public IReadOnlyList<Layer> Layers { get; }

    /// <summary>How far each example moves the weights.</summary>
    public double LearningRate { get; set; } = 0.2;

    /// <summary>How much of the previous change is repeated, from 0 to 1.</summary>
    public double Momentum { get; set; } = 0.8;

    /// <returns>One value between 0 and 1 for every output.</returns>
    public double[] Compute(params double[] inputs)
    {
        if (inputs.Length != _inputCount)
        {
            throw new ArgumentException($"Expected {_inputCount} inputs but got {inputs.Length}");
        }

        double[] values = inputs;
        foreach (Layer layer in Layers)
        {
            values = layer.Compute(values);
        }
        return (double[])values.Clone();
    }

    /// <summary>Shows the network one example and adjusts all weights.</summary>
    public void Learn(double[] inputs, double[] expected)
    {
        CheckOutputCount(expected);
        Compute(inputs);

        // Work out who is to blame, from the last layer back to the first.
        Layers[^1].SetErrors(expected);
        for (int i = Layers.Count - 2; i >= 0; i--)
        {
            Layers[i].SetErrors(Layers[i + 1]);
        }

        foreach (Layer layer in Layers)
        {
            layer.AdjustWeights(LearningRate, Momentum);
        }
    }

    /// <summary>
    /// Repeats the examples until every output is within the tolerance.
    /// </summary>
    /// <returns>The rounds needed, or null if maxRounds was not enough.</returns>
    public int? Train(IReadOnlyList<(double[] Inputs, double[] Expected)> examples,
                      int maxRounds, double tolerance = 0.1)
    {
        for (int round = 1; round <= maxRounds; round++)
        {
            foreach (var (inputs, expected) in examples)
            {
                Learn(inputs, expected);
            }
            if (WorstError(examples) <= tolerance)
            {
                return round;
            }
        }
        return null;
    }

    /// <summary>
    /// The largest difference between an output and its expected value, or 0 if
    /// there are no examples.
    /// </summary>
    public double WorstError(IEnumerable<(double[] Inputs, double[] Expected)> examples)
    {
        double worst = 0;
        foreach (var (inputs, expected) in examples)
        {
            CheckOutputCount(expected);
            double[] outputs = Compute(inputs);
            for (int i = 0; i < outputs.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(outputs[i] - expected[i]));
            }
        }
        return worst;
    }

    private void CheckOutputCount(double[] expected)
    {
        int outputCount = Layers[^1].Outputs.Length;
        if (expected.Length != outputCount)
        {
            throw new ArgumentException($"Expected {outputCount} outputs but got {expected.Length}");
        }
    }
}
