namespace Perceptrons;

/// <summary>A row of neurons that all read the same inputs.</summary>
/// <remarks>
/// The arrays are the ones the network works with, so that you can look inside
/// while it learns. Changing them changes the network.
/// </remarks>
public sealed class Layer
{
    private readonly double[] _inputs;

    // The previous change of every weight, needed for momentum.
    private readonly double[,] _weightChanges;
    private readonly double[] _biasChanges;

    internal Layer(int inputCount, int neuronCount, Random random)
    {
        _inputs = new double[inputCount];
        Weights = new double[neuronCount, inputCount];
        Biases = new double[neuronCount];
        Outputs = new double[neuronCount];
        Errors = new double[neuronCount];
        _weightChanges = new double[neuronCount, inputCount];
        _biasChanges = new double[neuronCount];

        // Neurons that start out equal would stay equal, so start at random.
        for (int n = 0; n < neuronCount; n++)
        {
            for (int i = 0; i < inputCount; i++)
            {
                Weights[n, i] = random.NextDouble() - 0.5;
            }
            Biases[n] = random.NextDouble() - 0.5;
        }
    }

    /// <summary>Weights[n, i] connects input i to neuron n.</summary>
    public double[,] Weights { get; }

    public double[] Biases { get; }

    /// <summary>The latest result of each neuron, between 0 and 1.</summary>
    public double[] Outputs { get; }

    /// <summary>How much each neuron contributed to the latest mistake.</summary>
    public double[] Errors { get; }

    internal double[] Compute(double[] inputs)
    {
        inputs.CopyTo(_inputs, 0);
        for (int n = 0; n < Outputs.Length; n++)
        {
            double sum = Biases[n];
            for (int i = 0; i < _inputs.Length; i++)
            {
                sum += Weights[n, i] * _inputs[i];
            }
            Outputs[n] = 1 / (1 + Math.Exp(-sum)); // sigmoid
        }
        return Outputs;
    }

    /// <summary>For the last layer, where the right answer is known.</summary>
    internal void SetErrors(double[] expected)
    {
        for (int n = 0; n < Outputs.Length; n++)
        {
            Errors[n] = (expected[n] - Outputs[n]) * Slope(n);
        }
    }

    /// <summary>
    /// For the other layers. Each neuron gets its share of the errors in the
    /// next layer, in proportion to the weights that connect them.
    /// </summary>
    internal void SetErrors(Layer next)
    {
        for (int n = 0; n < Outputs.Length; n++)
        {
            double sum = 0;
            for (int k = 0; k < next.Errors.Length; k++)
            {
                sum += next.Weights[k, n] * next.Errors[k];
            }
            Errors[n] = sum * Slope(n);
        }
    }

    internal void AdjustWeights(double learningRate, double momentum)
    {
        for (int n = 0; n < Outputs.Length; n++)
        {
            double step = learningRate * Errors[n];
            for (int i = 0; i < _inputs.Length; i++)
            {
                _weightChanges[n, i] = step * _inputs[i] + momentum * _weightChanges[n, i];
                Weights[n, i] += _weightChanges[n, i];
            }
            _biasChanges[n] = step + momentum * _biasChanges[n];
            Biases[n] += _biasChanges[n];
        }
    }

    // Slope of the sigmoid at the current output.
    private double Slope(int n) => Outputs[n] * (1 - Outputs[n]);
}
