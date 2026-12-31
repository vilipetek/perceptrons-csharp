namespace Perceptrons;

/// <summary>
/// The simplest neural network: one neuron that answers yes or no.
/// </summary>
/// <remarks>
/// It can only learn groups that a straight line (or a plane, with more
/// inputs) can separate. All weights start at zero, so another learning rate
/// only makes all numbers larger or smaller and does not change the answers.
/// With 1 they stay whole numbers, which are exact and easy to check by hand.
/// </remarks>
public sealed class BinaryPerceptron
{
    private readonly double[] _weights;
    private readonly double _learningRate;

    public BinaryPerceptron(int inputCount, double learningRate = 1)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(inputCount);
        _weights = new double[inputCount];
        _learningRate = learningRate;
    }

    /// <summary>How strongly each input counts for or against a yes.</summary>
    public IReadOnlyList<double> Weights => _weights;

    /// <summary>Added to the weighted sum. It moves the line away from zero.</summary>
    public double Bias { get; private set; }

    public bool Predict(params double[] inputs)
    {
        return Vector.Dot(_weights, inputs) + Bias > 0;
    }

    /// <summary>
    /// Shows the perceptron one example. The weights change only if its answer
    /// was wrong.
    /// </summary>
    /// <returns>True if the answer was already right.</returns>
    public bool Learn(double[] inputs, bool expected)
    {
        if (Predict(inputs) == expected)
        {
            return true;
        }

        double step = expected ? _learningRate : -_learningRate;
        Vector.AddScaled(_weights, inputs, step);
        Bias += step;
        return false;
    }

    /// <summary>Repeats the examples until all answers are right.</summary>
    /// <returns>The rounds needed, or null if maxRounds was not enough.</returns>
    public int? Train(IReadOnlyList<(double[] Inputs, bool Expected)> examples, int maxRounds)
    {
        for (int round = 1; round <= maxRounds; round++)
        {
            // Count, not All: every example has to be seen in every round.
            if (examples.Count(e => Learn(e.Inputs, e.Expected)) == examples.Count)
            {
                return round;
            }
        }
        return null;
    }
}
